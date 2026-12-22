"""
Module kiến trúc CMX (Dual-Branch SegFormer MiT-B2 + 4x CM-FRM + 4x FFM + All-MLP 768)
tách riêng cho bộ dữ liệu FLAIR-HUB (12 lớp chuẩn IGN).

Thiết kế hoàn toàn độc lập với ISPRS Potsdam (không sửa src/model_cmx_rgb_dsm.py cũ):
- Khắc phục lỗi id2label 6 lớp ghi đè num_labels trong SegformerConfig của bản Potsdam cũ bằng cách
  khai báo đúng id2label / label2id 12 lớp chuẩn FLAIR (FLAIR_CLASSES).
- Tái sử dụng nguyên vẹn các khối cốt lõi đã kiểm chứng từ src/model_cmx_rgb_dsm.py:
    + FeatureRectifyModule (CM-FRM hiệu chỉnh nhiễu 2 chiều theo kênh & không gian)
    + FeatureFusionModule  (FFM với CrossAttention ép float32 an toàn dưới AMP FP16 + ChannelEmbed)
    + _adapt_backbone_input_channels, _forward_segformer_stage (tương thích transformers v4 & v5+)
- Hỗ trợ tùy chọn dsm_in_channels in {1, 3} (mặc định 3) và grad_checkpointing cho GPU VRAM nhỏ.
"""

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerModel
from transformers.models.segformer.modeling_segformer import SegformerDecodeHead

from src.metrics_flair_hub import FLAIR_CLASSES
from src.model_cmx_rgb_dsm import (
    FeatureFusionModule,
    FeatureRectifyModule,
    _adapt_backbone_input_channels,
    _forward_segformer_stage,
)

__all__ = ["FlairCMXMiTB2"]


def _build_flair_label_maps(num_classes: int) -> tuple[dict[int, str], dict[str, int]]:
    if num_classes <= len(FLAIR_CLASSES):
        id2label = {i: FLAIR_CLASSES[i]["name"] for i in range(num_classes)}
    else:
        id2label = {i: f"class_{i}" for i in range(num_classes)}
    label2id = {v: k for k, v in id2label.items()}
    return id2label, label2id


class FlairCMXMiTB2(nn.Module):
    """
    CMX Dual-Branch SegFormer MiT-B2 cho FLAIR-HUB (12 lớp chuẩn IGN):
    - 2 nhánh MiT-B2 (rgb_encoder 3ch + dsm_encoder 3ch/1ch) -> backbone_lr = 6e-5
    - 4x CM-FRM + 4x FFM + All-MLP Decode Head (768 -> 12)   -> decoder_lr  = 6e-4
    """

    def __init__(
        self,
        pretrained_model_name: str = "nvidia/mit-b2",
        num_classes: int = 12,
        dsm_in_channels: int = 3,
        ignore_index: int = 255,
        pretrained: bool = True,
        decoder_hidden_size: int = 768,
        ffm_heads: Sequence[int] = (1, 2, 4, 8),
        lambda_c: float = 0.5,
        lambda_s: float = 0.5,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        if dsm_in_channels not in (1, 3):
            raise ValueError(f"dsm_in_channels chỉ hỗ trợ 1 hoặc 3, nhận được: {dsm_in_channels}")

        self.pretrained_model_name = pretrained_model_name
        self.num_classes = num_classes
        self.dsm_in_channels = dsm_in_channels
        self.ignore_index = ignore_index
        self.pretrained = pretrained
        self.grad_checkpointing = grad_checkpointing

        id2label, label2id = _build_flair_label_maps(num_classes)

        if pretrained:
            try:
                self.rgb_encoder = SegformerModel.from_pretrained(pretrained_model_name)
                self.dsm_encoder = SegformerModel.from_pretrained(pretrained_model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Không thể tải trọng số pretrained SegFormer MiT-B2 từ '{pretrained_model_name}'. "
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn cục bộ "
                    f"qua --pretrained_model_name. Lỗi gốc: {exc}"
                ) from exc
            self.dsm_encoder = _adapt_backbone_input_channels(self.dsm_encoder, in_channels=dsm_in_channels)
            enc_cfg = self.rgb_encoder.config
        else:
            rgb_cfg = SegformerConfig(
                num_channels=3,
                num_encoder_blocks=4,
                depths=[3, 4, 6, 3],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=decoder_hidden_size,
                reshape_last_stage=True,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
            )
            dsm_cfg = SegformerConfig(**rgb_cfg.to_dict())
            dsm_cfg.num_channels = dsm_in_channels
            self.rgb_encoder = SegformerModel(rgb_cfg)
            self.dsm_encoder = SegformerModel(dsm_cfg)
            enc_cfg = rgb_cfg

        hidden_sizes = list(enc_cfg.hidden_sizes)
        if len(hidden_sizes) != 4:
            raise ValueError(f"Kỳ vọng backbone MiT 4 tầng, nhận được hidden_sizes={hidden_sizes}")
        if len(ffm_heads) != 4:
            raise ValueError(f"ffm_heads phải có đúng 4 phần tử, nhận được: {ffm_heads}")

        self.frms = nn.ModuleList(
            [
                FeatureRectifyModule(dim=dim, reduction=1, lambda_c=lambda_c, lambda_s=lambda_s)
                for dim in hidden_sizes
            ]
        )
        self.ffms = nn.ModuleList(
            [
                FeatureFusionModule(dim=dim, reduction=1, num_heads=int(heads))
                for dim, heads in zip(hidden_sizes, ffm_heads)
            ]
        )

        # Khởi tạo SegformerDecodeHead với đúng 12 lớp chuẩn FLAIR (id2label / label2id 12 phần tử)
        dec_cfg_dict = enc_cfg.to_dict()
        dec_cfg_dict["decoder_hidden_size"] = decoder_hidden_size
        dec_cfg_dict["id2label"] = id2label
        dec_cfg_dict["label2id"] = label2id
        dec_cfg_dict["reshape_last_stage"] = True
        dec_cfg_dict.pop("num_labels", None)
        dec_cfg = SegformerConfig(**dec_cfg_dict)
        if dec_cfg.num_labels != num_classes:
            raise RuntimeError(
                f"SegformerDecodeHead num_labels mismatch: got {dec_cfg.num_labels}, expected {num_classes}"
            )
        self.decode_head = SegformerDecodeHead(dec_cfg)

        self._init_fusion_weights()

    def _init_fusion_weights(self):
        for module_group in (self.frms, self.ffms):
            for m in module_group.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    fan_out //= m.groups
                    nn.init.normal_(m.weight, mean=0.0, std=math.sqrt(2.0 / max(fan_out, 1)))
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def get_param_groups(
        self,
        backbone_lr: float = 6e-5,
        decoder_lr: float = 6e-4,
    ) -> list[dict]:
        backbone_params = [
            p
            for mod in (self.rgb_encoder, self.dsm_encoder)
            for p in mod.parameters()
            if p.requires_grad
        ]
        decoder_params = [
            p
            for mod in (self.frms, self.ffms, self.decode_head)
            for p in mod.parameters()
            if p.requires_grad
        ]
        all_trainable = [p for p in self.parameters() if p.requires_grad]

        if len(backbone_params) + len(decoder_params) != len(all_trainable):
            raise RuntimeError(
                f"Phân nhóm tham số không khớp: backbone ({len(backbone_params)}) + "
                f"fusion/decoder ({len(decoder_params)}) != trainable ({len(all_trainable)})"
            )

        return [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": decoder_params, "lr": decoder_lr},
        ]

    def forward(
        self,
        pixel_values: torch.Tensor,
        dsm_values: torch.Tensor,
        return_features: bool = False,
    ) -> dict:
        if dsm_values.ndim == 3:
            dsm_values = dsm_values.unsqueeze(1)
        if pixel_values.shape[1] != 3:
            raise ValueError(f"pixel_values phải có 3 kênh RGB, nhận được: {pixel_values.shape[1]}")
        if dsm_values.shape[1] != self.dsm_in_channels:
            raise ValueError(
                f"dsm_values phải có {self.dsm_in_channels} kênh (theo cấu hình mô hình), "
                f"nhận được: {dsm_values.shape[1]}"
            )

        _, _, h, w = pixel_values.shape
        x_rgb = pixel_values
        x_dsm = dsm_values
        fused_features: list[torch.Tensor] = []

        for stage_idx in range(4):
            x_rgb = _forward_segformer_stage(
                self.rgb_encoder, x_rgb, stage_idx=stage_idx, use_grad_checkpoint=self.grad_checkpointing
            )
            x_dsm = _forward_segformer_stage(
                self.dsm_encoder, x_dsm, stage_idx=stage_idx, use_grad_checkpoint=self.grad_checkpointing
            )
            x_rgb, x_dsm = self.frms[stage_idx](x_rgb, x_dsm)
            fused = self.ffms[stage_idx](x_rgb, x_dsm)
            fused_features.append(fused)

        logits_low_res = self.decode_head(tuple(fused_features))
        logits = F.interpolate(
            logits_low_res,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        with torch.no_grad():
            mask_rgb_dsm = torch.argmax(logits, dim=1)

        result = {
            "logits": logits,
            "mask_rgb_dsm": mask_rgb_dsm,
            "mask_rgb": mask_rgb_dsm,
        }
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = tuple(fused_features)
        return result
