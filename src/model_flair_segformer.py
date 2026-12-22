"""
Module kiến trúc SegFormer MiT-B2 tách riêng cho bộ dữ liệu FLAIR-HUB (12 lớp chuẩn IGN).

Thiết kế hoàn toàn độc lập với ISPRS Potsdam (không sửa src/model_segformer_rgb*.py cũ):
- Khai báo đúng id2label / label2id gồm 12 lớp FLAIR (tránh xung đột num_labels=12 với id2label 6 lớp cũ).
- Tái sử dụng trực tiếp hàm mở rộng tầng Overlap Patch Embedding 3 -> 4 kênh
  (`adapt_segformer_input_to_4ch`, `_find_first_patch_embed_proj`) từ src/model_segformer_rgb_dsm.py,
  tương thích cả transformers v4 lẫn v5+.
- Gồm 2 lớp:
    1. FlairSegFormerRGB           : Nhánh cơ sở 3 kênh [R, G, B].
    2. FlairSegFormerEarlyFusion4Ch: Nhánh Early Fusion 4 kênh [R, G, B, D_rel] hoặc [R, G, B, H_lin/H_log].
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from src.metrics_flair_hub import FLAIR_CLASSES
from src.model_segformer_rgb_dsm import (
    _find_first_patch_embed_proj,
    adapt_segformer_input_to_4ch,
)

__all__ = [
    "FlairSegFormerRGB",
    "FlairSegFormerEarlyFusion4Ch",
]


def _build_flair_label_maps(num_classes: int) -> tuple[dict[int, str], dict[str, int]]:
    if num_classes <= len(FLAIR_CLASSES):
        id2label = {i: FLAIR_CLASSES[i]["name"] for i in range(num_classes)}
    else:
        id2label = {i: f"class_{i}" for i in range(num_classes)}
    label2id = {v: k for k, v in id2label.items()}
    return id2label, label2id


class FlairSegFormerRGB(nn.Module):
    """
    SegFormer MiT-B2 đơn nhánh 3 kênh RGB cho FLAIR-HUB (12 lớp chuẩn IGN):
    - Backbone : nvidia/mit-b2 (4 tầng: 64, 128, 320, 512) -> backbone_lr = 6e-5
    - Decoder  : All-MLP Decode Head (768) + Bilinear x4   -> decoder_lr  = 6e-4
    """

    def __init__(
        self,
        pretrained_model_name: str = "nvidia/mit-b2",
        num_classes: int = 12,
        ignore_index: int = 255,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.pretrained_model_name = pretrained_model_name
        self.pretrained = pretrained

        id2label, label2id = _build_flair_label_maps(num_classes)

        if pretrained:
            try:
                self.model = SegformerForSemanticSegmentation.from_pretrained(
                    pretrained_model_name,
                    num_labels=num_classes,
                    id2label=id2label,
                    label2id=label2id,
                    ignore_mismatched_sizes=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Không thể tải trọng số pretrained SegFormer MiT-B2 từ '{pretrained_model_name}'. "
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn cục bộ "
                    f"qua --pretrained_model_name. Lỗi gốc: {exc}"
                ) from exc
        else:
            config = SegformerConfig(
                num_channels=3,
                num_encoder_blocks=4,
                depths=[3, 4, 6, 3],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=768,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
            )
            self.model = SegformerForSemanticSegmentation(config)

    @property
    def in_channels(self) -> int:
        _, _, proj = _find_first_patch_embed_proj(self.model)
        return int(proj.in_channels)

    def get_param_groups(
        self,
        backbone_lr: float = 6e-5,
        decoder_lr: float = 6e-4,
    ) -> list[dict]:
        backbone_params = [p for p in self.model.segformer.parameters() if p.requires_grad]
        decoder_params = [p for p in self.model.decode_head.parameters() if p.requires_grad]
        all_trainable = [p for p in self.parameters() if p.requires_grad]

        if len(backbone_params) + len(decoder_params) != len(all_trainable):
            raise RuntimeError(
                f"Phân nhóm tham số không khớp: backbone ({len(backbone_params)}) + "
                f"decoder ({len(decoder_params)}) != trainable ({len(all_trainable)})"
            )
        return [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": decoder_params, "lr": decoder_lr},
        ]

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_features: bool = False,
    ) -> dict:
        _, _, h, w = pixel_values.shape
        outputs = self.model(
            pixel_values=pixel_values,
            output_hidden_states=return_features,
            return_dict=True,
        )
        logits = F.interpolate(outputs.logits, size=(h, w), mode="bilinear", align_corners=False)

        with torch.no_grad():
            mask_rgb = torch.argmax(logits, dim=1)

        result = {"logits": logits, "mask_rgb": mask_rgb}
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = outputs.hidden_states
        return result


class FlairSegFormerEarlyFusion4Ch(nn.Module):
    """
    SegFormer MiT-B2 Early Fusion 4 kênh (RGB + 1ch DSM/nDSM) cho FLAIR-HUB (12 lớp chuẩn IGN):
    - Ghép kênh sớm X_4ch = Concat([R, G, B], X_elev_1ch) -> (B, 4, H, W).
    - Mở rộng tầng Overlap Patch Embedding đầu tiên (Conv2d 7x7, stride=4) từ 3 -> 4 kênh
      (dsm_init='mean' mặc định hoặc 'zero').
    - Backbone MiT-B2 -> backbone_lr = 6e-5; All-MLP Decode Head (768) -> decoder_lr = 6e-4.
    """

    def __init__(
        self,
        pretrained_model_name: str = "nvidia/mit-b2",
        num_classes: int = 12,
        ignore_index: int = 255,
        pretrained: bool = True,
        dsm_init: str = "mean",
    ):
        super().__init__()
        if dsm_init not in ("mean", "zero"):
            raise ValueError(f"dsm_init chỉ hỗ trợ 'mean' hoặc 'zero', nhận được: {dsm_init}")

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.pretrained_model_name = pretrained_model_name
        self.pretrained = pretrained
        self.dsm_init = dsm_init

        id2label, label2id = _build_flair_label_maps(num_classes)

        if pretrained:
            try:
                base_model = SegformerForSemanticSegmentation.from_pretrained(
                    pretrained_model_name,
                    num_labels=num_classes,
                    id2label=id2label,
                    label2id=label2id,
                    ignore_mismatched_sizes=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Không thể tải trọng số pretrained SegFormer MiT-B2 từ '{pretrained_model_name}'. "
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn cục bộ "
                    f"qua --pretrained_model_name. Lỗi gốc: {exc}"
                ) from exc
            self.model = adapt_segformer_input_to_4ch(base_model, dsm_init=dsm_init)
        else:
            config = SegformerConfig(
                num_channels=4,
                num_encoder_blocks=4,
                depths=[3, 4, 6, 3],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=768,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
            )
            self.model = SegformerForSemanticSegmentation(config)

    @property
    def in_channels(self) -> int:
        _, _, proj = _find_first_patch_embed_proj(self.model)
        return int(proj.in_channels)

    def get_param_groups(
        self,
        backbone_lr: float = 6e-5,
        decoder_lr: float = 6e-4,
    ) -> list[dict]:
        backbone_params = [p for p in self.model.segformer.parameters() if p.requires_grad]
        decoder_params = [p for p in self.model.decode_head.parameters() if p.requires_grad]
        all_trainable = [p for p in self.parameters() if p.requires_grad]

        if len(backbone_params) + len(decoder_params) != len(all_trainable):
            raise RuntimeError(
                f"Phân nhóm tham số không khớp: backbone ({len(backbone_params)}) + "
                f"decoder ({len(decoder_params)}) != trainable ({len(all_trainable)})"
            )
        return [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": decoder_params, "lr": decoder_lr},
        ]

    def forward(
        self,
        pixel_values: torch.Tensor,
        dsm_values: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> dict:
        if dsm_values is not None:
            if dsm_values.ndim == 3:
                dsm_values = dsm_values.unsqueeze(1)
            if pixel_values.shape[1] != 3:
                raise ValueError(
                    f"Khi truyền kèm dsm_values, pixel_values phải có 3 kênh RGB, nhận được: {pixel_values.shape[1]}"
                )
            if dsm_values.shape[1] != 1:
                raise ValueError(
                    f"Early Fusion 4 kênh yêu cầu dsm_values có 1 kênh, nhận được: {dsm_values.shape[1]}"
                )
            fused_input = torch.cat([pixel_values, dsm_values], dim=1)
        else:
            if pixel_values.shape[1] != 4:
                raise ValueError(
                    f"Khi không truyền dsm_values, pixel_values phải là tensor 4 kênh, nhận được: {pixel_values.shape[1]}"
                )
            fused_input = pixel_values

        _, _, h, w = fused_input.shape
        outputs = self.model(
            pixel_values=fused_input,
            output_hidden_states=return_features,
            return_dict=True,
        )
        logits = F.interpolate(outputs.logits, size=(h, w), mode="bilinear", align_corners=False)

        with torch.no_grad():
            mask_rgb_dsm = torch.argmax(logits, dim=1)

        result = {"logits": logits, "mask_rgb_dsm": mask_rgb_dsm, "mask_rgb": mask_rgb_dsm}
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = outputs.hidden_states
        return result
