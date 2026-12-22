"""
Module kiến trúc ConvNeXt V2-Tiny + UPerNet Decoder tách riêng cho bộ dữ liệu FLAIR-HUB (12 lớp chuẩn IGN).

Thiết kế hoàn toàn độc lập với ISPRS Potsdam (không sửa src/model_convnextv2_seg.py cũ):
- Khắc phục lỗi id2label 6 lớp ghi đè num_labels trong UperNetConfig của bản Potsdam cũ bằng cách
  khai báo đúng id2label / label2id 12 lớp chuẩn FLAIR (FLAIR_CLASSES) và kiểm tra chặt num_labels == num_classes.
- Tái sử dụng trực tiếp các thành phần đã kiểm chứng từ src/model_convnextv2_seg.py:
    + patch_convnextv2_grn_fp32_safe (bọc toàn bộ 18 lớp GRN chạy chuẩn L2 ở FP32 chống tràn số AMP FP16)
    + adapt_convnextv2_input_to_4ch  (mở rộng stem Conv2d 4x4 từ 3 -> 4 kênh với 'mean' hoặc 'zero')
    + _find_convnextv2_stem_proj
- Hỗ trợ đồng bộ cả 3 nhánh:
    + in_channels = 3: Chỉ RGB [R, G, B]
    + in_channels = 4: Early Fusion RGB + DSM (D_rel) hoặc RGB + nDSM (H_lin / H_log)
- Hỗ trợ Auxiliary FCN Head (stage3, chỉ chạy khi train) và Differential LR + tùy chọn Layer-wise LR Decay (LLRD).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    ConvNextV2Backbone,
    ConvNextV2Config,
    UperNetConfig,
    UperNetForSemanticSegmentation,
)

from src.metrics_flair_hub import FLAIR_CLASSES
from src.model_convnextv2_seg import (
    _find_convnextv2_stem_proj,
    adapt_convnextv2_input_to_4ch,
    patch_convnextv2_grn_fp32_safe,
)

__all__ = ["FlairConvNeXtV2TinyUPerNet"]


def _build_flair_label_maps(num_classes: int) -> tuple[dict[int, str], dict[str, int]]:
    if num_classes <= len(FLAIR_CLASSES):
        id2label = {i: FLAIR_CLASSES[i]["name"] for i in range(num_classes)}
    else:
        id2label = {i: f"class_{i}" for i in range(num_classes)}
    label2id = {v: k for k, v in id2label.items()}
    return id2label, label2id


class FlairConvNeXtV2TinyUPerNet(nn.Module):
    """
    ConvNeXt V2-Tiny + UPerNet Decoder chuẩn 12 lớp FLAIR-HUB:
    - Backbone: facebook/convnextv2-tiny-1k-224 (depths=[3,3,9,3], hidden_sizes=[96,192,384,768])
    - Decoder : UPerNet (PPM pool_scales=(1,2,3,6) + FPN 4 tầng, hidden_size=256) + Auxiliary FCN Head (stage3)
    - AMP-safe: Toàn bộ lớp ConvNextV2GRN được bọc chạy FP32-safe chống tràn số khi bật FP16.
    """

    def __init__(
        self,
        in_channels: int = 3,
        pretrained_model_name: str = "facebook/convnextv2-tiny-1k-224",
        num_classes: int = 12,
        ignore_index: int = 255,
        pretrained: bool = True,
        height_init: str = "mean",
        decoder_hidden_size: int = 256,
        use_auxiliary_head: bool = True,
        auxiliary_channels: Optional[int] = None,
        drop_path_rate: float = 0.2,
        pool_scales: tuple[int, ...] = (1, 2, 3, 6),
    ):
        super().__init__()
        if in_channels not in (3, 4):
            raise ValueError(f"in_channels chỉ hỗ trợ 3 (RGB) hoặc 4 (Early Fusion), nhận được: {in_channels}")
        if height_init not in ("mean", "zero"):
            raise ValueError(f"height_init chỉ hỗ trợ 'mean' hoặc 'zero', nhận được: {height_init}")

        self.expected_in_channels = in_channels
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.pretrained_model_name = pretrained_model_name
        self.pretrained = pretrained
        self.height_init = height_init
        self.decoder_hidden_size = decoder_hidden_size
        self.use_auxiliary_head = use_auxiliary_head
        self.drop_path_rate = drop_path_rate

        id2label, label2id = _build_flair_label_maps(num_classes)
        out_features = ["stage1", "stage2", "stage3", "stage4"]

        if pretrained:
            try:
                backbone = ConvNextV2Backbone.from_pretrained(
                    pretrained_model_name,
                    out_features=out_features,
                    drop_path_rate=drop_path_rate,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Không thể tải trọng số pretrained ConvNeXt V2-Tiny từ '{pretrained_model_name}'. "
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn cục bộ "
                    f"qua --pretrained_model_name. Lỗi gốc: {exc}"
                ) from exc
            if in_channels == 4:
                backbone = adapt_convnextv2_input_to_4ch(backbone, height_init=height_init)
            backbone_config = backbone.config
        else:
            backbone_config = ConvNextV2Config(
                num_channels=in_channels,
                patch_size=4,
                num_stages=4,
                hidden_sizes=[96, 192, 384, 768],
                depths=[3, 3, 9, 3],
                hidden_act="gelu",
                drop_path_rate=drop_path_rate,
                out_features=out_features,
            )
            backbone = None

        aux_ch = auxiliary_channels if auxiliary_channels is not None else max(128, decoder_hidden_size // 2)
        aux_in_ch = int(backbone_config.hidden_sizes[2])  # stage3 = 384

        upernet_config = UperNetConfig(
            backbone_config=backbone_config,
            hidden_size=decoder_hidden_size,
            pool_scales=pool_scales,
            use_auxiliary_head=use_auxiliary_head,
            auxiliary_in_channels=aux_in_ch,
            auxiliary_channels=aux_ch,
            auxiliary_num_convs=1,
            auxiliary_concat_input=False,
            loss_ignore_index=ignore_index,
            id2label=id2label,
            label2id=label2id,
        )
        if upernet_config.num_labels != num_classes:
            raise RuntimeError(
                f"UperNetConfig num_labels mismatch: got {upernet_config.num_labels}, expected {num_classes}"
            )

        self.model = UperNetForSemanticSegmentation(upernet_config)
        if backbone is not None:
            self.model.backbone = backbone

        # Bọc toàn bộ lớp GRN chạy FP32-safe dưới AMP FP16
        self.num_patched_grn = patch_convnextv2_grn_fp32_safe(self.model.backbone)

    @property
    def in_channels(self) -> int:
        _, _, proj = _find_convnextv2_stem_proj(self.model.backbone)
        return int(proj.in_channels)

    def get_param_groups(
        self,
        backbone_lr: float = 6e-5,
        decoder_lr: float = 6e-4,
        weight_decay: float = 0.01,
        layer_decay: float = 1.0,
        exclude_norm_bias_wd: Optional[bool] = None,
    ) -> list[dict]:
        """
        Tách nhóm tham số Differential LR + tùy chọn Layer-wise LR Decay (LLRD) chuẩn ConvNeXt V2-Tiny.
        - layer_decay == 1.0 (mặc định): Fixed-Recipe đồng bộ 100% với UNet / SegFormer / CMX.
        - 0 < layer_decay < 1.0 (ví dụ 0.9): LLRD 7 mức tầng (0..6) + wd=0.0 cho bias/norm/GRN.
        """
        if not (0.0 < layer_decay <= 1.0):
            raise ValueError(f"layer_decay phải nằm trong (0.0, 1.0], nhận được: {layer_decay}")

        if exclude_norm_bias_wd is None:
            exclude_norm_bias_wd = layer_decay < 1.0

        def _is_no_decay(param_name: str, param: torch.Tensor) -> bool:
            if not exclude_norm_bias_wd:
                return False
            lname = param_name.lower()
            if param.ndim <= 1 or lname.endswith(".bias"):
                return True
            if ".grn." in lname or "layernorm" in lname or "layer_norm" in lname or "batch_norm" in lname:
                return True
            if "hidden_states_norms." in lname or ".bn." in lname:
                return True
            return False

        def _get_backbone_layer_id(sub_name: str) -> int:
            if sub_name.startswith("embeddings."):
                return 0
            if sub_name.startswith("hidden_states_norms."):
                if "stage1" in sub_name:
                    return 1
                if "stage2" in sub_name:
                    return 2
                if "stage3" in sub_name:
                    return 5
                return 6
            if sub_name.startswith("encoder.stages."):
                parts = sub_name.split(".")
                stage_idx = int(parts[2])
                if stage_idx == 0:
                    return 1
                if stage_idx == 1:
                    return 2
                if stage_idx == 2:
                    if len(parts) > 4 and parts[3] == "layers":
                        block_idx = int(parts[4])
                        return 3 + min(block_idx // 3, 2)
                    return 3
                return 6
            return 6

        max_layer_id = 6
        grouped: dict[tuple[str, int, str], dict] = {}
        assigned_count = 0

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            assigned_count += 1
            no_decay = _is_no_decay(name, param)
            wd = 0.0 if no_decay else float(weight_decay)
            wd_tag = "no_decay" if no_decay else "decay"

            if name.startswith("model.backbone."):
                sub_name = name[len("model.backbone.") :]
                lid = _get_backbone_layer_id(sub_name) if layer_decay < 1.0 else max_layer_id
                lr_val = backbone_lr * (layer_decay ** (max_layer_id - lid))
                key = ("backbone", lid, wd_tag)
            elif name.startswith("model.decode_head.") or name.startswith("model.auxiliary_head."):
                lid = max_layer_id + 1
                lr_val = decoder_lr
                key = ("decoder", lid, wd_tag)
            else:
                raise RuntimeError(f"Tham số không thuộc backbone hoặc decoder: {name}")

            if key not in grouped:
                grouped[key] = {
                    "params": [],
                    "lr": lr_val,
                    "weight_decay": wd,
                    "group_name": f"{key[0]}_L{lid}_{wd_tag}",
                }
            grouped[key]["params"].append(param)

        all_trainable = sum(1 for p in self.parameters() if p.requires_grad)
        if assigned_count != all_trainable:
            raise RuntimeError(
                f"Phân nhóm tham số không khớp: assigned ({assigned_count}) != trainable ({all_trainable})"
            )

        ordered_keys = sorted(
            grouped.keys(),
            key=lambda k: (0 if k[0] == "backbone" else 1, -k[1], 0 if k[2] == "decay" else 1),
        )
        return [grouped[k] for k in ordered_keys]

    def forward(
        self,
        pixel_values: torch.Tensor,
        height_values: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> dict:
        if self.expected_in_channels == 3:
            if height_values is not None:
                raise ValueError("Mô hình nhánh chỉ RGB (in_channels=3) không nhận height_values.")
            if pixel_values.shape[1] != 3:
                raise ValueError(f"Kỳ vọng đầu vào 3 kênh RGB, nhận được: {pixel_values.shape[1]}")
            fused_input = pixel_values
        else:
            if height_values is not None:
                if height_values.ndim == 3:
                    height_values = height_values.unsqueeze(1)
                if pixel_values.shape[1] != 3:
                    raise ValueError(
                        f"Khi truyền kèm height_values, pixel_values phải có 3 kênh RGB, nhận được: {pixel_values.shape[1]}"
                    )
                if height_values.shape[1] != 1:
                    raise ValueError(
                        f"Early Fusion 4 kênh yêu cầu height_values có 1 kênh, nhận được: {height_values.shape[1]}"
                    )
                fused_input = torch.cat([pixel_values, height_values], dim=1)
            else:
                if pixel_values.shape[1] != 4:
                    raise ValueError(
                        f"Khi không truyền height_values, pixel_values phải có 4 kênh, nhận được: {pixel_values.shape[1]}"
                    )
                fused_input = pixel_values

        _, _, h, w = fused_input.shape
        backbone_outputs = self.model.backbone(pixel_values=fused_input)
        features = backbone_outputs.feature_maps

        logits = self.model.decode_head(features)
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

        aux_logits = None
        if self.training and self.model.auxiliary_head is not None:
            aux_logits = self.model.auxiliary_head(features)
            aux_logits = F.interpolate(aux_logits, size=(h, w), mode="bilinear", align_corners=False)

        with torch.no_grad():
            pred_mask = torch.argmax(logits, dim=1)

        result = {
            "logits": logits,
            "pred_mask": pred_mask,
            "mask_rgb": pred_mask,
            "mask_rgb_dsm": pred_mask,
        }
        if aux_logits is not None:
            result["aux_logits"] = aux_logits
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["feature_maps"] = features
        return result
