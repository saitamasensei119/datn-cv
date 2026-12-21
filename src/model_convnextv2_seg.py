"""
Kiến trúc Phân đoạn Ngữ nghĩa Ảnh Viễn thám với ConvNeXt V2-Tiny + UPerNet Decoder
dùng chung cho cả 3 đầu vào thực nghiệm trên bộ dữ liệu ISPRS Potsdam (512x512):
  1. RGB (in_channels=3)         : Ảnh trực giao 3 kênh [R, G, B] (ImageNet Z-Score).
  2. RGB + DSM (in_channels=4)   : Early Fusion 4 kênh [R, G, B, D_rel].
  3. RGB + nDSM (in_channels=4)  : Early Fusion 4 kênh [R, G, B, H_lin / H_log].

Đặc điểm kỹ thuật:
- Khung xương (Backbone): ConvNeXt V2-Tiny (facebook/convnextv2-tiny-1k-224, FCMAE + ImageNet-1K),
  depths=[3, 3, 9, 3], hidden_sizes=[96, 192, 384, 768] (~27.87M tham số).
- Mở rộng Early Fusion 4 kênh (adapt_convnextv2_input_to_4ch):
  Thay stem backbone.embeddings.patch_embeddings từ Conv2d(3 -> 96, k=4, s=4) sang Conv2d(4 -> 96, k=4, s=4)
  (+1.536 tham số); kênh 0..2 giữ nguyên trọng số RGB pretrained, kênh 3 khởi tạo 'mean' hoặc 'zero'.
- FP32-Safe GRN (FP32SafeConvNextV2GRN):
  Bọc toàn bộ lớp ConvNextV2GRN để phép tính torch.norm(..., p=2, dim=(1, 2)) chạy ở float32
  khi bật AMP FP16, chống tràn số (overflow -> NaN) mà vẫn giữ nguyên 100% tên khóa state_dict.
- Đầu giải mã (Decoder): UPerNet (PPM pool_scales=(1, 2, 3, 6) + FPN 4 tầng + tùy chọn Auxiliary FCN Head
  tại stage3). Mặc định hidden_size=256, use_auxiliary_head=True (~37.53M params, ~153.73 GFLOPs @ 512x512).
  Trong pha eval() bỏ qua nhánh auxiliary_head để tối ưu tốc độ & VRAM suy luận.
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
from transformers.models.convnextv2.modeling_convnextv2 import ConvNextV2GRN

from src.model_segformer_rgb import CombinedCELossAndDiceLoss

__all__ = [
    "FP32SafeConvNextV2GRN",
    "patch_convnextv2_grn_fp32_safe",
    "adapt_convnextv2_input_to_4ch",
    "ConvNeXtV2TinyUPerNet",
    "CombinedCELossAndDiceLoss",
]


class FP32SafeConvNextV2GRN(nn.Module):
    """
    Lớp GRN (Global Response Normalization) an toàn tuyệt đối dưới AMP FP16:
    giữ nguyên tên tham số `weight` và `bias` của Hugging Face ConvNextV2GRN,
    nhưng ép phép tính chuẩn L2 không gian `torch.norm(..., p=2, dim=(1, 2))` chạy ở float32
    để tránh tràn số FP16 (max ~65504) trên bản đồ đặc trưng lớn (128x128).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.bias = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        with torch.amp.autocast("cuda", enabled=False):
            x_fp32 = hidden_states.float()
            global_features = torch.norm(x_fp32, p=2, dim=(1, 2), keepdim=True)
            norm_features = global_features / (global_features.mean(dim=-1, keepdim=True) + 1e-6)
            out = self.weight.float() * (x_fp32 * norm_features) + self.bias.float() + x_fp32
        return out.to(orig_dtype)


def patch_convnextv2_grn_fp32_safe(module: nn.Module) -> int:
    """
    Thay thế toàn bộ các lớp ConvNextV2GRN trong cây module bằng FP32SafeConvNextV2GRN
    và sao chép nguyên trọng số (weight, bias). Trả về số lớp GRN đã được bọc.
    """
    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, ConvNextV2GRN):
            dim = int(child.weight.shape[-1])
            safe_grn = FP32SafeConvNextV2GRN(dim).to(
                device=child.weight.device,
                dtype=child.weight.dtype,
            )
            with torch.no_grad():
                safe_grn.weight.copy_(child.weight)
                safe_grn.bias.copy_(child.bias)
            setattr(module, child_name, safe_grn)
            replaced += 1
        else:
            replaced += patch_convnextv2_grn_fp32_safe(child)
    return replaced


def _find_convnextv2_stem_proj(
    backbone: nn.Module,
) -> tuple[nn.Module, str, nn.Conv2d]:
    """
    Tìm tầng Conv2d stem đầu tiên (patch_embeddings, kernel 4x4, stride 4)
    trong ConvNextV2Backbone.
    """
    embeddings = getattr(backbone, "embeddings", None)
    if embeddings is not None:
        proj = getattr(embeddings, "patch_embeddings", None)
        if isinstance(proj, nn.Conv2d):
            return embeddings, "patch_embeddings", proj

    for mod in backbone.modules():
        for child_name, child in mod.named_children():
            if isinstance(child, nn.Conv2d):
                return mod, child_name, child

    raise AttributeError(
        f"Không tìm thấy tầng Conv2d stem (patch_embeddings) trong {type(backbone).__name__}."
    )


def adapt_convnextv2_input_to_4ch(
    backbone: ConvNextV2Backbone,
    height_init: str = "mean",
) -> ConvNextV2Backbone:
    """
    Mở rộng tầng Patch Embedding stem đầu tiên (Conv2d 4x4, stride=4) của ConvNeXt V2
    từ 3 kênh (RGB) sang 4 kênh (RGB + DSM hoặc RGB + nDSM):
      - Kênh 0..2: Sao chép nguyên vẹn trọng số pretrained ImageNet-1K và bias.
      - Kênh 3   :
          + 'mean': Trung bình trọng số của 3 kênh RGB (kế thừa bộ lọc biên pretrained).
          + 'zero': Khởi tạo bằng 0 (bảo toàn 100% đầu ra nhánh RGB ở bước 0 rồi học dần kênh độ cao).
    """
    if height_init not in ("mean", "zero"):
        raise ValueError(f"height_init chỉ hỗ trợ 'mean' hoặc 'zero', nhận được: {height_init}")

    parent_mod, attr_name, old_proj = _find_convnextv2_stem_proj(backbone)
    if old_proj.in_channels == 4:
        backbone.config.num_channels = 4
        if hasattr(backbone, "embeddings") and hasattr(backbone.embeddings, "num_channels"):
            backbone.embeddings.num_channels = 4
        return backbone

    if old_proj.in_channels != 3:
        raise ValueError(
            f"Kỳ vọng tầng stem ConvNeXt V2 có 3 kênh đầu vào, nhận được: {old_proj.in_channels}"
        )

    new_proj = nn.Conv2d(
        in_channels=4,
        out_channels=old_proj.out_channels,
        kernel_size=old_proj.kernel_size,
        stride=old_proj.stride,
        padding=old_proj.padding,
        dilation=old_proj.dilation,
        groups=old_proj.groups,
        bias=(old_proj.bias is not None),
        device=old_proj.weight.device,
        dtype=old_proj.weight.dtype,
    )

    with torch.no_grad():
        new_proj.weight[:, :3, :, :].copy_(old_proj.weight)
        if height_init == "mean":
            new_proj.weight[:, 3:4, :, :].copy_(old_proj.weight.mean(dim=1, keepdim=True))
        else:
            new_proj.weight[:, 3:4, :, :].zero_()

        if old_proj.bias is not None and new_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias)

    setattr(parent_mod, attr_name, new_proj)
    backbone.config.num_channels = 4
    if hasattr(backbone, "embeddings") and hasattr(backbone.embeddings, "num_channels"):
        backbone.embeddings.num_channels = 4
    return backbone


class ConvNeXtV2TinyUPerNet(nn.Module):
    """
    Mô hình phân đoạn ngữ nghĩa ConvNeXt V2-Tiny + UPerNet Decoder:
    - Hỗ trợ đồng bộ cả 3 nhánh:
        + in_channels = 3: Chỉ RGB (B, 3, H, W)
        + in_channels = 4: Early Fusion RGB + DSM hoặc RGB + nDSM (B, 4, H, W)
    - Trích xuất 4 tầng đặc trưng đa tỷ lệ:
        + stage1: (B,  96, H/4,  W/4)  = (B,  96, 128, 128)
        + stage2: (B, 192, H/8,  W/8)  = (B, 192,  64,  64)
        + stage3: (B, 384, H/16, W/16) = (B, 384,  32,  32)
        + stage4: (B, 768, H/32, W/32) = (B, 768,  16,  16)
    - Đầu giải mã UPerNet:
        + Pyramid Pooling Module (pool_scales=(1, 2, 3, 6)) trên stage4 + FPN 4 tầng.
        + Auxiliary FCN Head trên stage3 (chỉ chạy khi self.training=True và use_auxiliary_head=True).
        + Nội suy song tuyến tính về đúng kích thước đầu vào (B, num_classes, H, W).
    """

    def __init__(
        self,
        in_channels: int = 3,
        pretrained_model_name: str = "facebook/convnextv2-tiny-1k-224",
        num_classes: int = 6,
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

        id2label = {
            0: "Impervious surfaces",
            1: "Building",
            2: "Low vegetation",
            3: "Tree",
            4: "Car",
            5: "Clutter/background",
        }
        label2id = {v: k for k, v in id2label.items()}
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
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn thư mục cục bộ "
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
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
        )
        self.model = UperNetForSemanticSegmentation(upernet_config)
        if backbone is not None:
            self.model.backbone = backbone

        # Bọc toàn bộ lớp GRN chạy FP32-safe dưới AMP FP16
        self.num_patched_grn = patch_convnextv2_grn_fp32_safe(self.model.backbone)

    @property
    def in_channels(self) -> int:
        """Trả về số kênh đầu vào thực tế của tầng stem Conv2d (3 hoặc 4 kênh)."""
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
        Tách nhóm tham số cho Differential Learning Rate + tùy chọn Layer-wise LR Decay (LLRD)
        chuẩn bài báo ConvNeXt V2-Tiny (depths=[3, 3, 9, 3], 6 mức tầng + stem = 7 mức layer_id 0..6):
          - layer_id = 0: backbone.embeddings (stem Conv2d 4x4 + layernorm)
          - layer_id = 1: encoder.stages.0 (3 blocks) + hidden_states_norms.stage1
          - layer_id = 2: encoder.stages.1 (downsampling + 3 blocks) + hidden_states_norms.stage2
          - layer_id = 3: encoder.stages.2 (downsampling + blocks 0..2)
          - layer_id = 4: encoder.stages.2 (blocks 3..5)
          - layer_id = 5: encoder.stages.2 (blocks 6..8) + hidden_states_norms.stage3
          - layer_id = 6: encoder.stages.3 (downsampling + 3 blocks) + hidden_states_norms.stage4
          - Decoder     : decode_head + auxiliary_head -> decoder_lr

        Khi layer_decay == 1.0 (mặc định):
          - Tương thích ngược 100% với chế độ Fixed-Recipe (toàn bộ backbone dùng backbone_lr).
        Khi 0 < layer_decay < 1.0 (ví dụ 0.9 chuẩn ConvNeXt V2 FCMAE):
          - Áp dụng lr(layer_id) = backbone_lr * (layer_decay ** (6 - layer_id)).
          - Tự động tách weight_decay = 0.0 cho toàn bộ bias, tham số 1D, LayerNorm, BatchNorm và GRN (weight/bias).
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
            # sub_name là tên tương đối bên trong self.model.backbone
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
                        return 3 + min(block_idx // 3, 2)  # 0..2 -> 3, 3..5 -> 4, 6..8 -> 5
                    return 3  # downsampling_layer của stage 2
                return 6  # stage 3 (downsampling_layer + layers 0..2)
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

        # Sắp xếp backbone từ tầng cao nhất (lid=6 -> lr=backbone_lr) xuống tầng stem (lid=0), rồi tới decoder
        # để optimizer.param_groups[0]['lr'] luôn hiển thị backbone_lr đỉnh trong thanh tiến trình tqdm.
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
        """
        Tham số:
            pixel_values :
                - Khi in_channels=3: Tensor RGB (B, 3, H, W).
                - Khi in_channels=4: Tensor RGB (B, 3, H, W) kèm height_values,
                  hoặc tensor đã ghép sẵn 4 kênh (B, 4, H, W) khi height_values=None.
            height_values: Tensor độ cao 1 kênh DSM hoặc nDSM (B, 1, H, W) hoặc (B, H, W).
            return_features: Nếu True, trả thêm tuple 4 tầng đặc trưng (F1..F4).
        """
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
                        f"Khi không truyền height_values, pixel_values phải có 4 kênh (RGB + DSM/nDSM), "
                        f"nhận được: {pixel_values.shape[1]}"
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
        }
        if self.expected_in_channels == 3:
            result["mask_rgb"] = pred_mask
        else:
            result["mask_rgb_dsm"] = pred_mask
        if aux_logits is not None:
            result["aux_logits"] = aux_logits
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["feature_maps"] = features
        return result
