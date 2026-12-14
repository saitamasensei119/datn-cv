"""
Kiến trúc Nhánh Đa phương thức (RGB + DSM) đơn nhánh với SegFormer MiT-B2 (Early Fusion 4 kênh):
- Đầu vào: Ảnh trực giao 3 kênh ("R", "G", "B") + 1 kênh độ cao tương đối cục bộ DSM (D_rel)
  được ghép sớm ở mức điểm ảnh thành tensor 4 kênh X_4ch = [R, G, B, DSM] kích thước (B, 4, H, W).
- Khung xương (Backbone): SegFormer MiT-B2 (nvidia/mit-b2) tiền huấn luyện ImageNet-1K,
  mở rộng tầng Overlap Patch Embedding đầu tiên (patch_embeddings[0].proj) từ 3 -> 4 kênh
  (giữ nguyên trọng số RGB pretrained; kênh thứ 4 khởi tạo bằng 'mean' của 3 kênh RGB hoặc 'zero').
- Đầu giải mã (Decoder): All-MLP Decoder Head hợp nhất 4 tầng đặc trưng (F1..F4) tại (H/4, W/4),
  nội suy song tuyến tính x4 về kích thước gốc (B, 6, H, W) xuất mặt nạ Mask_RGB_DSM.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from src.model_segformer_rgb import CombinedCELossAndDiceLoss

__all__ = [
    "SegFormerRGBDSMEarlyFusion",
    "CombinedCELossAndDiceLoss",
    "adapt_segformer_input_to_4ch",
]


def _find_first_patch_embed_proj(
    model: SegformerForSemanticSegmentation,
) -> tuple[nn.Module, str, nn.Conv2d]:
    """
    Tìm tầng Conv2d đầu tiên (Overlap Patch Embedding Stage 0) trong backbone SegFormer,
    tương thích cả transformers v4 (segformer.encoder.patch_embeddings[0].proj)
    lẫn transformers v5+ (segformer.stages[0].patch_embeddings.proj hoặc các cấu trúc biến thể).
    """
    backbone = getattr(model, "segformer", model)

    # 1. transformers v4: model.segformer.encoder.patch_embeddings[0].proj
    encoder = getattr(backbone, "encoder", None)
    if encoder is not None:
        pe_list = getattr(encoder, "patch_embeddings", None)
        if pe_list is not None and len(pe_list) > 0 and isinstance(getattr(pe_list[0], "proj", None), nn.Conv2d):
            return pe_list[0], "proj", pe_list[0].proj

    # 2. transformers v5+: model.segformer.stages[0].patch_embeddings.proj (hoặc .proj trực tiếp)
    stages = getattr(backbone, "stages", None)
    if stages is not None and len(stages) > 0:
        stage0 = stages[0]
        pe0 = getattr(stage0, "patch_embeddings", None)
        if pe0 is not None and isinstance(getattr(pe0, "proj", None), nn.Conv2d):
            return pe0, "proj", pe0.proj
        if isinstance(getattr(stage0, "proj", None), nn.Conv2d):
            return stage0, "proj", stage0.proj

    # 3. Biến thể phẳng: model.segformer.patch_embeddings[0].proj
    pe_root = getattr(backbone, "patch_embeddings", None)
    if pe_root is not None and len(pe_root) > 0 and isinstance(getattr(pe_root[0], "proj", None), nn.Conv2d):
        return pe_root[0], "proj", pe_root[0].proj

    # 4. Dự phòng tổng quát: tìm module PatchEmbeddings đầu tiên có .proj (nn.Conv2d)
    for _, mod in backbone.named_modules():
        if "patchembed" in type(mod).__name__.lower():
            proj = getattr(mod, "proj", None)
            if isinstance(proj, nn.Conv2d):
                return mod, "proj", proj

    # 5. Dự phòng cuối: tìm nn.Conv2d đầu tiên trong backbone
    for mod in backbone.modules():
        for child_name, child in mod.named_children():
            if isinstance(child, nn.Conv2d):
                return mod, child_name, child

    raise AttributeError(
        f"Không tìm thấy tầng Conv2d Overlap Patch Embedding đầu tiên trong {type(backbone).__name__}."
    )


def adapt_segformer_input_to_4ch(
    model: SegformerForSemanticSegmentation,
    dsm_init: str = "mean",
) -> SegformerForSemanticSegmentation:
    """
    Mở rộng tầng Overlap Patch Embedding đầu tiên (Stage 1: Conv2d 7x7, stride=4)
    của SegFormer từ 3 kênh (RGB) sang 4 kênh (RGB + DSM/nDSM):
      - Kênh 0..2: Sao chép nguyên vẹn trọng số pretrained ImageNet-1K và bias.
      - Kênh 3 (DSM/nDSM):
          + 'mean': Trung bình trọng số của 3 kênh RGB (giữ bộ lọc biên/tương phản pretrained).
          + 'zero': Khởi tạo bằng 0 (bảo toàn 100% đầu ra nhánh RGB ở bước 0 rồi học dần kênh độ cao).
    """
    if dsm_init not in ("mean", "zero"):
        raise ValueError(f"dsm_init chỉ hỗ trợ 'mean' hoặc 'zero', nhận được: {dsm_init}")

    parent_mod, attr_name, old_proj = _find_first_patch_embed_proj(model)
    if old_proj.in_channels == 4:
        model.config.num_channels = 4
        if hasattr(model, "segformer") and hasattr(model.segformer, "config"):
            model.segformer.config.num_channels = 4
        return model

    if old_proj.in_channels != 3:
        raise ValueError(
            f"Kỳ vọng tầng Patch Embedding đầu tiên có 3 kênh đầu vào, nhận được: {old_proj.in_channels}"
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
        if dsm_init == "mean":
            new_proj.weight[:, 3:4, :, :].copy_(old_proj.weight.mean(dim=1, keepdim=True))
        else:
            new_proj.weight[:, 3:4, :, :].zero_()

        if old_proj.bias is not None and new_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias)

    setattr(parent_mod, attr_name, new_proj)
    model.config.num_channels = 4
    if hasattr(model, "segformer") and hasattr(model.segformer, "config"):
        model.segformer.config.num_channels = 4
    return model


class SegFormerRGBDSMEarlyFusion(nn.Module):
    """
    Mô hình phân đoạn ngữ nghĩa đa phương thức đơn nhánh SegFormer MiT-B2 (Early Fusion 4 kênh):
    1. Ghép kênh sớm ở mức điểm ảnh: X_4ch = Concat(X_RGB, X_DSM) -> (B, 4, H, W).
    2. Encoder MiT-B2 (4 kênh đầu vào): Trích xuất 4 tầng đặc trưng đa tỷ lệ:
       - F1: (B,  64, H/4,  W/4)
       - F2: (B, 128, H/8,  W/8)
       - F3: (B, 320, H/16, W/16)
       - F4: (B, 512, H/32, W/32)
    3. All-MLP Decoder Head (decoder_hidden_size=768) + Bilinear Upsampler (x4) về (B, C, H, W).
    """

    def __init__(
        self,
        pretrained_model_name: str = "nvidia/mit-b2",
        num_classes: int = 6,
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

        id2label = {
            0: "Impervious surfaces",
            1: "Building",
            2: "Low vegetation",
            3: "Tree",
            4: "Car",
            5: "Clutter/background",
        }
        label2id = {v: k for k, v in id2label.items()}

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
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn thư mục cục bộ "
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
        """Trả về số kênh đầu vào thực tế của tầng Patch Embedding đầu tiên (4 kênh)."""
        _, _, proj = _find_first_patch_embed_proj(self.model)
        return int(proj.in_channels)

    def get_param_groups(
        self,
        backbone_lr: float = 6e-5,
        decoder_lr: float = 6e-4,
    ) -> list[dict]:
        """
        Tách nhóm tham số cho Differential Learning Rate:
        - Encoder (MiT-B2 4 kênh / self.model.segformer): backbone_lr (mặc định 6e-5)
        - All-MLP Decode Head (self.model.decode_head)  : decoder_lr  (mặc định 6e-4)
        """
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
        """
        Tham số:
            pixel_values: Tensor ảnh RGB (B, 3, H, W) nếu truyền kèm dsm_values,
                          hoặc tensor đã ghép sẵn 4 kênh (B, 4, H, W) nếu dsm_values=None.
            dsm_values  : Tensor kênh DSM (B, 1, H, W) hoặc (B, H, W).
            return_features: Nếu True, trả thêm 4 tầng đặc trưng (F1..F4) từ MiT-B2.
        """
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
                    f"Khi không truyền dsm_values, pixel_values phải là tensor 4 kênh (RGB+DSM), "
                    f"nhận được: {pixel_values.shape[1]}"
                )
            fused_input = pixel_values

        _, _, h, w = fused_input.shape

        outputs = self.model(
            pixel_values=fused_input,
            output_hidden_states=return_features,
            return_dict=True,
        )

        logits = F.interpolate(
            outputs.logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        with torch.no_grad():
            mask_rgb_dsm = torch.argmax(logits, dim=1)

        result = {
            "logits": logits,
            "mask_rgb_dsm": mask_rgb_dsm,
        }
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = outputs.hidden_states
        return result
