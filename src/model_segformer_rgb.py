"""
Kiến trúc Nhánh cơ sở (Baseline - Chỉ RGB):
- Khung xương (Backbone): SegFormer MiT-B2 (Mix Transformer B2) tiền huấn luyện.
- Đầu vào: Ảnh trực giao 3 kênh ("R", "G", "B") ở không gian điểm ảnh (B, 3, H, W).
- Đầu ra: Mặt nạ phân đoạn Mask_RGB (kèm xác suất/logits và tùy chọn trích xuất đặc trưng 4 tầng).
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormerRGBBaseline(nn.Module):
    """
    Mô hình phân đoạn ngữ nghĩa đơn nhánh dựa trên SegFormer MiT-B2:
    1. Encoder MiT-B2: Trích xuất 4 tầng đặc trưng đa tỷ lệ:
       - F1: (B,  64, H/4,  W/4)
       - F2: (B, 128, H/8,  W/8)
       - F3: (B, 320, H/16, W/16)
       - F4: (B, 512, H/32, W/32)
    2. All-MLP Decoder Head: Hợp nhất 4 tầng tại độ phân giải (H/4, W/4).
    3. Bilinear Upsampler (x4): Nội suy logits về đúng kích thước điểm ảnh đầu vào (B, C, H, W)
       để tạo mặt nạ dự đoán Mask_RGB.
    """

    def __init__(
        self,
        pretrained_model_name: str = "nvidia/mit-b2",
        num_classes: int = 6,
        ignore_index: int = 255,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.pretrained_model_name = pretrained_model_name
        self.pretrained = pretrained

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
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn thư mục cục bộ "
                    f"qua --pretrained_model_name. Lỗi gốc: {exc}"
                ) from exc
        else:
            # Khởi tạo từ cấu hình chuẩn MiT-B2 (dùng cho kiểm thử nhanh offline / đo độ phức tạp)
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

    def get_param_groups(
        self,
        backbone_lr: float = 6e-5,
        decoder_lr: float = 6e-4,
    ) -> list[dict]:
        """
        Tách nhóm tham số cho Differential Learning Rate:
        - Encoder (MiT-B2 / self.model.segformer): backbone_lr (mặc định 6e-5)
        - All-MLP Decode Head (self.model.decode_head): decoder_lr (mặc định 6e-4)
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
        return_features: bool = False,
    ) -> dict:
        """
        Tham số:
            pixel_values: Tensor ảnh trực giao 3 kênh (R, G, B), shape (B, 3, H, W).
            return_features: Nếu True, trả thêm 4 tầng đặc trưng đa tỷ lệ từ MiT-B2
                             để phục vụ ghép nối (Fusion) với nhánh thứ 2 ở giai đoạn sau.
        Trả về:
            dict chứa:
              - 'logits': Tensor (B, num_classes, H, W) đã nội suy về độ phân giải gốc.
              - 'probs' : Tensor xác suất softmax (B, num_classes, H, W).
              - 'mask_rgb': Mặt nạ phân lớp dự đoán Mask_RGB (B, H, W) kiểu int64.
              - 'hidden_states' (tùy chọn): Tuple 4 tensor đặc trưng (F1, F2, F3, F4).
        """
        _, _, h, w = pixel_values.shape

        outputs = self.model(
            pixel_values=pixel_values,
            output_hidden_states=return_features,
            return_dict=True,
        )

        # Đầu ra từ All-MLP Decoder có kích thước (B, C, H/4, W/4) -> Nội suy x4 về (B, C, H, W)
        logits_low_res = outputs.logits
        logits = F.interpolate(
            logits_low_res,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        with torch.no_grad():
            mask_rgb = torch.argmax(logits, dim=1)

        result = {
            "logits": logits,
            "mask_rgb": mask_rgb,
        }
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = outputs.hidden_states
        return result


class CombinedCELossAndDiceLoss(nn.Module):
    """
    Hàm mất mát kết hợp cho phân đoạn ảnh trực giao đa lớp:
        L_total = ce_weight * L_CrossEntropy + dice_weight * L_MacroSoftDice
    Giúp tối ưu đồng thời độ chính xác toàn cục (Overall Accuracy) và chỉ số mIoU/F1
    trên các lớp diện tích nhỏ như Xe hơi (Car).
    """

    def __init__(
        self,
        num_classes: int = 6,
        ignore_index: int = 255,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce_loss(logits, targets)

        # Tính Multi-class Soft Dice Loss trên các điểm ảnh hợp lệ
        valid_mask = targets != self.ignore_index
        probs = torch.softmax(logits, dim=1)

        targets_clamped = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(targets_clamped, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_mask_4d = valid_mask.unsqueeze(1).float()

        probs = probs * valid_mask_4d
        one_hot = one_hot * valid_mask_4d

        dims = (0, 2, 3)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss_dice = 1.0 - dice_per_class.mean()

        return self.ce_weight * loss_ce + self.dice_weight * loss_dice

