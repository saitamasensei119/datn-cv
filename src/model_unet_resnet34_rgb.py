"""
Kiến trúc Nhánh cơ sở (Baseline - Chỉ RGB) với U-Net (Backbone ResNet-34):
- Khung xương (Encoder): ResNet-34 tiền huấn luyện trên ImageNet-1K (torchvision).
- Đầu giải mã (Decoder): U-Net đối xứng với 4 khối nối tắt (Skip-Connections)
  và nội suy song tuyến tính (Bilinear Upsampling, align_corners=False).
- Đầu vào: Ảnh trực giao 3 kênh ("R", "G", "B") ở không gian điểm ảnh (B, 3, H, W).
- Đầu ra: Mặt nạ phân đoạn Mask_RGB (kèm xác suất/logits và tùy chọn trích xuất đặc trưng 5 tầng).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


class ConvBNReLU(nn.Module):
    """Khối tích chập kép chuẩn U-Net: 2 x [Conv2d(3x3) -> BatchNorm2d -> ReLU]."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetDecoderBlock(nn.Module):
    """
    Khối giải mã U-Net:
    1. Nội suy song tuyến tính (x2) đặc trưng tầng sâu.
    2. Ghép kênh (Concatenate) với đặc trưng nối tắt (Skip-connection) từ ResNet-34 Encoder.
    3. Đi qua khối tích chập kép ConvBNReLU.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBNReLU(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetResNet34RGBBaseline(nn.Module):
    """
    Mô hình phân đoạn ngữ nghĩa đơn nhánh U-Net với khung xương ResNet-34:
    1. Encoder ResNet-34 (ImageNet-1K): Trích xuất 5 tầng đặc trưng phân cấp:
       - E0 (stem)  : (B,  64, H/2,  W/2)  = (B,  64, 256, 256)
       - E1 (layer1): (B,  64, H/4,  W/4)  = (B,  64, 128, 128)
       - E2 (layer2): (B, 128, H/8,  W/8)  = (B, 128,  64,  64)
       - E3 (layer3): (B, 256, H/16, W/16) = (B, 256,  32,  32)
       - E4 (layer4): (B, 512, H/32, W/32) = (B, 512,  16,  16)
    2. Decoder U-Net đối xứng:
       - D4: Hợp nhất E4 (512) + E3 (256) -> (B, 256, 32, 32)
       - D3: Hợp nhất D4 (256) + E2 (128) -> (B, 128, 64, 64)
       - D2: Hợp nhất D3 (128) + E1 ( 64) -> (B,  64, 128, 128)
       - D1: Hợp nhất D2 ( 64) + E0 ( 64) -> (B,  64, 256, 256)
    3. Final Upsample & Segmentation Head:
       - Nội suy x2 từ (256x256) lên đúng kích thước điểm ảnh gốc (512x512),
         qua khối làm mịn đặc trưng (32 kênh) và tầng phân loại Conv2d(32 -> 6, 1x1).
    """

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 3,
        pretrained: bool = True,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.ignore_index = ignore_index

        try:
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = resnet34(weights=weights)
        except Exception:
            backbone = resnet34(weights=None)

        # Hỗ trợ mở rộng nếu in_channels != 3 (ví dụ ghép thêm nDSM ở giai đoạn sau)
        if in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            with torch.no_grad():
                new_conv.weight[:, :3] = old_conv.weight
                if in_channels > 3:
                    mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                    for c in range(3, in_channels):
                        new_conv.weight[:, c : c + 1] = mean_w
            backbone.conv1 = new_conv

        # Nhánh Encoder (Khung xương ResNet-34) -> dùng BACKBONE_LR = 6e-5
        self.encoder = nn.ModuleDict(
            {
                "stem": nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu),
                "maxpool": backbone.maxpool,
                "layer1": backbone.layer1,
                "layer2": backbone.layer2,
                "layer3": backbone.layer3,
                "layer4": backbone.layer4,
            }
        )

        # Nhánh Decoder (Đầu giải mã U-Net) -> dùng DECODER_LR = 6e-4
        self.decoder = nn.ModuleDict(
            {
                "center": ConvBNReLU(512, 512),
                "up4": UNetDecoderBlock(in_channels=512, skip_channels=256, out_channels=256),
                "up3": UNetDecoderBlock(in_channels=256, skip_channels=128, out_channels=128),
                "up2": UNetDecoderBlock(in_channels=128, skip_channels=64, out_channels=64),
                "up1": UNetDecoderBlock(in_channels=64, skip_channels=64, out_channels=64),
                "final_conv": ConvBNReLU(64, 32),
                "classifier": nn.Conv2d(32, num_classes, kernel_size=1),
            }
        )

        self._init_decoder_weights()

    def _init_decoder_weights(self):
        for m in self.decoder.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_features: bool = False,
    ) -> dict:
        """
        Tham số:
            pixel_values: Tensor ảnh trực giao (B, 3, H, W).
            return_features: Nếu True, trả thêm 5 tầng đặc trưng (E0..E4) từ ResNet-34.
        Trả về:
            dict chứa:
              - 'logits': Tensor (B, num_classes, H, W) ở độ phân giải gốc (512x512).
              - 'probs' : Tensor xác suất softmax (B, num_classes, H, W) khi eval.
              - 'mask_rgb': Mặt nạ phân lớp dự đoán Mask_RGB (B, H, W) kiểu int64.
        """
        _, _, h, w = pixel_values.shape

        # 1. Trích xuất đặc trưng phân cấp qua ResNet-34 Encoder
        e0 = self.encoder["stem"](pixel_values)        # (B,  64, H/2,  W/2)
        e1 = self.encoder["layer1"](self.encoder["maxpool"](e0))  # (B,  64, H/4,  W/4)
        e2 = self.encoder["layer2"](e1)                # (B, 128, H/8,  W/8)
        e3 = self.encoder["layer3"](e2)                # (B, 256, H/16, W/16)
        e4 = self.encoder["layer4"](e3)                # (B, 512, H/32, W/32)

        # 2. Giải mã U-Net qua các kết nối tắt (Skip-Connections)
        center = self.decoder["center"](e4)            # (B, 512, H/32, W/32)
        d4 = self.decoder["up4"](center, e3)           # (B, 256, H/16, W/16)
        d3 = self.decoder["up3"](d4, e2)               # (B, 128, H/8,  W/8)
        d2 = self.decoder["up2"](d3, e1)               # (B,  64, H/4,  W/4)
        d1 = self.decoder["up1"](d2, e0)               # (B,  64, H/2,  W/2)

        # 3. Nội suy song tuyến tính về đúng kích thước điểm ảnh gốc (H, W)
        d0 = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)
        d0 = self.decoder["final_conv"](d0)            # (B,  32, H,    W)
        logits = self.decoder["classifier"](d0)        # (B,   6, H,    W)

        with torch.no_grad():
            mask_rgb = torch.argmax(logits, dim=1)

        result = {
            "logits": logits,
            "mask_rgb": mask_rgb,
        }
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = (e0, e1, e2, e3, e4)
        return result


class CombinedCELossAndDiceLoss(nn.Module):
    """
    Hàm mất mát kết hợp (Mục 3 - MOC_THUC_NGHIEM_BASELINE_RGB.md):
        L_total = 0.5 * L_CE + 0.5 * L_MacroSoftDice
    Tính tổng giao và hợp trên toàn bộ không gian lô và điểm ảnh dims = (0, 2, 3)
    cho từng lớp c in {0..5} với smooth = 1.0, ignore_index = 255.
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
