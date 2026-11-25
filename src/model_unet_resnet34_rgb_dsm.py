"""
Kiến trúc Nhánh Đa phương thức (RGB + DSM) với Dual-Encoder U-Net (Backbone ResNet-34):
- Nhánh Khung xương 1 (rgb_encoder): ResNet-34 tiền huấn luyện trên ImageNet-1K cho ảnh trực giao RGB (3 kênh).
- Nhánh Khung xương 2 (dsm_encoder): ResNet-34 tiền huấn luyện trên ImageNet-1K cho đặc trưng hình học DSM (3 kênh).
- Khối Hợp nhất Đa tầng (fusion_blocks): 5 khối SE-Gated Residual Fusion tại 5 tầng đặc trưng (E0..E4),
  ghép nối và chọn lọc thông tin độ cao DSM bổ trợ vào nhánh RGB thông qua cổng chú ý kênh Squeeze-and-Excitation.
- Đầu giải mã (decoder): U-Net đối xứng với 4 khối nối tắt (Skip-Connections) và nội suy song tuyến tính
  (Bilinear Upsampling, align_corners=False) đồng nhất với nhánh U-Net RGB cơ sở.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from src.model_unet_resnet34_rgb import (
    CombinedCELossAndDiceLoss,
    ConvBNReLU,
    UNetDecoderBlock,
)


class SEGatedResidualFusion(nn.Module):
    """
    Khối hợp nhất đặc trưng đa phương thức SE-Gated Residual Fusion tại mỗi tầng E_i (i in 0..4):
      1. Ghép kênh đặc trưng Quang phổ (E_i^RGB) và Hình học Độ cao (E_i^DSM) -> (B, 2*C, H, W).
      2. Nén và tinh chỉnh không gian-kênh qua Conv1x1 + BN + ReLU và Conv3x3 + BN + ReLU -> F_tilde (B, C, H, W).
      3. Tính cổng chú ý kênh Squeeze-and-Excitation: g = Sigmoid(MLP(GAP(F_tilde))) -> (B, C, 1, 1).
      4. Cộng nối tắt neo theo nhánh RGB: F_i = E_i^RGB + g * F_tilde.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid_ch = max(channels // reduction, 8)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.se_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid_ch, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, feat_rgb: torch.Tensor, feat_dsm: torch.Tensor) -> torch.Tensor:
        concat_feat = torch.cat([feat_rgb, feat_dsm], dim=1)
        fused = self.fuse_conv(concat_feat)
        gate = self.se_gate(fused)
        return feat_rgb + gate * fused


def _build_resnet34_encoder(in_channels: int = 3, pretrained: bool = True) -> nn.ModuleDict:
    """Khởi tạo 1 nhánh ResNet-34 Encoder chia thành 5 tầng phân cấp (stem, layer1..layer4)."""
    try:
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)
    except Exception:
        backbone = resnet34(weights=None)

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
            if in_channels == 1:
                new_conv.weight.copy_(old_conv.weight.sum(dim=1, keepdim=True))
            else:
                new_conv.weight[:, :3] = old_conv.weight
                mean_w = old_conv.weight.mean(dim=1, keepdim=True)
                for c in range(3, in_channels):
                    new_conv.weight[:, c : c + 1] = mean_w
        backbone.conv1 = new_conv

    return nn.ModuleDict(
        {
            "stem": nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu),
            "maxpool": backbone.maxpool,
            "layer1": backbone.layer1,
            "layer2": backbone.layer2,
            "layer3": backbone.layer3,
            "layer4": backbone.layer4,
        }
    )


class DualUNetResNet34RGBDSM(nn.Module):
    """
    Mô hình phân đoạn ngữ nghĩa đa phương thức Dual-Encoder U-Net (Backbone ResNet-34):
    1. Hai nhánh Encoder ResNet-34 (ImageNet-1K) cho RGB và DSM trích xuất 5 tầng đặc trưng:
       - E0 (stem)  : (B,  64, H/2,  W/2)  = (B,  64, 256, 256)
       - E1 (layer1): (B,  64, H/4,  W/4)  = (B,  64, 128, 128)
       - E2 (layer2): (B, 128, H/8,  W/8)  = (B, 128,  64,  64)
       - E3 (layer3): (B, 256, H/16, W/16) = (B, 256,  32,  32)
       - E4 (layer4): (B, 512, H/32, W/32) = (B, 512,  16,  16)
    2. 5 khối hợp nhất SE-Gated Residual Fusion (F0..F4):
       - Hợp nhất từng cặp (E_i^RGB, E_i^DSM) -> F_i (i in 0..4).
    3. Decoder U-Net đối xứng:
       - Giải mã từ F4 -> F3 -> F2 -> F1 -> F0 và nội suy song tuyến tính về (B, 6, 512, 512).
    """

    def __init__(
        self,
        num_classes: int = 6,
        rgb_in_channels: int = 3,
        dsm_in_channels: int = 3,
        pretrained: bool = True,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.rgb_in_channels = rgb_in_channels
        self.dsm_in_channels = dsm_in_channels
        self.ignore_index = ignore_index

        # 1. Hai nhánh Khung xương ResNet-34 -> dùng BACKBONE_LR = 6e-5
        self.rgb_encoder = _build_resnet34_encoder(in_channels=rgb_in_channels, pretrained=pretrained)
        self.dsm_encoder = _build_resnet34_encoder(in_channels=dsm_in_channels, pretrained=pretrained)

        # 2. Năm khối hợp nhất đặc trưng đa tầng (E0..E4) -> dùng DECODER_LR = 6e-4
        self.fusion_blocks = nn.ModuleDict(
            {
                "f0": SEGatedResidualFusion(channels=64),
                "f1": SEGatedResidualFusion(channels=64),
                "f2": SEGatedResidualFusion(channels=128),
                "f3": SEGatedResidualFusion(channels=256),
                "f4": SEGatedResidualFusion(channels=512),
            }
        )

        # 3. Nhánh Decoder U-Net đối xứng -> dùng DECODER_LR = 6e-4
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

        self._init_new_weights()

    def _init_new_weights(self):
        for module_group in [self.fusion_blocks, self.decoder]:
            for m in module_group.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _forward_encoder(encoder: nn.ModuleDict, x: torch.Tensor):
        e0 = encoder["stem"](x)
        e1 = encoder["layer1"](encoder["maxpool"](e0))
        e2 = encoder["layer2"](e1)
        e3 = encoder["layer3"](e2)
        e4 = encoder["layer4"](e3)
        return e0, e1, e2, e3, e4

    def forward(
        self,
        pixel_values: torch.Tensor,
        dsm_values: torch.Tensor,
        return_features: bool = False,
    ) -> dict:
        """
        Tham số:
            pixel_values: Tensor ảnh trực giao RGB (B, 3, H, W).
            dsm_values  : Tensor hình học độ cao DSM cục bộ (B, 3, H, W).
            return_features: Nếu True, trả thêm 5 tầng đặc trưng đã hợp nhất (F0..F4).
        Trả về:
            dict chứa:
              - 'logits'      : Tensor (B, num_classes, H, W) ở độ phân giải gốc (512x512).
              - 'probs'       : Tensor xác suất softmax (B, num_classes, H, W) khi eval.
              - 'mask_rgb_dsm': Mặt nạ phân lớp dự đoán (B, H, W) kiểu int64.
        """
        _, _, h, w = pixel_values.shape

        # 1. Trích xuất đặc trưng phân cấp từ 2 nhánh ResNet-34
        r0, r1, r2, r3, r4 = self._forward_encoder(self.rgb_encoder, pixel_values)
        s0, s1, s2, s3, s4 = self._forward_encoder(self.dsm_encoder, dsm_values)

        # 2. Hợp nhất đặc trưng đa phương thức tại 5 tầng (Mid-level Fusion)
        f0 = self.fusion_blocks["f0"](r0, s0)  # (B,  64, H/2,  W/2)
        f1 = self.fusion_blocks["f1"](r1, s1)  # (B,  64, H/4,  W/4)
        f2 = self.fusion_blocks["f2"](r2, s2)  # (B, 128, H/8,  W/8)
        f3 = self.fusion_blocks["f3"](r3, s3)  # (B, 256, H/16, W/16)
        f4 = self.fusion_blocks["f4"](r4, s4)  # (B, 512, H/32, W/32)

        # 3. Giải mã U-Net đối xứng qua các kết nối tắt (Skip-Connections)
        center = self.decoder["center"](f4)    # (B, 512, H/32, W/32)
        d4 = self.decoder["up4"](center, f3)   # (B, 256, H/16, W/16)
        d3 = self.decoder["up3"](d4, f2)       # (B, 128, H/8,  W/8)
        d2 = self.decoder["up2"](d3, f1)       # (B,  64, H/4,  W/4)
        d1 = self.decoder["up1"](d2, f0)       # (B,  64, H/2,  W/2)

        # 4. Nội suy song tuyến tính về đúng kích thước điểm ảnh gốc (H, W)
        d0 = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)
        d0 = self.decoder["final_conv"](d0)    # (B,  32, H,    W)
        logits = self.decoder["classifier"](d0)  # (B,   6, H,    W)

        with torch.no_grad():
            pred_mask = torch.argmax(logits, dim=1)

        result = {
            "logits": logits,
            "mask_rgb_dsm": pred_mask,
            "mask_rgb": pred_mask,  # Tương thích ngược với các hàm đánh giá chung
        }
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = (f0, f1, f2, f3, f4)
        return result
