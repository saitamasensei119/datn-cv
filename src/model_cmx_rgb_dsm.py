"""
Kiến trúc Nhánh Đa phương thức (RGB + DSM) với CMX (Cross-Modal Fusion for RGB-X Semantic Segmentation
with Transformers, Zhang et al., IEEE T-ITS 2023) sử dụng hai nhánh khung xương SegFormer MiT-B2:
- Nhánh Khung xương 1 (rgb_encoder): SegFormer MiT-B2 (nvidia/mit-b2) tiền huấn luyện ImageNet-1K cho ảnh RGB (3 kênh).
- Nhánh Khung xương 2 (dsm_encoder): SegFormer MiT-B2 (nvidia/mit-b2) tiền huấn luyện ImageNet-1K cho đặc trưng hình học DSM
  (mặc định 3 kênh bất biến địa hình: [D_rel, Z_local, ||∇D||_2]; hỗ trợ tùy chọn 1 kênh).
- 4 khối CM-FRM (Cross-Modal Feature Rectification Module) đặt xen kẽ sau mỗi tầng (Stage 1..4):
  hiệu chỉnh nhiễu 2 chiều theo cả kênh (ChannelWeights) và không gian (SpatialWeights), rồi truyền tiếp đặc trưng đã hiệu chỉnh
  vào Stage kế tiếp của hai nhánh Encoder.
- 4 khối FFM (Feature Fusion Module) tại 4 tỷ lệ (1/4, 1/8, 1/16, 1/32):
  trao đổi ngữ cảnh toàn cục bằng Efficient Linear Cross-Attention (tính toán an toàn ở FP32 khi bật AMP FP16)
  và trộn đặc trưng không gian-kênh qua ChannelEmbed (Conv1x1 + DWConv3x3 + Residual + BatchNorm2d).
- Đầu giải mã (decode_head): All-MLP Decode Head (SegformerDecodeHead, decoder_hidden_size=768) đồng nhất với
  SegFormer MiT-B2 RGB & Early Fusion 4 kênh, nội suy song tuyến tính x4 về kích thước gốc (B, 6, H, W).
"""

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import SegformerConfig, SegformerModel
from transformers.models.segformer.modeling_segformer import SegformerDecodeHead

from src.model_segformer_rgb import CombinedCELossAndDiceLoss

__all__ = [
    "ChannelWeights",
    "SpatialWeights",
    "FeatureRectifyModule",
    "CrossAttention",
    "CrossPath",
    "ChannelEmbed",
    "FeatureFusionModule",
    "CMXMiTB2RGBDSM",
    "CombinedCELossAndDiceLoss",
]


def _find_first_patch_embed_proj(backbone: nn.Module) -> tuple[nn.Module, str, nn.Conv2d]:
    """
    Tìm tầng Conv2d đầu tiên (Overlap Patch Embedding Stage 0) trong SegformerModel,
    tương thích cả transformers v4 (encoder.patch_embeddings[0].proj) và v5+ (stages[0]...).
    """
    encoder = getattr(backbone, "encoder", None)
    if encoder is not None:
        pe_list = getattr(encoder, "patch_embeddings", None)
        if pe_list is not None and len(pe_list) > 0 and isinstance(getattr(pe_list[0], "proj", None), nn.Conv2d):
            return pe_list[0], "proj", pe_list[0].proj

    stages = getattr(backbone, "stages", None)
    if stages is not None and len(stages) > 0:
        stage0 = stages[0]
        pe0 = getattr(stage0, "patch_embeddings", None)
        if pe0 is not None and isinstance(getattr(pe0, "proj", None), nn.Conv2d):
            return pe0, "proj", pe0.proj
        if isinstance(getattr(stage0, "proj", None), nn.Conv2d):
            return stage0, "proj", stage0.proj

    for _, mod in backbone.named_modules():
        if "patchembed" in type(mod).__name__.lower():
            proj = getattr(mod, "proj", None)
            if isinstance(proj, nn.Conv2d):
                return mod, "proj", proj

    for mod in backbone.modules():
        for child_name, child in mod.named_children():
            if isinstance(child, nn.Conv2d):
                return mod, child_name, child

    raise AttributeError(
        f"Không tìm thấy tầng Conv2d Overlap Patch Embedding đầu tiên trong {type(backbone).__name__}."
    )


def _adapt_backbone_input_channels(
    backbone: SegformerModel,
    in_channels: int,
    init_mode: str = "mean",
) -> SegformerModel:
    """
    Điều chỉnh số kênh đầu vào của nhánh MiT-B2 khi in_channels != 3 (ví dụ dsm_in_channels=1).
    """
    if in_channels == 3:
        return backbone
    if in_channels not in (1, 3):
        raise ValueError(f"Nhánh DSM của CMX chỉ hỗ trợ 1 hoặc 3 kênh, nhận được: {in_channels}")

    parent_mod, attr_name, old_proj = _find_first_patch_embed_proj(backbone)
    if old_proj.in_channels == in_channels:
        backbone.config.num_channels = in_channels
        return backbone

    new_proj = nn.Conv2d(
        in_channels=in_channels,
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
        if in_channels == 1:
            if init_mode == "zero":
                new_proj.weight.zero_()
            else:
                new_proj.weight.copy_(old_proj.weight.mean(dim=1, keepdim=True))
        if old_proj.bias is not None and new_proj.bias is not None:
            new_proj.bias.copy_(old_proj.bias)

    setattr(parent_mod, attr_name, new_proj)
    backbone.config.num_channels = in_channels
    return backbone


def _forward_segformer_stage(
    backbone: SegformerModel,
    x: torch.Tensor,
    stage_idx: int,
    use_grad_checkpoint: bool = False,
) -> torch.Tensor:
    """
    Thực thi đúng 1 tầng (stage_idx in 0..3) của SegformerModel và luôn trả về tensor 4D (B, C, H, W),
    tương thích cả transformers v4 (encoder.patch_embeddings / block / layer_norm) và v5+ (stages).
    """
    batch_size = x.shape[0]
    encoder = getattr(backbone, "encoder", None)

    if encoder is not None and hasattr(encoder, "patch_embeddings"):
        embedding_layer = encoder.patch_embeddings[stage_idx]
        block_layer = encoder.block[stage_idx]
        norm_layer = encoder.layer_norm[stage_idx]

        hidden_states, height, width = embedding_layer(x)
        for blk in block_layer:
            if use_grad_checkpoint and backbone.training:
                def _run_blk(hs: torch.Tensor, _blk=blk, _h=height, _w=width) -> torch.Tensor:
                    out = _blk(hs, _h, _w, False)
                    return out[0] if isinstance(out, tuple) else out

                hidden_states = grad_checkpoint(_run_blk, hidden_states, use_reentrant=False)
            else:
                layer_outputs = blk(hidden_states, height, width, False)
                hidden_states = layer_outputs[0] if isinstance(layer_outputs, tuple) else layer_outputs

        hidden_states = norm_layer(hidden_states)
        hidden_states = hidden_states.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
        return hidden_states

    # Dự phòng cho cấu trúc transformers v5+ nếu có backbone.stages
    stages = getattr(backbone, "stages", None)
    if stages is not None:
        stage = stages[stage_idx]
        if use_grad_checkpoint and backbone.training:
            out = grad_checkpoint(lambda t: stage(t), x, use_reentrant=False)
        else:
            out = stage(x)
        if isinstance(out, tuple):
            out = out[0]
        if out.ndim == 3:
            side = int(math.isqrt(out.shape[1]))
            out = out.reshape(batch_size, side, side, -1).permute(0, 3, 1, 2).contiguous()
        return out

    raise RuntimeError(
        f"Không xác định được cấu trúc tầng Encoder của {type(backbone).__name__} ở stage_idx={stage_idx}."
    )


class ChannelWeights(nn.Module):
    """Nhánh ước lượng trọng số hiệu chỉnh theo kênh của CM-FRM (AvgPool + MaxPool của cả 2 phương thức)."""

    def __init__(self, dim: int, reduction: int = 1):
        super().__init__()
        self.dim = dim
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        hidden_dim = max((dim * 2) // reduction, 16)
        self.mlp = nn.Sequential(
            nn.Linear(dim * 4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim * 2),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, _, _ = x1.shape
        x = torch.cat((x1, x2), dim=1)  # (B, 2C, H, W)
        avg = self.avg_pool(x).view(b, 2 * c)
        mx = self.max_pool(x).view(b, 2 * c)
        y = torch.cat((avg, mx), dim=1)  # (B, 4C)
        weights = self.mlp(y).view(b, 2, c, 1, 1)
        return weights[:, 0], weights[:, 1]


class SpatialWeights(nn.Module):
    """Nhánh ước lượng bản đồ trọng số hiệu chỉnh theo không gian của CM-FRM."""

    def __init__(self, dim: int, reduction: int = 1):
        super().__init__()
        hidden_dim = max(dim // reduction, 16)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim * 2, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 2, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((x1, x2), dim=1)  # (B, 2C, H, W)
        weights = self.mlp(x)  # (B, 2, H, W)
        return weights[:, 0:1], weights[:, 1:2]


class FeatureRectifyModule(nn.Module):
    """
    CM-FRM (Cross-Modal Feature Rectification Module):
    Hiệu chỉnh 2 chiều giữa đặc trưng RGB (x1) và DSM (x2) bằng tổ hợp trọng số kênh và không gian:
        out_x1 = x1 + lambda_c * (c_w2 * x2) + lambda_s * (s_w2 * x2)
        out_x2 = x2 + lambda_c * (c_w1 * x1) + lambda_s * (s_w1 * x1)
    """

    def __init__(
        self,
        dim: int,
        reduction: int = 1,
        lambda_c: float = 0.5,
        lambda_s: float = 0.5,
    ):
        super().__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
        self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_w1, c_w2 = self.channel_weights(x1, x2)
        s_w1, s_w2 = self.spatial_weights(x1, x2)
        out_x1 = x1 + self.lambda_c * (c_w2 * x2) + self.lambda_s * (s_w2 * x2)
        out_x2 = x2 + self.lambda_c * (c_w1 * x1) + self.lambda_s * (s_w1 * x1)
        return out_x1, out_x2


class CrossAttention(nn.Module):
    """
    Efficient Global Linear Cross-Attention trong khối FFM của CMX (độ phức tạp O(N * d^2)):
    Tính ma trận ngữ cảnh toàn cục G = Softmax_N(K)^T @ V kích thước (head_dim x head_dim)
    rồi truy vấn chéo giữa hai phương thức. Tích hợp ép tính toán ở float32 để tuyệt đối tránh tràn số FP16.
    """

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) phải chia hết cho num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q1 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.q2 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, c = x1.shape
        orig_dtype = x1.dtype

        q1 = self.q1(x1).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv1 = self.kv1(x1).reshape(b, n, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k1, v1 = kv1[0], kv1[1]

        q2 = self.q2(x2).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv2 = self.kv2(x2).reshape(b, n, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k2, v2 = kv2[0], kv2[1]

        # Thực thi softmax và tích ngữ cảnh trên float32 để ổn định hoàn toàn dưới AMP FP16
        with torch.amp.autocast("cuda", enabled=False):
            q1_f = F.softmax(q1.float(), dim=-1)
            q2_f = F.softmax(q2.float(), dim=-1)
            k1_f = F.softmax(k1.float(), dim=-2)
            k2_f = F.softmax(k2.float(), dim=-2)
            v1_f = v1.float()
            v2_f = v2.float()

            ctx1 = torch.matmul(k1_f.transpose(-2, -1), v1_f)  # (B, heads, d, d)
            ctx2 = torch.matmul(k2_f.transpose(-2, -1), v2_f)  # (B, heads, d, d)

            out1 = torch.matmul(q1_f, ctx2) * self.scale  # (B, heads, N, d)
            out2 = torch.matmul(q2_f, ctx1) * self.scale  # (B, heads, N, d)

        out1 = out1.transpose(1, 2).reshape(b, n, c).to(dtype=orig_dtype)
        out2 = out2.transpose(1, 2).reshape(b, n, c).to(dtype=orig_dtype)
        return out1, out2


class CrossPath(nn.Module):
    """Giai đoạn trao đổi thông tin đa phương thức (Information Exchange) trong khối FFM."""

    def __init__(self, dim: int, reduction: int = 1, num_heads: int = 8):
        super().__init__()
        mid_dim = dim // reduction
        self.channel_proj1 = nn.Linear(dim, mid_dim * 2)
        self.channel_proj2 = nn.Linear(dim, mid_dim * 2)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.cross_attn = CrossAttention(dim=mid_dim, num_heads=num_heads)
        self.end_proj1 = nn.Linear(mid_dim * 2, dim)
        self.end_proj2 = nn.Linear(mid_dim * 2, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y1, u1 = self.act1(self.channel_proj1(x1)).chunk(2, dim=-1)
        y2, u2 = self.act2(self.channel_proj2(x2)).chunk(2, dim=-1)
        v1, v2 = self.cross_attn(u1, u2)
        y1 = torch.cat((y1, v1), dim=-1)
        y2 = torch.cat((y2, v2), dim=-1)
        out_x1 = self.norm1(x1 + self.end_proj1(y1))
        out_x2 = self.norm2(x2 + self.end_proj2(y2))
        return out_x1, out_x2


class ChannelEmbed(nn.Module):
    """Giai đoạn nhúng trộn không gian-kênh (Spatial-Channel Mixing) với DWConv3x3 + Residual + BatchNorm2d."""

    def __init__(self, in_channels: int, out_channels: int, reduction: int = 1):
        super().__init__()
        self.out_channels = out_channels
        mid_channels = max(in_channels // reduction, out_channels)
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=True),
            nn.Conv2d(
                mid_channels,
                mid_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=mid_channels,
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True),
        )
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.residual(x) + self.channel_embed(x))


class FeatureFusionModule(nn.Module):
    """
    FFM (Feature Fusion Module) của CMX:
    1. Trải phẳng đặc trưng 2 nhánh -> CrossPath (trao đổi toàn cục bằng Cross-Attention).
    2. Khôi phục dạng 2D, ghép kênh (2C) -> ChannelEmbed (DWConv3x3 + Residual + BN) -> (B, C, H, W).
    """

    def __init__(self, dim: int, reduction: int = 1, num_heads: int = 8):
        super().__init__()
        self.cross = CrossPath(dim=dim, reduction=reduction, num_heads=num_heads)
        self.channel_emb = ChannelEmbed(in_channels=dim * 2, out_channels=dim, reduction=reduction)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x1.shape
        x1_seq = x1.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x2_seq = x2.flatten(2).transpose(1, 2)  # (B, H*W, C)
        x1_ex, x2_ex = self.cross(x1_seq, x2_seq)
        x1_2d = x1_ex.transpose(1, 2).reshape(b, c, h, w).contiguous()
        x2_2d = x2_ex.transpose(1, 2).reshape(b, c, h, w).contiguous()
        merged = torch.cat((x1_2d, x2_2d), dim=1)  # (B, 2C, H, W)
        return self.channel_emb(merged)


class CMXMiTB2RGBDSM(nn.Module):
    """
    Mô hình phân đoạn ngữ nghĩa đa phương thức CMX với 2 nhánh Encoder SegFormer MiT-B2:
    1. rgb_encoder (nvidia/mit-b2, 3 kênh) & dsm_encoder (nvidia/mit-b2, 3 kênh mặc định hoặc 1 kênh).
    2. Tại mỗi tầng i = 0..3 (C = [64, 128, 320, 512]):
       - Trích xuất đặc trưng tầng i của 2 nhánh.
       - Hiệu chỉnh 2 chiều qua CM-FRM[i] -> (x_rgb_rect, x_dsm_rect) truyền tiếp vào tầng i+1.
       - Hợp nhất qua FFM[i] -> F_i^fused kích thước (B, C_i, H_i, W_i).
    3. All-MLP Decode Head (SegformerDecodeHead, decoder_hidden_size=768) + nội suy song tuyến tính x4
       về kích thước ảnh gốc (B, num_classes, H, W).
    """

    def __init__(
        self,
        pretrained_model_name: str = "nvidia/mit-b2",
        num_classes: int = 6,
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
                self.rgb_encoder = SegformerModel.from_pretrained(pretrained_model_name)
                self.dsm_encoder = SegformerModel.from_pretrained(pretrained_model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Không thể tải trọng số pretrained SegFormer MiT-B2 từ '{pretrained_model_name}'. "
                    f"Kiểm tra kết nối mạng/Hugging Face cache trên Server hoặc truyền đường dẫn thư mục cục bộ "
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

        # 4 khối CM-FRM và 4 khối FFM theo 4 tỷ lệ [64, 128, 320, 512]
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

        # Đầu giải mã All-MLP Decode Head chuẩn SegFormer (decoder_hidden_size=768)
        dec_cfg = SegformerConfig(**enc_cfg.to_dict())
        dec_cfg.decoder_hidden_size = decoder_hidden_size
        dec_cfg.num_labels = num_classes
        dec_cfg.id2label = id2label
        dec_cfg.label2id = label2id
        dec_cfg.reshape_last_stage = True
        self.decode_head = SegformerDecodeHead(dec_cfg)

        self._init_fusion_weights()

    def _init_fusion_weights(self):
        """Khởi tạo trọng số chuẩn CMX cho các khối mới (CM-FRM & FFM), bảo toàn trọng số pretrained của 2 Encoder."""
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
        """
        Tách nhóm tham số cho Differential Learning Rate (đồng bộ 100% với Dual-UNet & SegFormer):
        - Backbone (rgb_encoder + dsm_encoder, pretrained ImageNet-1K): backbone_lr (mặc định 6e-5)
        - Fusion + Decoder (frms + ffms + decode_head, khởi tạo mới) : decoder_lr  (mặc định 6e-4)
        """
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
        """
        Tham số:
            pixel_values: Tensor ảnh trực giao RGB (B, 3, H, W).
            dsm_values  : Tensor hình học DSM cục bộ (B, 3, H, W) hoặc (B, 1, H, W).
            return_features: Nếu True, trả thêm tuple 4 tầng đặc trưng đã hợp nhất (F1..F4).
        Trả về:
            dict gồm:
              - 'logits'      : Tensor (B, num_classes, H, W) ở độ phân giải gốc (512x512).
              - 'probs'       : Tensor xác suất softmax (B, num_classes, H, W) khi eval.
              - 'mask_rgb_dsm': Mặt nạ phân lớp dự đoán (B, H, W) kiểu int64.
        """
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
            # 1. Hiệu chỉnh 2 chiều CM-FRM -> truyền tiếp vào Stage kế tiếp
            x_rgb, x_dsm = self.frms[stage_idx](x_rgb, x_dsm)
            # 2. Hợp nhất FFM -> đặc trưng đa tỷ lệ đưa vào All-MLP Decode Head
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
        }
        if not self.training:
            result["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            result["hidden_states"] = tuple(fused_features)
        return result
