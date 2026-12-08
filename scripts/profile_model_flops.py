"""
Script độc lập đo độ phức tạp tính toán (Params & GFLOPs) của các kiến trúc mô hình
trên kích thước mảnh chuẩn 512x512, sử dụng FlopCounterMode tích hợp sẵn trong PyTorch (>= 2.0).

Không cần cài thêm thư viện ngoài và không làm thay đổi các script huấn luyện.
Cách chạy:
    python scripts/profile_model_flops.py
    python scripts/profile_model_flops.py --height 512 --width 512 --save_json experiments/model_flops.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_unet_resnet34_rgb import UNetResNet34RGBBaseline
from src.model_unet_resnet34_rgb_dsm import DualUNetResNet34RGBDSM


def profile_model(model: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> dict:
    """Đo Params (M) và GFLOPs cho 1 lượt suy luận (batch_size=1) bằng FlopCounterMode."""
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with torch.no_grad():
        with FlopCounterMode(display=False) as flop_counter:
            _ = model(*inputs)
        total_flops = flop_counter.get_total_flops()

    gflops = total_flops / 1e9
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_flops": int(total_flops),
        "gflops": round(gflops, 2),
        "gmacs_approx": round(gflops / 2.0, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Đo Params (M) và GFLOPs cho U-Net ResNet-34 (RGB vs RGB+DSM / RGB+nDSM)"
    )
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--save_json", type=str, default=None, help="Đường dẫn file JSON lưu kết quả (tùy chọn)")
    args = parser.parse_args()

    device = torch.device("cpu")
    rgb_dummy = torch.randn(1, 3, args.height, args.width, device=device)
    dsm_dummy = torch.randn(1, 3, args.height, args.width, device=device)

    models_to_profile = [
        (
            "U-Net ResNet-34 (Chỉ RGB)",
            UNetResNet34RGBBaseline(num_classes=args.num_classes, in_channels=3, pretrained=False).to(device),
            (rgb_dummy,),
        ),
        (
            "Dual-UNet ResNet-34 (RGB + DSM / nDSM)",
            DualUNetResNet34RGBDSM(
                num_classes=args.num_classes,
                rgb_in_channels=3,
                dsm_in_channels=3,
                pretrained=False,
            ).to(device),
            (rgb_dummy, dsm_dummy),
        ),
    ]

    results = {}
    print("=" * 94)
    print(f"ĐO ĐỘ PHỨC TẠP MÔ HÌNH (Input: 1 x C x {args.height} x {args.width} | PyTorch {torch.__version__})")
    print("=" * 94)
    print(f"{'Mô hình':<40} | {'Params (M)':>11} | {'GFLOPs':>10} | {'~GMACs':>10} | {'Tăng vs RGB':>13}")
    print("-" * 94)

    base_gflops = None
    for name, model, dummy_inputs in models_to_profile:
        stats = profile_model(model, dummy_inputs)
        results[name] = stats
        if base_gflops is None:
            base_gflops = stats["gflops"]
            delta_str = "Baseline"
        else:
            ratio = ((stats["gflops"] - base_gflops) / max(base_gflops, 1e-9)) * 100.0
            delta_str = f"+{ratio:.1f}%"
        print(
            f"{name:<40} | {stats['total_params_m']:>10.2f}M | {stats['gflops']:>10.2f} | "
            f"{stats['gmacs_approx']:>10.2f} | {delta_str:>13}"
        )
    print("=" * 94)
    print("Ghi chú: FlopCounterMode đếm chuẩn FLOPs (1 MAC = 2 FLOPs).")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "input_shape": [1, 3, args.height, args.width],
                    "pytorch_version": torch.__version__,
                    "models": results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"- Đã lưu JSON tại: {out_path}")


if __name__ == "__main__":
    main()
