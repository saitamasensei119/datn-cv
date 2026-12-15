"""
Script đo độ phức tạp tính toán (Params, GFLOPs, GMACs) và tốc độ suy luận (Latency, FPS)
cho các kiến trúc phân đoạn ngữ nghĩa trong đồ án ISPRS Potsdam (512x512):
  1. U-Net ResNet-34 Baseline (Chỉ RGB)
  2. Dual-Encoder U-Net ResNet-34 (Đa phương thức RGB + DSM / RGB + nDSM)
  3. ConvNeXt V2-Tiny + UPerNet (Chỉ RGB - 3 kênh)
  4. ConvNeXt V2-Tiny + UPerNet Early Fusion (RGB + DSM / RGB + nDSM - 4 kênh)

Sử dụng torch.utils.flop_counter.FlopCounterMode tích hợp sẵn trong PyTorch 2.1+
(không cần cài đặt thêm thư viện ngoài như thop/fvcore).

Ví dụ sử dụng:
  # Đo Params, GFLOPs, GMACs trên CPU (mặc định 512x512)
  python scripts/profile_flops.py

  # Chỉ đo 2 cấu hình ConvNeXt V2-Tiny + UPerNet
  python scripts/profile_flops.py --model convnextv2

  # In thêm bảng chi tiết FLOPs theo từng tầng/module
  python scripts/profile_flops.py --breakdown

  # Đo thêm Latency (ms) & FPS trên GPU với FP16 và xuất ra file JSON
  python scripts/profile_flops.py --benchmark --fp16 --save_json experiments/model_complexity_profile.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.model_convnextv2_seg import ConvNeXtV2TinyUPerNet
from src.model_unet_resnet34_rgb import UNetResNet34RGBBaseline
from src.model_unet_resnet34_rgb_dsm import DualUNetResNet34RGBDSM


def count_params_m(model: torch.nn.Module) -> tuple[float, float]:
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return total_m, trainable_m


def measure_flops(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    display_breakdown: bool = False,
) -> tuple[float, float]:
    """
    Đo FLOPs bằng FlopCounterMode của PyTorch (quy ước 1 MAC = 2 FLOPs).
    Trả về (gflops, gmacs) cho 1 ảnh đầu vào (batch_size = 1).
    """
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=display_breakdown) as flop_counter:
        _ = model(*inputs)

    total_flops = flop_counter.get_total_flops()
    gflops = total_flops / 1e9
    gmacs = total_flops / 2e9
    return gflops, gmacs


def benchmark_latency(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    device: torch.device,
    use_fp16: bool = False,
    warmup: int = 10,
    iters: int = 50,
) -> dict:
    """
    Đo Latency trung bình (ms/batch, ms/ảnh) và Throughput (FPS = ảnh/giây).
    """
    model.eval()
    batch_size = int(inputs[0].shape[0])
    amp_enabled = use_fp16 and device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                _ = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                _ = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_sec = time.perf_counter() - t0

    ms_per_batch = (elapsed_sec / iters) * 1000.0
    ms_per_img = ms_per_batch / batch_size
    fps = (iters * batch_size) / max(elapsed_sec, 1e-12)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "batch_size": batch_size,
        "precision": "fp16" if amp_enabled else "fp32",
        "latency_ms_per_batch": round(ms_per_batch, 3),
        "latency_ms_per_image": round(ms_per_img, 3),
        "throughput_fps": round(fps, 2),
        "peak_vram_allocated_mb": round(peak_vram_mb, 2),
    }


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("[WARN] Không tìm thấy GPU CUDA, tự động chuyển sang CPU.")
        return torch.device("cpu")
    return torch.device(device_arg)


def main():
    parser = argparse.ArgumentParser(
        description="Đo Params, GFLOPs, GMACs và Latency/FPS cho U-Net ResNet-34 & ConvNeXt V2-Tiny UPerNet"
    )
    parser.add_argument("--img_size", type=int, default=512, help="Kích thước ảnh đầu vào H=W (mặc định: 512)")
    parser.add_argument("--num_classes", type=int, default=6, help="Số lớp phân đoạn (mặc định: 6)")
    parser.add_argument(
        "--model",
        type=str,
        choices=["all", "rgb", "dual", "convnextv2", "convnextv2_rgb", "convnextv2_early4ch"],
        default="all",
        help="Chọn mô hình cần đo (mặc định: all)",
    )
    parser.add_argument(
        "--decoder_hidden_size",
        type=int,
        default=256,
        help="Số kênh ẩn UPerNet cho ConvNeXt V2-Tiny (mặc định: 256)",
    )
    parser.add_argument(
        "--no_aux_head",
        action="store_true",
        help="Tắt Auxiliary Head khi khởi tạo ConvNeXt V2-Tiny UPerNet",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="In chi tiết FLOPs theo từng module/phép toán từ FlopCounterMode",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Đo thêm tốc độ suy luận (Latency ms/ảnh & FPS)",
    )
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size khi đo Latency/FPS (mặc định: 1)")
    parser.add_argument("--fp16", action="store_true", help="Bật AMP FP16 khi đo Latency/FPS trên CUDA")
    parser.add_argument("--warmup", type=int, default=10, help="Số vòng warmup trước khi bấm giờ")
    parser.add_argument("--iters", type=int, default=50, help="Số vòng lặp đo trung bình Latency/FPS")
    parser.add_argument("--save_json", type=str, default=None, help="Đường dẫn lưu kết quả JSON (tùy chọn)")
    args = parser.parse_args()

    device = resolve_device(args.device)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    h = w = args.img_size

    specs = []
    if args.model in ("all", "rgb"):
        specs.append(
            (
                "unet_r34_rgb",
                "U-Net ResNet-34 (Chỉ RGB)",
                lambda: UNetResNet34RGBBaseline(num_classes=args.num_classes, in_channels=3, pretrained=False),
                (3,),
            )
        )
    if args.model in ("all", "dual"):
        specs.append(
            (
                "dual_unet_r34_rgb_height",
                "Dual-UNet ResNet-34 (RGB + DSM/nDSM)",
                lambda: DualUNetResNet34RGBDSM(
                    num_classes=args.num_classes,
                    rgb_in_channels=3,
                    dsm_in_channels=3,
                    pretrained=False,
                ),
                (3, 3),
            )
        )
    if args.model in ("all", "convnextv2", "convnextv2_rgb"):
        specs.append(
            (
                "convnextv2_tiny_upernet_rgb",
                f"ConvNeXtV2-Tiny UPerNet-{args.decoder_hidden_size} (RGB)",
                lambda: ConvNeXtV2TinyUPerNet(
                    in_channels=3,
                    num_classes=args.num_classes,
                    pretrained=False,
                    decoder_hidden_size=args.decoder_hidden_size,
                    use_auxiliary_head=not args.no_aux_head,
                ),
                (3,),
            )
        )
    if args.model in ("all", "convnextv2", "convnextv2_early4ch"):
        specs.append(
            (
                "convnextv2_tiny_upernet_early4ch",
                f"ConvNeXtV2-Tiny UPerNet-{args.decoder_hidden_size} (4ch)",
                lambda: ConvNeXtV2TinyUPerNet(
                    in_channels=4,
                    num_classes=args.num_classes,
                    pretrained=False,
                    decoder_hidden_size=args.decoder_hidden_size,
                    use_auxiliary_head=not args.no_aux_head,
                ),
                (3, 1),
            )
        )

    print("=" * 98)
    print(f"ĐO ĐỘ PHỨC TẠP MÔ HÌNH PHÂN ĐOẠN ISPRS POTSDAM | Input: {h}x{w} | Device: {device_name}")
    print("Quy ước: GFLOPs (PyTorch FlopCounterMode, 1 MAC = 2 FLOPs) | GMACs = GFLOPs / 2 (chuẩn thop/fvcore)")
    print("=" * 98)

    results = {
        "input_resolution": [h, w],
        "num_classes": args.num_classes,
        "device": str(device),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "models": [],
    }

    for key, label, builder, input_channels in specs:
        model = builder()
        total_m, trainable_m = count_params_m(model)

        # Luôn đo FLOPs với batch_size = 1 trên CPU để số liệu chuẩn xác, độc lập phần cứng
        dummy_flops_inputs = tuple(torch.randn(1, c, h, w) for c in input_channels)
        if args.breakdown:
            print(f"\n--- Chi tiết FLOPs từng module: {label} ---")
        gflops, gmacs = measure_flops(model, dummy_flops_inputs, display_breakdown=args.breakdown)

        entry = {
            "key": key,
            "name": label,
            "num_input_branches": len(input_channels),
            "input_shapes_bs1": [[1, c, h, w] for c in input_channels],
            "total_params_m": round(total_m, 2),
            "trainable_params_m": round(trainable_m, 2),
            "gflops_bs1": round(gflops, 2),
            "gmacs_bs1": round(gmacs, 2),
        }

        if args.benchmark:
            model = model.to(device)
            bench_inputs = tuple(
                torch.randn(args.batch_size, c, h, w, device=device) for c in input_channels
            )
            entry["benchmark"] = benchmark_latency(
                model=model,
                inputs=bench_inputs,
                device=device,
                use_fp16=args.fp16,
                warmup=args.warmup,
                iters=args.iters,
            )

        results["models"].append(entry)

    # In bảng tổng hợp gọn đẹp
    print()
    if args.benchmark:
        print(
            f"{'Mô hình':<42} | {'Params(M)':>9} | {'GFLOPs':>8} | {'GMACs':>8} | "
            f"{'ms/ảnh':>8} | {'FPS':>7} | {'VRAM(MB)':>8}"
        )
        print("-" * 108)
        for m in results["models"]:
            b = m["benchmark"]
            print(
                f"{m['name']:<42} | {m['total_params_m']:>9.2f} | {m['gflops_bs1']:>8.2f} | "
                f"{m['gmacs_bs1']:>8.2f} | {b['latency_ms_per_image']:>8.2f} | "
                f"{b['throughput_fps']:>7.2f} | {b['peak_vram_allocated_mb']:>8.1f}"
            )
    else:
        print(f"{'Mô hình':<42} | {'Params (M)':>10} | {'GFLOPs (BS=1)':>13} | {'GMACs (BS=1)':>12}")
        print("-" * 86)
        for m in results["models"]:
            print(
                f"{m['name']:<42} | {m['total_params_m']:>10.2f} | "
                f"{m['gflops_bs1']:>13.2f} | {m['gmacs_bs1']:>12.2f}"
            )
    print("=" * 98)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[SAVED] Đã lưu kết quả đo độ phức tạp tại: {out_path}")


if __name__ == "__main__":
    main()
