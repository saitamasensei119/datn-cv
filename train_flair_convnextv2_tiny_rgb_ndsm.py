"""
Script huấn luyện, kiểm định và đánh giá tập Test Cross-Domain (1.231 mảnh: D012-2019 & D083-2020)
cho Nhánh Đa phương thức (RGB + nDSM) với kiến trúc ConvNeXt V2-Tiny + UPerNet Decoder (Early Fusion 4 kênh)
trên bộ dữ liệu FLAIR-HUB Subset (12 lớp chuẩn FLAIR IGN, 4.023 mảnh 512x512).

Tách biệt hoàn toàn với bộ Potsdam cũ (không chỉnh sửa bất kỳ file Potsdam nào):
- Tự động kiểm tra / tạo bộ đệm phẳng data/flair_hub_512/{train,val,test}/{images,masks,dsm,ndsm}
- Hỗ trợ cả GT nDSM (= max(DSM - DTM, 0.0)) lẫn Predicted nDSM từ DSM2DTM (--ndsm_dir)
- Đầu vào Early Fusion 4 kênh đồng bộ: [R, G, B] (ImageNet Z-Score) + [1 kênh nDSM vật lý H_lin (hoặc H_log)]
- Kiến trúc: FlairConvNeXtV2TinyUPerNet(in_channels=4, num_classes=12, FP32-Safe GRN, UPerNet hs=256 + Aux Head, height_init='mean')
- Cấu hình đồng bộ chuẩn 100 epochs cho GPU 16 GB (Seed = 42, BS = 8, Grad Accum = 2 -> Effective BS = 16)
- Optimizer: AdamW (weight_decay = 0.01), Backbone LR = 6e-5, Decoder LR = 6e-4, hỗ trợ --layer_decay (mặc định 1.0),
  Gradient Clipping max_grad_norm = 1.0, AMP GradScaler scale-guard cho scheduler.step()
- Scheduler: Linear Warmup (2 epochs) + Polynomial Decay (power = 1.0)
- Loss: L_main + 0.4 * L_aux với PresentClassCombinedCELossAndDiceLoss (0.5 CE(ignore=255) + 0.5 Present-Class Soft Dice)
- Tự động đối chiếu ΔIoU với ConvNeXtV2 RGB, ConvNeXtV2 RGB+DSM & SegFormer RGB+nDSM (nếu có),
  lưu checkpoints độc lập và xuất 24 ảnh 4 cột kèm bảng chú giải màu 12 lớp + Ignore ở đáy ảnh.
"""

import argparse
import gc
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, Optional

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from scripts.prepare_flair_hub_cache import (
    is_flair_cache_ready,
    prepare_flair_hub_cache,
    resolve_raw_flair_dir,
)
from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.dataset_flair_hub import build_flair_dataloaders
from src.dataset_rgb_ndsm import NDSM_LINEAR_SCALE_M, NDSM_MAX_HEIGHT_M
from src.metrics_flair_hub import (
    FLAIRSegmentationMetricsAccumulator,
    PresentClassCombinedCELossAndDiceLoss,
    flair_mask_id_to_rgb,
    save_flair_comparison_figure,
)
from src.model_flair_convnextv2 import FlairConvNeXtV2TinyUPerNet

_LOG1P_MAX_H = math.log1p(NDSM_MAX_HEIGHT_M)


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def denormalize_rgb(tensor_chw: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor_chw.detach().cpu() * std + mean
    return torch.clamp(img * 255.0, 0, 255).byte().permute(1, 2, 0).numpy()


def visualize_ndsm_channel(ndsm_tensor_chw: torch.Tensor, mode: str = "linear") -> np.ndarray:
    """Khôi phục chiều cao vật lý nDSM (mét, [0..35]m) từ tensor 1 kênh để hiển thị."""
    ch = ndsm_tensor_chw[0].detach().cpu().numpy()
    if mode == "log":
        height_meters = np.expm1(((ch + 1.0) * 0.5) * _LOG1P_MAX_H)
    else:
        height_meters = (ch + 1.0) * NDSM_LINEAR_SCALE_M
    return np.clip(height_meters, 0.0, NDSM_MAX_HEIGHT_M)


def _load_optional_metrics_json(candidates: list[Path]) -> Optional[dict]:
    for p in candidates:
        if p is not None and p.is_file():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return None


def save_training_curves(history: dict, out_path: Path, title_suffix: str):
    if plt is None or not history.get("train_loss"):
        return
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(14.4, 5.0))

    ax[0].plot(epochs, history["train_loss"], label="Train Loss (Main+Aux)", marker="o", markersize=3)
    ax[0].plot(epochs, history["val_loss"], label="Val Loss (Main)", marker="s", markersize=3)
    ax[0].set_title("Hàm mất mát (0.5 CE + 0.5 Present-Class Macro Soft Dice)")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(epochs, history["val_mIoU_12"], label="Val mIoU-12 FLAIR (%)", marker="o", markersize=3)
    ax[1].plot(epochs, history["val_mIoU_height"], label="Val mIoU Height-4cls (%)", marker="d", markersize=3)
    ax[1].plot(epochs, history["val_building_iou"], label="Val Building IoU (%)", marker="*", markersize=4)
    ax[1].plot(
        epochs,
        history["val_building_biou"],
        label="Val Building BIoU (%)",
        marker="P",
        markersize=3,
        linestyle="--",
    )
    ax[1].plot(epochs, history["val_mF1_12"], label="Val mF1-12 (%)", marker="s", markersize=3, alpha=0.8)
    ax[1].plot(epochs, history["val_OA"], label="Val OA (%)", marker="^", markersize=3, alpha=0.8)
    ax[1].set_title(f"Validation Metrics ({title_suffix})")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Score (%)")
    ax[1].legend(fontsize=8.0, loc="lower right")
    ax[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Huấn luyện & Đánh giá ConvNeXt V2-Tiny + UPerNet Early Fusion 4ch (RGB + nDSM) trên FLAIR-HUB (12 lớp)"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(project_root / "data" / "flair_hub_512"),
        help="Thư mục bộ đệm data/flair_hub_512 (tự tạo từ --raw_dir nếu chưa có)",
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Thư mục nguồn flair_hub_subset (mặc định tự tìm /home/work2/datct/datasets/flair_hub_subset)",
    )
    parser.add_argument(
        "--ndsm_dir",
        type=str,
        default=None,
        help="Thư mục thay thế chứa Predicted nDSM (.npy) từ DSM2DTM (mặc định dùng GT nDSM trong data_root)",
    )
    parser.add_argument(
        "--pretrained_model_name",
        type=str,
        default="facebook/convnextv2-tiny-1k-224",
        help="Tên mô hình Hugging Face hoặc đường dẫn cache cục bộ (mặc định: facebook/convnextv2-tiny-1k-224)",
    )
    parser.add_argument(
        "--height_init",
        type=str,
        default="mean",
        choices=["mean", "zero"],
        help="Cách khởi tạo trọng số kênh nDSM thứ 4 ở stem Conv2d 4x4 (mặc định: mean)",
    )
    parser.add_argument(
        "--ndsm_1ch_mode",
        type=str,
        default="linear",
        choices=["linear", "log"],
        help="Chế độ chuẩn hóa 1 kênh nDSM: 'linear' (mặc định, H_lin) hoặc 'log' (H_log)",
    )
    parser.add_argument("--decoder_hidden_size", type=int, default=256)
    parser.add_argument("--no_aux_head", action="store_true", help="Tắt nhánh Auxiliary FCN Head tại stage3")
    parser.add_argument("--aux_loss_weight", type=float, default=0.4)
    parser.add_argument("--drop_path_rate", type=float, default=0.2)
    parser.add_argument(
        "--layer_decay",
        type=float,
        default=1.0,
        help="Hệ số Layer-wise LR Decay (1.0=tắt đồng bộ Fixed-Recipe; 0.9=chuẩn ConvNeXtV2 FCMAE)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Thư mục xuất kết quả (mặc định: experiments/flair_convnextv2_tiny_rgb_ndsm_ep<epochs>)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Số epochs huấn luyện (chốt mặc định 100 epochs)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--backbone_lr", type=float, default=6e-5)
    parser.add_argument("--decoder_lr", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--jitter_strength", type=float, default=0.20, help="Biên độ Color Jitter RGB [1-j, 1+j]")
    parser.add_argument("--hue_jitter", type=float, default=0.03, help="Biên độ Hue Jitter RGB [-h, +h]")
    parser.add_argument(
        "--modality_dropout",
        type=float,
        default=0.0,
        help="Xác suất tắt kênh nDSM khi train theo paper FLAIR-HUB (mặc định 0.0 cho baseline)",
    )
    parser.add_argument(
        "--boundary_dilation",
        type=int,
        default=2,
        help="Độ dày dải biên BIoU theo pixel (mặc định 2 px = 40 cm ở GSD 20 cm/px)",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cache_threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_visuals", type=int, default=24, help="Tổng số ảnh đối chiếu 4 cột lưu trên tập Test")
    parser.add_argument("--eval_only", action="store_true", help="Chỉ chạy đánh giá Test từ best checkpoints")
    parser.add_argument(
        "--save_patch_masks",
        action="store_true",
        help="Lưu thêm toàn bộ 1.231 cặp ảnh mask dự đoán (mặc định tắt để gọn dung lượng)",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = str(project_root / "experiments" / f"flair_convnextv2_tiny_rgb_ndsm_ep{args.epochs}")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_aux = not args.no_aux_head

    ndsm_src_label = f"Override ({args.ndsm_dir})" if args.ndsm_dir else "GT nDSM = max(DSM - DTM, 0)"
    print("=" * 98)
    print(f"FLAIR-HUB (12 LỚP CHUẨN IGN) | CONVNEXT V2-TINY + UPERNET EARLY FUSION 4ch (RGB+nDSM) | {args.epochs} EP")
    print("=" * 98)
    print(f"- Thiết bị thực thi : {device}")
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"- Tên GPU           : {torch.cuda.get_device_name(0)} ({vram_gb:.2f} GB VRAM)")
    print(
        f"- Kiến trúc         : {args.pretrained_model_name} | height_init={args.height_init} | nDSM_1ch={args.ndsm_1ch_mode} | "
        f"UPerNet(hs={args.decoder_hidden_size}, aux={use_aux}, aux_w={args.aux_loss_weight}, drop_path={args.drop_path_rate})"
    )
    print(f"- Nguồn nDSM        : {ndsm_src_label}")
    print(
        f"- Siêu tham số      : BS={args.batch_size} x Accum={args.grad_accum_steps} "
        f"(Eff={args.batch_size * args.grad_accum_steps}) | Backbone LR={args.backbone_lr:.1e} | "
        f"Decoder LR={args.decoder_lr:.1e} | WD={args.weight_decay} | LLRD={args.layer_decay} | "
        f"ModDrop={args.modality_dropout} | GradClip={args.max_grad_norm} | BIoU d={args.boundary_dilation}px"
    )
    print("=" * 98)

    # 1. Tự động kiểm tra / tạo bộ đệm data/flair_hub_512/
    data_root = Path(args.data_root)
    if not is_flair_cache_ready(data_root):
        raw_dir = resolve_raw_flair_dir(project_root, args.raw_dir)
        prepare_flair_hub_cache(
            raw_dir=raw_dir,
            out_dir=data_root,
            num_threads=args.cache_threads,
            force=False,
        )

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 2. Khởi tạo DataLoaders Early Fusion 4 kênh: RGB (3ch) + nDSM (1ch linear/log)
    train_loader, val_loader, test_loader = build_flair_dataloaders(
        data_root=data_root,
        modality="rgb_ndsm",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        elev_channels=1,
        ndsm_1ch_mode=args.ndsm_1ch_mode,
        jitter_strength=args.jitter_strength,
        hue_jitter=args.hue_jitter,
        modality_dropout=args.modality_dropout,
        override_ndsm_dir=args.ndsm_dir,
    )
    print(
        f"[DATA] FLAIR-HUB (Early Fusion RGB + nDSM 1ch {args.ndsm_1ch_mode}) | Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | Test (Cross-Domain): {len(test_loader.dataset)}"
    )

    # 3. Khởi tạo mô hình FlairConvNeXtV2TinyUPerNet (in_ch=4, 12 lớp) & Loss Present-Class CE + Dice
    num_classes = 12
    model = FlairConvNeXtV2TinyUPerNet(
        in_channels=4,
        pretrained_model_name=args.pretrained_model_name,
        num_classes=num_classes,
        ignore_index=255,
        pretrained=not args.eval_only,
        height_init=args.height_init,
        decoder_hidden_size=args.decoder_hidden_size,
        use_auxiliary_head=use_aux,
        drop_path_rate=args.drop_path_rate,
    ).to(device)
    criterion = PresentClassCombinedCELossAndDiceLoss(
        num_classes=num_classes,
        ignore_index=255,
        ce_weight=0.5,
        dice_weight=0.5,
        smooth=1.0,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(
        f"[MODEL] FlairConvNeXtV2TinyUPerNet (in_ch={model.in_channels}, height_init={args.height_init}, "
        f"fp32_grn={model.num_patched_grn}, aux={use_aux}, 12 lớp) | "
        f"Tổng tham số: {total_params:.2f}M (Trainable: {trainable_params:.2f}M)"
    )

    best_miou12_ckpt_path = ckpt_dir / "best_miou12.pt"
    best_bld_ckpt_path = ckpt_dir / "best_building_iou.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    curves_path = out_dir / "training_curves_flair_convnextv2_tiny_rgb_ndsm.png"
    history_json_path = out_dir / "training_history.json"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    train_peak_vram_allocated_mb = 0.0
    train_peak_vram_reserved_mb = 0.0
    total_train_time_sec = 0.0
    epoch_times_sec: list[float] = []

    # 4. Huấn luyện (nếu không bật --eval_only)
    if not args.eval_only:
        param_groups = model.get_param_groups(
            backbone_lr=args.backbone_lr,
            decoder_lr=args.decoder_lr,
            weight_decay=args.weight_decay,
            layer_decay=args.layer_decay,
        )
        if args.layer_decay < 1.0:
            bb_lrs = sorted({g["lr"] for g in param_groups if g["group_name"].startswith("backbone_")})
            no_wd_cnt = sum(len(g["params"]) for g in param_groups if g["weight_decay"] == 0.0)
            print(
                f"[OPT] ConvNeXt V2 LLRD (decay={args.layer_decay}): {len(param_groups)} nhóm | "
                f"Backbone LR: {bb_lrs[0]:.2e} -> {bb_lrs[-1]:.2e} | Decoder LR: {args.decoder_lr:.2e} | "
                f"wd={args.weight_decay} ({no_wd_cnt} tensors bias/norm/GRN đặt wd=0.0)"
            )
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )

        steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
        total_steps = max(1, args.epochs * steps_per_epoch)
        warmup_steps = min(args.warmup_epochs * steps_per_epoch, max(1, total_steps // 4))

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step + 1) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, (1.0 - progress) ** 1.0)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        start_epoch = 1
        best_val_miou12 = 0.0
        best_val_bld_iou = 0.0
        best_val_bld_biou = 0.0
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mIoU_12": [],
            "val_mBIoU_12": [],
            "val_mIoU_height": [],
            "val_mIoU_ground": [],
            "val_building_iou": [],
            "val_building_biou": [],
            "val_mF1_12": [],
            "val_OA": [],
            "epoch_time_sec": [],
        }

        if last_ckpt_path.exists():
            print(f"[RESUME] Phát hiện checkpoint tại {last_ckpt_path}, đang nạp để huấn luyện tiếp...")
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_miou12 = float(ckpt.get("best_val_miou12", 0.0))
            best_val_bld_iou = float(ckpt.get("best_val_bld_iou", 0.0))
            best_val_bld_biou = float(ckpt.get("best_val_bld_biou", 0.0))
            train_peak_vram_allocated_mb = float(ckpt.get("train_peak_vram_allocated_mb", 0.0))
            train_peak_vram_reserved_mb = float(ckpt.get("train_peak_vram_reserved_mb", 0.0))
            total_train_time_sec = float(ckpt.get("total_train_time_sec", 0.0))
            loaded_hist = ckpt.get("history", {})
            for k in history:
                if k in loaded_hist:
                    history[k] = loaded_hist[k]
            if total_train_time_sec == 0.0 and history["epoch_time_sec"]:
                total_train_time_sec = float(sum(history["epoch_time_sec"]))
            print(
                f"=> Tiếp tục từ Epoch {start_epoch}/{args.epochs} "
                f"(Best mIoU-12: {best_val_miou12:.2f}% | Best Building IoU: {best_val_bld_iou:.2f}% | "
                f"Đã train: {total_train_time_sec / 60.0:.2f} phút)"
            )
            del ckpt

        val_tracker = FLAIRSegmentationMetricsAccumulator(
            num_classes=num_classes,
            ignore_index=255,
            boundary_dilation=args.boundary_dilation,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(start_epoch, args.epochs + 1):
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            t_ep = time.perf_counter()
            model.train()
            running_train_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(
                enumerate(train_loader, 1),
                total=len(train_loader),
                desc=f"Epoch {epoch:03d}/{args.epochs:03d} [TRAIN FLAIR ConvNeXtV2 RGB+nDSM]",
                leave=False,
            )
            for step_idx, batch in pbar:
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs, ndsms)
                    raw_loss = criterion(out["logits"], lbls)
                    if "aux_logits" in out and args.aux_loss_weight > 0:
                        raw_loss = raw_loss + args.aux_loss_weight * criterion(out["aux_logits"], lbls)
                    loss = raw_loss / args.grad_accum_steps

                scaler.scale(loss).backward()

                if step_idx % args.grad_accum_steps == 0 or step_idx == len(train_loader):
                    if args.max_grad_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()

                running_train_loss += raw_loss.item()
                pbar.set_postfix(
                    {"loss": f"{raw_loss.item():.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"}
                )

            avg_train_loss = running_train_loss / max(1, len(train_loader))

            # Validation
            model.eval()
            running_val_loss = 0.0
            val_tracker.reset()

            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch["pixel_values"].to(device, non_blocking=True)
                    ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                    lbls = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                        out = model(imgs, ndsms)
                        v_loss = criterion(out["logits"], lbls)
                    running_val_loss += v_loss.item()
                    val_tracker.update(out["mask_rgb_dsm"], lbls)

            avg_val_loss = running_val_loss / max(1, len(val_loader))
            val_metrics = val_tracker.compute()

            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t_ep
            total_train_time_sec += dt

            miou_12 = val_metrics["mIoU_12_classes"]
            mbiou_12 = val_metrics["mBIoU_12_classes"]
            miou_h = val_metrics["mIoU_height_classes"]
            miou_g = val_metrics["mIoU_ground_classes"]
            bld_iou = val_metrics["building_iou"]
            bld_biou = val_metrics["building_biou"]
            mf1_12 = val_metrics["mF1_12_classes"]
            oa = val_metrics["overall_accuracy"]

            history["train_loss"].append(round(avg_train_loss, 5))
            history["val_loss"].append(round(avg_val_loss, 5))
            history["val_mIoU_12"].append(miou_12)
            history["val_mBIoU_12"].append(mbiou_12)
            history["val_mIoU_height"].append(miou_h)
            history["val_mIoU_ground"].append(miou_g)
            history["val_building_iou"].append(bld_iou)
            history["val_building_biou"].append(bld_biou)
            history["val_mF1_12"].append(mf1_12)
            history["val_OA"].append(oa)
            history["epoch_time_sec"].append(round(dt, 2))

            if bld_biou > best_val_bld_biou:
                best_val_bld_biou = bld_biou

            is_best_miou12 = miou_12 > best_val_miou12
            if is_best_miou12:
                best_val_miou12 = miou_12
                torch.save(
                    {
                        "epoch": epoch,
                        "selection_metric": "mIoU_12_classes",
                        "best_score": best_val_miou12,
                        "best_val_miou12": best_val_miou12,
                        "best_val_bld_iou": bld_iou,
                        "best_val_bld_biou": bld_biou,
                        "model_state_dict": model.state_dict(),
                        "metrics": val_metrics,
                    },
                    best_miou12_ckpt_path,
                )

            is_best_bld = bld_iou > best_val_bld_iou
            if is_best_bld:
                best_val_bld_iou = bld_iou
                torch.save(
                    {
                        "epoch": epoch,
                        "selection_metric": "Building_IoU",
                        "best_score": best_val_bld_iou,
                        "best_val_miou12": miou_12,
                        "best_val_bld_iou": best_val_bld_iou,
                        "best_val_bld_biou": bld_biou,
                        "model_state_dict": model.state_dict(),
                        "metrics": val_metrics,
                    },
                    best_bld_ckpt_path,
                )

            if torch.cuda.is_available():
                cur_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                cur_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                train_peak_vram_allocated_mb = max(train_peak_vram_allocated_mb, cur_alloc_mb)
                train_peak_vram_reserved_mb = max(train_peak_vram_reserved_mb, cur_res_mb)

            avg_ep_sec_now = total_train_time_sec / max(1, len(history["epoch_time_sec"]))
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_miou12": best_val_miou12,
                    "best_val_bld_iou": best_val_bld_iou,
                    "best_val_bld_biou": best_val_bld_biou,
                    "train_peak_vram_allocated_mb": round(train_peak_vram_allocated_mb, 2),
                    "train_peak_vram_reserved_mb": round(train_peak_vram_reserved_mb, 2),
                    "total_train_time_sec": round(total_train_time_sec, 2),
                    "history": history,
                },
                last_ckpt_path,
            )

            with open(history_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "dataset": "FLAIR-HUB_Subset_12cls",
                        "model": "FlairConvNeXtV2TinyUPerNet",
                        "pretrained_model_name": args.pretrained_model_name,
                        "height_init": args.height_init,
                        "ndsm_1ch_mode": args.ndsm_1ch_mode,
                        "ndsm_source": ndsm_src_label,
                        "decoder_hidden_size": args.decoder_hidden_size,
                        "use_auxiliary_head": use_aux,
                        "aux_loss_weight": args.aux_loss_weight,
                        "drop_path_rate": args.drop_path_rate,
                        "layer_decay": args.layer_decay,
                        "modality": "rgb_ndsm_early_4ch",
                        "target_epochs": args.epochs,
                        "last_epoch": epoch,
                        "gpu_name": gpu_name,
                        "total_params_m": round(total_params, 2),
                        "trainable_params_m": round(trainable_params, 2),
                        "hyperparameters": {
                            "batch_size": args.batch_size,
                            "grad_accum_steps": args.grad_accum_steps,
                            "backbone_lr": args.backbone_lr,
                            "decoder_lr": args.decoder_lr,
                            "weight_decay": args.weight_decay,
                            "max_grad_norm": args.max_grad_norm,
                            "jitter_strength": args.jitter_strength,
                            "hue_jitter": args.hue_jitter,
                            "modality_dropout": args.modality_dropout,
                            "boundary_dilation": args.boundary_dilation,
                            "seed": args.seed,
                        },
                        "best_val_miou12": best_val_miou12,
                        "best_val_bld_iou": best_val_bld_iou,
                        "best_val_bld_biou": best_val_bld_biou,
                        "train_peak_vram_allocated_mb": round(train_peak_vram_allocated_mb, 2),
                        "train_peak_vram_reserved_mb": round(train_peak_vram_reserved_mb, 2),
                        "total_train_time_sec": round(total_train_time_sec, 2),
                        "total_train_time_min": round(total_train_time_sec / 60.0, 2),
                        "total_train_time_hours": round(total_train_time_sec / 3600.0, 4),
                        "avg_epoch_time_sec": round(avg_ep_sec_now, 2),
                        "history": history,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            tags = []
            if is_best_miou12:
                tags.append("★BEST-mIoU12")
            if is_best_bld:
                tags.append("★BEST-Building")
            star = f" [{' | '.join(tags)}]" if tags else ""
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s | Σ={total_train_time_sec / 60.0:.1f}m) | "
                f"Loss: {avg_train_loss:.4f}/{avg_val_loss:.4f} | "
                f"Val mIoU(12): {miou_12:.2f}% | Height(4): {miou_h:.2f}% | "
                f"Bld IoU: {bld_iou:.2f}% (BIoU: {bld_biou:.2f}%) | "
                f"OA: {oa:.2f}% | VRAM: {train_peak_vram_allocated_mb:.0f}MB{star}"
            )

        epoch_times_sec = list(history["epoch_time_sec"])
        avg_ep_final = total_train_time_sec / max(1, len(epoch_times_sec))
        print(
            f"[TRAIN DONE] Tổng thời gian ({len(epoch_times_sec)} epochs): "
            f"{total_train_time_sec:.1f}s ({total_train_time_sec / 60.0:.2f} phút = "
            f"{total_train_time_sec / 3600.0:.4f} giờ GPU) | TB: {avg_ep_final:.1f}s/ep | "
            f"Peak VRAM Train: {train_peak_vram_allocated_mb:.2f} MB"
        )

        save_training_curves(
            history=history,
            out_path=curves_path,
            title_suffix=f"FLAIR-HUB ConvNeXtV2-Tiny UPerNet RGB+nDSM 4ch | {args.epochs} ep",
        )

        model.zero_grad(set_to_none=True)
        del optimizer, scheduler, scaler
        imgs = ndsms = lbls = out = raw_loss = loss = v_loss = batch = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Khôi phục thông số Efficiency nếu chạy --eval_only
    if train_peak_vram_allocated_mb == 0.0 or total_train_time_sec == 0.0 or not epoch_times_sec:
        if history_json_path.exists():
            try:
                with open(history_json_path, "r", encoding="utf-8") as f:
                    h_saved = json.load(f)
                if train_peak_vram_allocated_mb == 0.0:
                    train_peak_vram_allocated_mb = float(h_saved.get("train_peak_vram_allocated_mb", 0.0))
                    train_peak_vram_reserved_mb = float(h_saved.get("train_peak_vram_reserved_mb", 0.0))
                if not epoch_times_sec:
                    epoch_times_sec = list((h_saved.get("history") or {}).get("epoch_time_sec") or [])
                if total_train_time_sec == 0.0:
                    total_train_time_sec = float(h_saved.get("total_train_time_sec", 0.0))
            except Exception:
                pass
        if (
            train_peak_vram_allocated_mb == 0.0 or total_train_time_sec == 0.0 or not epoch_times_sec
        ) and last_ckpt_path.exists():
            try:
                lc = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
                if train_peak_vram_allocated_mb == 0.0:
                    train_peak_vram_allocated_mb = float(lc.get("train_peak_vram_allocated_mb", 0.0))
                    train_peak_vram_reserved_mb = float(lc.get("train_peak_vram_reserved_mb", 0.0))
                if not epoch_times_sec:
                    epoch_times_sec = list((lc.get("history") or {}).get("epoch_time_sec") or [])
                if total_train_time_sec == 0.0:
                    total_train_time_sec = float(lc.get("total_train_time_sec", 0.0))
                del lc
            except Exception:
                pass
        if total_train_time_sec == 0.0 and epoch_times_sec:
            total_train_time_sec = float(sum(epoch_times_sec))

    ref_cnxt_rgb = _load_optional_metrics_json(
        [
            project_root / "experiments" / f"flair_convnextv2_tiny_rgb_llrd_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb.json",
            project_root / "experiments" / "flair_convnextv2_tiny_rgb_llrd_ep100" / "test_metrics_flair_convnextv2_tiny_rgb.json",
            out_dir.parent / f"flair_convnextv2_tiny_rgb_llrd_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb.json",
            project_root / "experiments" / f"flair_convnextv2_tiny_rgb_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb.json",
            project_root / "experiments" / "flair_convnextv2_tiny_rgb_ep100" / "test_metrics_flair_convnextv2_tiny_rgb.json",
            out_dir.parent / f"flair_convnextv2_tiny_rgb_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb.json",
        ]
    )
    ref_cnxt_dsm = _load_optional_metrics_json(
        [
            project_root / "experiments" / f"flair_convnextv2_tiny_rgb_dsm_llrd_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb_dsm.json",
            project_root / "experiments" / "flair_convnextv2_tiny_rgb_dsm_llrd_ep100" / "test_metrics_flair_convnextv2_tiny_rgb_dsm.json",
            out_dir.parent / f"flair_convnextv2_tiny_rgb_dsm_llrd_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb_dsm.json",
            project_root / "experiments" / f"flair_convnextv2_tiny_rgb_dsm_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb_dsm.json",
            project_root / "experiments" / "flair_convnextv2_tiny_rgb_dsm_ep100" / "test_metrics_flair_convnextv2_tiny_rgb_dsm.json",
            out_dir.parent / f"flair_convnextv2_tiny_rgb_dsm_ep{args.epochs}" / "test_metrics_flair_convnextv2_tiny_rgb_dsm.json",
        ]
    )
    ref_segf_ndsm = _load_optional_metrics_json(
        [
            project_root / "experiments" / f"flair_segformer_mit_b2_rgb_ndsm_ep{args.epochs}" / "test_metrics_flair_segformer_mit_b2_rgb_ndsm.json",
            project_root / "experiments" / "flair_segformer_mit_b2_rgb_ndsm_ep100" / "test_metrics_flair_segformer_mit_b2_rgb_ndsm.json",
            out_dir.parent / f"flair_segformer_mit_b2_rgb_ndsm_ep{args.epochs}" / "test_metrics_flair_segformer_mit_b2_rgb_ndsm.json",
        ]
    )

    # 6. Đánh giá định lượng trên tập Test Cross-Domain (1.231 mảnh: D012-2019 & D083-2020)
    def evaluate_single_checkpoint(
        ckpt_path: Path,
        eval_tag: str,
        eval_title: str,
        target_out_dir: Path,
        metrics_filename: str,
    ) -> dict:
        ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ep_num = int(ckpt_data.get("epoch", -1))
        val_m12 = float(
            ckpt_data.get("best_val_miou12", ckpt_data.get("metrics", {}).get("mIoU_12_classes", 0.0))
        )
        val_bld = float(
            ckpt_data.get("best_val_bld_iou", ckpt_data.get("metrics", {}).get("building_iou", 0.0))
        )
        model.load_state_dict(ckpt_data["model_state_dict"])
        del ckpt_data
        model.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        print(
            f"\n[EVAL - {eval_title}] Đã nạp {ckpt_path.name} từ Epoch {ep_num} "
            f"(Val mIoU-12: {val_m12:.2f}% | Val Building IoU: {val_bld:.2f}%)"
        )

        target_out_dir.mkdir(parents=True, exist_ok=True)
        sub_mask_out_dir = target_out_dir / "Mask_FLAIR_ConvNeXtV2_RGB_nDSM_Outputs"
        comp_dir = sub_mask_out_dir / "visual_comparisons"
        comp_dir.mkdir(parents=True, exist_ok=True)

        if args.save_patch_masks:
            id_mask_dir = sub_mask_out_dir / "class_id_masks"
            color_mask_dir = sub_mask_out_dir / "color_rgb_masks"
            id_mask_dir.mkdir(parents=True, exist_ok=True)
            color_mask_dir.mkdir(parents=True, exist_ok=True)

        test_tracker = FLAIRSegmentationMetricsAccumulator(
            num_classes=num_classes,
            ignore_index=255,
            boundary_dilation=args.boundary_dilation,
        )
        domain_trackers: Dict[str, FLAIRSegmentationMetricsAccumulator] = {}

        max_vis_per_domain = max(1, args.num_visuals // 2)
        vis_saved_per_domain: Dict[str, int] = {}
        seen_per_domain: Dict[str, int] = {}

        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Test FLAIR Cross-Domain [{eval_tag}]"):
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                lbls = batch["labels"]
                names = batch["name"]
                domains = batch["domain"]

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs, ndsms)
                    preds_tensor = out["mask_rgb_dsm"]

                test_tracker.update(preds_tensor, lbls)
                preds_np = preds_tensor.cpu().numpy().astype(np.uint8)
                lbls_np = lbls.numpy()

                for i in range(len(names)):
                    stem = names[i]
                    dom = domains[i]
                    pred_id = preds_np[i]
                    gt_id = lbls_np[i]

                    if dom not in domain_trackers:
                        domain_trackers[dom] = FLAIRSegmentationMetricsAccumulator(
                            num_classes=num_classes,
                            ignore_index=255,
                            boundary_dilation=args.boundary_dilation,
                        )
                    domain_trackers[dom].update(pred_id, gt_id)

                    if args.save_patch_masks:
                        pred_color = flair_mask_id_to_rgb(pred_id)
                        Image.fromarray(pred_id, mode="L").save(
                            id_mask_dir / f"{stem}_mask_id.png", format="PNG", compress_level=6
                        )
                        Image.fromarray(pred_color, mode="RGB").save(
                            color_mask_dir / f"{stem}_mask_rgb_ndsm.png", format="PNG", compress_level=6
                        )

                    seen_per_domain[dom] = seen_per_domain.get(dom, 0) + 1
                    vis_cnt = vis_saved_per_domain.get(dom, 0)
                    bld_ratio = float(np.mean(gt_id == 0))
                    if (
                        plt is not None
                        and vis_cnt < max_vis_per_domain
                        and bld_ratio >= 0.05
                        and (seen_per_domain[dom] % 25 == 1)
                    ):
                        rgb_orig = denormalize_rgb(batch["pixel_values"][i])
                        ndsm_vis = visualize_ndsm_channel(batch["ndsm_values"][i], mode=args.ndsm_1ch_mode)
                        save_flair_comparison_figure(
                            out_path=comp_dir / f"compare_{stem}.png",
                            rgb_img=rgb_orig,
                            gt_mask_id=gt_id,
                            pred_mask_id=pred_id,
                            stem=stem,
                            pred_title=f"Dự đoán ConvNeXtV2 RGB+nDSM\n({eval_tag} - Ep {ep_num})",
                            elev_img=ndsm_vis,
                            elev_title="Chiều cao vật thể nDSM = DSM - DTM\n(Đơn vị: mét)",
                            elev_cmap="viridis",
                            elev_vmin=0.0,
                            elev_vmax=25.0,
                        )
                        vis_saved_per_domain[dom] = vis_cnt + 1

        eval_peak_vram_allocated_mb = 0.0
        eval_peak_vram_reserved_mb = 0.0
        if torch.cuda.is_available():
            eval_peak_vram_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            eval_peak_vram_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        gc.collect()

        test_res = test_tracker.compute()
        test_res["dataset"] = "FLAIR-HUB_Subset_12cls"
        test_res["model"] = "FlairConvNeXtV2TinyUPerNet"
        test_res["pretrained_model_name"] = args.pretrained_model_name
        test_res["height_init"] = args.height_init
        test_res["ndsm_1ch_mode"] = args.ndsm_1ch_mode
        test_res["ndsm_source"] = ndsm_src_label
        test_res["decoder_hidden_size"] = args.decoder_hidden_size
        test_res["use_auxiliary_head"] = use_aux
        test_res["aux_loss_weight"] = args.aux_loss_weight
        test_res["layer_decay"] = args.layer_decay
        test_res["modality"] = "rgb_ndsm_early_4ch"
        test_res["target_epochs"] = args.epochs
        test_res["selected_by"] = eval_tag
        test_res["best_epoch"] = ep_num
        test_res["evaluated_checkpoint"] = ckpt_path.name
        test_res["val_reference"] = {
            "val_mIoU_12_classes": round(val_m12, 2),
            "val_building_iou": round(val_bld, 2),
            "val_test_miou12_gap": round(val_m12 - test_res["mIoU_12_classes"], 2),
        }

        per_domain_summary = {}
        for dom in sorted(domain_trackers.keys()):
            d_res = domain_trackers[dom].compute()
            per_domain_summary[dom] = {
                "mIoU_12_classes": d_res["mIoU_12_classes"],
                "mBIoU_12_classes": d_res["mBIoU_12_classes"],
                "mIoU_height_classes": d_res["mIoU_height_classes"],
                "mIoU_ground_classes": d_res["mIoU_ground_classes"],
                "building_iou": d_res["building_iou"],
                "building_biou": d_res["building_biou"],
                "mF1_12_classes": d_res["mF1_12_classes"],
                "overall_accuracy": d_res["overall_accuracy"],
                "num_active_classes": d_res["num_active_classes"],
            }
        test_res["per_domain_test"] = per_domain_summary

        avg_ep_sec = total_train_time_sec / len(epoch_times_sec) if epoch_times_sec else 0.0
        time_to_best_sec = (
            float(sum(epoch_times_sec[:ep_num]))
            if (ep_num > 0 and len(epoch_times_sec) >= ep_num)
            else total_train_time_sec
        )
        test_res["efficiency"] = {
            "gpu_name": gpu_name,
            "total_params_m": round(total_params, 2),
            "trainable_params_m": round(trainable_params, 2),
            "train_peak_vram_allocated_mb": round(train_peak_vram_allocated_mb, 2),
            "train_peak_vram_reserved_mb": round(train_peak_vram_reserved_mb, 2),
            "eval_peak_vram_allocated_mb": round(eval_peak_vram_allocated_mb, 2),
            "eval_peak_vram_reserved_mb": round(eval_peak_vram_reserved_mb, 2),
            "total_train_time_sec": round(total_train_time_sec, 2),
            "total_train_time_min": round(total_train_time_sec / 60.0, 2),
            "total_train_time_hours": round(total_train_time_sec / 3600.0, 4),
            "avg_epoch_time_sec": round(avg_ep_sec, 2),
            "time_to_best_epoch_sec": round(time_to_best_sec, 2),
            "time_to_best_epoch_hours": round(time_to_best_sec / 3600.0, 4),
        }

        metrics_json_path = target_out_dir / metrics_filename
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(test_res, f, indent=2, ensure_ascii=False)

        total_gt_px = sum(item["gt_pixels"] for item in test_res["per_class"])

        print("\n" + "=" * 130)
        print(f"KẾT QUẢ TEST CROSS-DOMAIN FLAIR-HUB (1.231 MẢNH: D012 & D083) [{eval_title} | Ep {ep_num}]")
        print("=" * 130)
        print(
            f"{'ID':<3} | {'Tên lớp (FLAIR-12)':<20} | {'GT%':>6} | {'IoU (%)':>8} | "
            f"{'BIoU (%)':>9} | {'F1 (%)':>8} | {'Δ CnXt-RGB':>11} | {'Δ CnXt-DSM':>11} | {'Δ SegF-nDSM':>12}"
        )
        print("-" * 130)
        for idx, cls_item in enumerate(test_res["per_class"]):
            gt_pct = 100.0 * cls_item["gt_pixels"] / max(total_gt_px, 1)
            d_crgb = (
                f"{cls_item['iou'] - ref_cnxt_rgb['per_class'][idx]['iou']:+9.2f}%"
                if ref_cnxt_rgb is not None and len(ref_cnxt_rgb.get("per_class", [])) > idx
                else "        N/A"
            )
            d_cdsm = (
                f"{cls_item['iou'] - ref_cnxt_dsm['per_class'][idx]['iou']:+9.2f}%"
                if ref_cnxt_dsm is not None and len(ref_cnxt_dsm.get("per_class", [])) > idx
                else "        N/A"
            )
            d_sndsm = (
                f"{cls_item['iou'] - ref_segf_ndsm['per_class'][idx]['iou']:+10.2f}%"
                if ref_segf_ndsm is not None and len(ref_segf_ndsm.get("per_class", [])) > idx
                else "         N/A"
            )
            print(
                f"{cls_item['class_id']:<3} | {cls_item['name']:<20} | {gt_pct:>5.2f}% | "
                f"{cls_item['iou']:>7.2f}% | {cls_item['biou']:>8.2f}% | "
                f"{cls_item['f1']:>7.2f}% | {d_crgb:>11} | {d_cdsm:>11} | {d_sndsm:>12}"
            )
        print("-" * 130)
        bld = test_res["per_class"][0]
        print(
            f"★ Trọng tâm Building (ID 0)        : IoU = {bld['iou']:.2f}% | BIoU ({args.boundary_dilation}px) = {bld['biou']:.2f}% | "
            f"F1 = {bld['f1']:.2f}% | P = {bld['precision']:.2f}% | R = {bld['recall']:.2f}%"
        )
        deltas = []
        if ref_cnxt_rgb is not None:
            deltas.append(f"Δ CnXt-RGB: {test_res['mIoU_12_classes'] - ref_cnxt_rgb['mIoU_12_classes']:+.2f}%")
        if ref_cnxt_dsm is not None:
            deltas.append(f"Δ CnXt-DSM: {test_res['mIoU_12_classes'] - ref_cnxt_dsm['mIoU_12_classes']:+.2f}%")
        if ref_segf_ndsm is not None:
            deltas.append(f"Δ SegF-nDSM: {test_res['mIoU_12_classes'] - ref_segf_ndsm['mIoU_12_classes']:+.2f}%")
        delta_line = f" | {' | '.join(deltas)}" if deltas else ""
        print(
            f"Mean IoU (12 lớp chuẩn FLAIR)      : {test_res['mIoU_12_classes']:.2f}% "
            f"(Val: {val_m12:.2f}% | Gap: {val_m12 - test_res['mIoU_12_classes']:+.2f}%){delta_line}"
        )
        print(
            f"Nhóm nhạy độ cao (Bld/Dec/Con/Bru) : mIoU = {test_res['mIoU_height_classes']:.2f}% | "
            f"Nhóm bề mặt nền (Imp/Per/Bare/Wat/Herb): mIoU = {test_res['mIoU_ground_classes']:.2f}%"
        )
        print(
            f"Mean F1-Score (12 lớp)             : {test_res['mF1_12_classes']:.2f}% | "
            f"mBIoU-12: {test_res['mBIoU_12_classes']:.2f}% | OA: {test_res['overall_accuracy']:.2f}%"
        )
        print("-" * 130)
        for dom, d_m in per_domain_summary.items():
            print(
                f"  [Domain {dom}] mIoU-12: {d_m['mIoU_12_classes']:5.2f}% | "
                f"Height-4: {d_m['mIoU_height_classes']:5.2f}% | "
                f"Building IoU: {d_m['building_iou']:5.2f}% (BIoU: {d_m['building_biou']:5.2f}%) | "
                f"OA: {d_m['overall_accuracy']:5.2f}%"
            )
        eff = test_res["efficiency"]
        print("-" * 130)
        print(
            f"Peak VRAM Train / Infer (alloc)    : {eff['train_peak_vram_allocated_mb']:.1f} MB / "
            f"{eff['eval_peak_vram_allocated_mb']:.1f} MB  [GPU: {eff['gpu_name']}]"
        )
        print(
            f"Tổng thời gian Train               : {eff['total_train_time_min']:.2f} phút "
            f"({eff['total_train_time_hours']:.4f}h) | TB: {eff['avg_epoch_time_sec']:.1f}s/ep | "
            f"Tới Best Ep {ep_num}: {eff['time_to_best_epoch_hours']:.4f}h"
        )
        print(f"Ảnh so sánh trực quan đã lưu       : {sum(vis_saved_per_domain.values())} ảnh tại {comp_dir}")
        print(f"File JSON kết quả                  : {metrics_json_path}")
        print("=" * 130)
        return test_res

    if best_miou12_ckpt_path.exists():
        evaluate_single_checkpoint(
            ckpt_path=best_miou12_ckpt_path,
            eval_tag="Best_mIoU12_FLAIR",
            eval_title="CHECKPOINT ĐỈNH mIoU 12 LỚP CHUẨN FLAIR",
            target_out_dir=out_dir,
            metrics_filename="test_metrics_flair_convnextv2_tiny_rgb_ndsm.json",
        )
        shutil.copy2(
            out_dir / "test_metrics_flair_convnextv2_tiny_rgb_ndsm.json",
            out_dir / "test_metrics_best_miou12.json",
        )

        if best_bld_ckpt_path.exists():
            bld_eval_dir = out_dir / "eval_best_building_iou"
            evaluate_single_checkpoint(
                ckpt_path=best_bld_ckpt_path,
                eval_tag="Best_Building_IoU",
                eval_title="CHECKPOINT ĐỈNH LỚP TÒA NHÀ (BUILDING IoU)",
                target_out_dir=bld_eval_dir,
                metrics_filename="test_metrics_flair_convnextv2_tiny_rgb_ndsm.json",
            )
            shutil.copy2(
                bld_eval_dir / "test_metrics_flair_convnextv2_tiny_rgb_ndsm.json",
                out_dir / "test_metrics_best_building_iou.json",
            )
    else:
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất tại: {best_miou12_ckpt_path}")


if __name__ == "__main__":
    main()
