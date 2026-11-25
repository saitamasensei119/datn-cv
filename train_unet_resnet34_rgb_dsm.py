"""
Script huấn luyện, kiểm định, đánh giá tập Test (14 bình đồ) và ghép bình đồ 6000x6000
cho Nhánh Đa phương thức (RGB + DSM) với kiến trúc Dual-Encoder U-Net (Backbone ResNet-34).

Tuân thủ 100% quy chuẩn thực nghiệm Full Benchmark 38 bình đồ (18 Train / 6 Val / 14 Test):
- Tự động kiểm tra / cắt sẵn bộ đệm 5.472 mảnh RGB + Mask + DSM 512x512 (2.592 Train / 864 Val / 2.016 Test)
- Seed = 42, Epochs = 30, Batch Size = 8, Grad Accum = 2 (Effective BS = 16)
- Optimizer: AdamW (weight_decay = 0.01), Backbone LR = 6e-5 (2 nhánh ResNet-34), Decoder/Fusion LR = 6e-4
- Scheduler: Linear Warmup (2 epochs = 324 bước optimizer) + Polynomial Decay (power = 1.0)
- Loss: 0.5 * CrossEntropy + 0.5 * Macro Soft Dice (dims=(0,2,3), eps=1.0, ignore_index=255)
- Hậu xử lý & Nén khi Infer:
    + On-Demand Streaming 3D Probability Volume Stitching (6 x 6000 x 6000) cho cả 14 bình đồ Test
      (ghép cuốn chiếu & giải phóng RAM ngay khi đủ 144 mảnh/bình đồ, chỉ tốn tối đa ~864 MB RAM).
    + Nén thể tích xác suất bằng np.savez_compressed (.npz) giảm ~10x dung lượng.
    + Tự động đóng gói nén toàn bộ kết quả đánh giá thành 1 file unet_r34_rgb_dsm_eval_results.zip.
"""

import argparse
import gc
import json
import os
import random
import shutil
import time
from pathlib import Path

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

from scripts.prepare_potsdam_cache_server import prepare_cache, resolve_raw_potsdam_dir
from scripts.prepare_potsdam_dsm_cache import prepare_dsm_cache
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, POTSDAM_CLASSES, mask_id_to_rgb
from src.dataset_rgb_dsm import build_rgb_dsm_dataloaders
from src.inference_mask_rgb import SegmentationMetricsAccumulator
from src.model_unet_resnet34_rgb_dsm import (
    CombinedCELossAndDiceLoss,
    DualUNetResNet34RGBDSM,
)
from train_unet_resnet34_rgb import (
    denormalize_rgb,
    flush_single_tile_stitch_buffer,
    pack_evaluation_results_zip,
    seed_everything,
)

# Điểm chuẩn tham chiếu từ Mục 6 của MOC_THUC_NGHIEM_BASELINE_RGB.md (SegFormer MiT-B2 RGB)
SEGFORMER_RGB_MILESTONE = {
    "per_class_iou": [79.06, 90.69, 73.24, 75.53, 80.92, 35.63],
    "per_class_f1": [88.31, 95.12, 84.55, 86.06, 89.45, 52.54],
    "mIoU_5_foreground_classes": 79.89,
    "mIoU_all_6_classes": 72.51,
    "mF1_5_foreground_classes": 88.70,
    "mF1_all_6_classes": 82.67,
    "overall_accuracy": 87.11,
}


def visualize_dsm_rel_channel(dsm_tensor_chw: torch.Tensor) -> np.ndarray:
    """Trích xuất kênh 0 (Độ cao tương đối cục bộ) từ tensor DSM (3, H, W) để hiển thị trực quan."""
    rel_ch = dsm_tensor_chw[0].detach().cpu().numpy()
    rel_meters = np.clip((rel_ch + 1.0) * 10.0, 0.0, 30.0)
    return rel_meters


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện & Đánh giá Dual-Encoder U-Net (ResNet-34) Đa phương thức RGB + DSM trên 38 bình đồ (18/6/14)"
    )
    project_root = Path(__file__).resolve().parent
    parser.add_argument(
        "--config",
        type=str,
        default=str(project_root / "configs" / "potsdam_38tiles_split.json"),
        help="File cấu hình chia tập (mặc định: configs/potsdam_38tiles_split.json - 18 Train / 6 Val / 14 Test)",
    )
    parser.add_argument("--data_root", type=str, default=str(project_root / "data" / "potsdam_512"))
    parser.add_argument("--raw_dir", type=str, default=None, help="Thư mục chứa Images/ và Labels/ gốc")
    parser.add_argument(
        "--dsm_dir",
        type=str,
        default=None,
        help="Thư mục chứa dsm_potsdam_<RR>_<CC>.tif (mặc định tự tìm trong datasets/potsdam_dataset)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(project_root / "experiments" / "unet_r34_rgb_dsm"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--backbone_lr", type=float, default=6e-5)
    parser.add_argument("--decoder_lr", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_only", action="store_true", help="Chỉ chạy đánh giá trên tập Test từ best checkpoint")
    parser.add_argument(
        "--save_patch_masks",
        action="store_true",
        help="Lưu thêm toàn bộ 2.016 cặp ảnh mảnh lẻ 512x512 (mặc định tắt để tránh tạo 4.032 file nhỏ)",
    )
    parser.add_argument(
        "--save_prob_volume",
        action="store_true",
        help="Lưu thêm file nén .npz thể tích xác suất 6x6000x6000 (float16 compressed)",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 86)
    print("NHÁNH ĐA PHƯƠNG THỨC (RGB + DSM) VỚI DUAL-ENCODER U-NET (RESNET-34) | 38 BÌNH ĐỒ (18/6/14)")
    print("=" * 86)
    print(f"- Thiết bị thực thi : {device}")
    if torch.cuda.is_available():
        print(f"- Tên GPU           : {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"- Dung lượng VRAM   : {vram_gb:.2f} GB")
    print("=" * 86)

    # 1. Tự động kiểm tra bộ đệm RGB+Mask và bộ đệm DSM (5.472 mảnh 512x512: 2.592 Train / 864 Val / 2.016 Test)
    data_root = Path(args.data_root)
    config_path = Path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    patches_per_tile = len(cfg["grid_offsets"]) ** 2
    exp_train = len(cfg["splits"]["train"]) * patches_per_tile
    exp_val = len(cfg["splits"]["val"]) * patches_per_tile
    exp_test = len(cfg["splits"]["test"]) * patches_per_tile

    n_train_now = len(list((data_root / "train" / "images").glob("*.jpg"))) if (data_root / "train" / "images").exists() else 0
    n_val_now = len(list((data_root / "val" / "images").glob("*.jpg"))) if (data_root / "val" / "images").exists() else 0
    n_test_now = len(list((data_root / "test" / "images").glob("*.jpg"))) if (data_root / "test" / "images").exists() else 0

    if not (n_train_now == exp_train and n_val_now == exp_val and n_test_now == exp_test):
        raw_dir = resolve_raw_potsdam_dir(project_root, args.raw_dir)
        prepare_cache(config_path=config_path, raw_dir=raw_dir, out_dir=data_root)

    prepare_dsm_cache(
        config_path=config_path,
        out_dir=data_root,
        user_dsm_dir=args.dsm_dir,
    )

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    mask_out_dir = out_dir / "Mask_RGB_DSM_Outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Khởi tạo DataLoaders đa phương thức (2.592 Train / 864 Val / 2.016 Test)
    train_loader, val_loader, test_loader = build_rgb_dsm_dataloaders(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(
        f"[DATA] Đa phương thức (RGB + DSM) | Train: {len(train_loader.dataset)} mảnh (18 tấm) | "
        f"Val: {len(val_loader.dataset)} mảnh (6 tấm) | Test: {len(test_loader.dataset)} mảnh (14 tấm)"
    )

    # 3. Khởi tạo mô hình DualUNetResNet34RGBDSM & Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)
    model = DualUNetResNet34RGBDSM(
        num_classes=6,
        rgb_in_channels=3,
        dsm_in_channels=3,
        pretrained=True,
    ).to(device)
    criterion = CombinedCELossAndDiceLoss(
        num_classes=6,
        ignore_index=255,
        ce_weight=0.5,
        dice_weight=0.5,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[MODEL] DualUNetResNet34RGBDSM | Tổng tham số: {total_params:.2f}M (Trainable: {trainable_params:.2f}M)")

    best_ckpt_path = ckpt_dir / "best_unet_resnet34_rgb_dsm.pt"
    best_miou5_ckpt_path = ckpt_dir / "best_miou5.pt"
    best_bld_ckpt_path = ckpt_dir / "best_building_iou.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    curves_path = out_dir / "training_curves_unet_r34_rgb_dsm.png"
    history_json_path = out_dir / "training_history.json"

    # 4. Huấn luyện 30/50/100 Epochs (nếu không bật --eval_only)
    if not args.eval_only:
        backbone_params = [
            p
            for p in list(model.rgb_encoder.parameters()) + list(model.dsm_encoder.parameters())
            if p.requires_grad
        ]
        decoder_and_fusion_params = [
            p
            for p in list(model.fusion_blocks.parameters()) + list(model.decoder.parameters())
            if p.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.backbone_lr},
                {"params": decoder_and_fusion_params, "lr": args.decoder_lr},
            ],
            betas=(0.9, 0.999),
            weight_decay=args.weight_decay,
        )

        steps_per_epoch = len(train_loader) // args.grad_accum_steps
        total_steps = args.epochs * steps_per_epoch
        warmup_steps = 2 * steps_per_epoch

        def lr_lambda(current_step: int):
            if current_step < warmup_steps:
                return float(current_step + 1) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, (1.0 - progress) ** 1.0)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        start_epoch = 1
        best_val_miou = 0.0
        best_val_miou5 = 0.0
        best_val_bld_iou = 0.0
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mIoU_6cls": [],
            "val_mIoU_5cls": [],
            "val_building_iou": [],
            "val_mF1_6cls": [],
            "val_OA": [],
        }

        if last_ckpt_path.exists():
            print(f"[RESUME] Phát hiện checkpoint tại {last_ckpt_path}, đang nạp để huấn luyện tiếp...")
            ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_miou = ckpt.get("best_val_miou", 0.0)
            best_val_miou5 = ckpt.get("best_val_miou5", 0.0)
            best_val_bld_iou = ckpt.get("best_val_bld_iou", 0.0)
            loaded_hist = ckpt.get("history", {})
            for k in history:
                if k in loaded_hist:
                    history[k] = loaded_hist[k]
            print(
                f"=> Tiếp tục từ Epoch {start_epoch}/{args.epochs} "
                f"(Best mIoU-5: {best_val_miou5:.2f}% | Best Building IoU: {best_val_bld_iou:.2f}% | Best mIoU-6: {best_val_miou:.2f}%)"
            )

        val_tracker = SegmentationMetricsAccumulator(num_classes=6, ignore_index=255)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for epoch in range(start_epoch, args.epochs + 1):
            t_ep = time.time()
            model.train()
            running_train_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(
                enumerate(train_loader, 1),
                total=len(train_loader),
                desc=f"Epoch {epoch:02d}/{args.epochs:02d} [TRAIN RGB+DSM]",
                leave=False,
            )
            for step_idx, batch in pbar:
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                dsms = batch["dsm_values"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs, dsms)
                    raw_loss = criterion(out["logits"], lbls)
                    loss = raw_loss / args.grad_accum_steps

                scaler.scale(loss).backward()

                if step_idx % args.grad_accum_steps == 0 or step_idx == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                running_train_loss += raw_loss.item()
                pbar.set_postfix(
                    {"loss": f"{raw_loss.item():.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"}
                )

            avg_train_loss = running_train_loss / len(train_loader)

            # Validation
            model.eval()
            running_val_loss = 0.0
            val_tracker.reset()

            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch["pixel_values"].to(device, non_blocking=True)
                    dsms = batch["dsm_values"].to(device, non_blocking=True)
                    lbls = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                        out = model(imgs, dsms)
                        v_loss = criterion(out["logits"], lbls)
                    running_val_loss += v_loss.item()
                    val_tracker.update(out["mask_rgb_dsm"], lbls)

            avg_val_loss = running_val_loss / len(val_loader)
            val_metrics = val_tracker.compute()

            miou_6 = val_metrics["mIoU_all_6_classes"]
            miou_5 = val_metrics["mIoU_5_foreground_classes"]
            bld_iou = val_metrics["per_class"][1]["iou"]
            mf1_6 = val_metrics["mF1_all_6_classes"]
            oa = val_metrics["overall_accuracy"]

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_mIoU_6cls"].append(miou_6)
            history["val_mIoU_5cls"].append(miou_5)
            history["val_building_iou"].append(bld_iou)
            history["val_mF1_6cls"].append(mf1_6)
            history["val_OA"].append(oa)

            # 1) Lưu checkpoint tốt nhất theo mIoU 5 lớp chính (chuẩn bài báo ISPRS - bỏ Clutter)
            is_best_miou5 = miou_5 > best_val_miou5
            if is_best_miou5:
                best_val_miou5 = miou_5
                torch.save(
                    {
                        "epoch": epoch,
                        "selection_metric": "mIoU_5_foreground_classes",
                        "best_score": best_val_miou5,
                        "best_val_miou": miou_6,
                        "best_val_miou5": best_val_miou5,
                        "best_val_bld_iou": bld_iou,
                        "model_state_dict": model.state_dict(),
                        "metrics": val_metrics,
                    },
                    best_miou5_ckpt_path,
                )

            # 2) Lưu checkpoint tốt nhất theo IoU lớp Tòa nhà (Building - id=1, phục vụ tính thể tích 3D)
            is_best_bld = bld_iou > best_val_bld_iou
            if is_best_bld:
                best_val_bld_iou = bld_iou
                torch.save(
                    {
                        "epoch": epoch,
                        "selection_metric": "Building_IoU",
                        "best_score": best_val_bld_iou,
                        "best_val_miou": miou_6,
                        "best_val_miou5": miou_5,
                        "best_val_bld_iou": best_val_bld_iou,
                        "model_state_dict": model.state_dict(),
                        "metrics": val_metrics,
                    },
                    best_bld_ckpt_path,
                )

            # 3) Lưu checkpoint tốt nhất theo mIoU 6 lớp (tương thích ngược)
            is_best_miou6 = miou_6 > best_val_miou
            if is_best_miou6:
                best_val_miou = miou_6
                torch.save(
                    {
                        "epoch": epoch,
                        "selection_metric": "mIoU_all_6_classes",
                        "best_score": best_val_miou,
                        "best_val_miou": best_val_miou,
                        "best_val_miou5": miou_5,
                        "best_val_bld_iou": bld_iou,
                        "model_state_dict": model.state_dict(),
                        "metrics": val_metrics,
                    },
                    best_ckpt_path,
                )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_miou": best_val_miou,
                    "best_val_miou5": best_val_miou5,
                    "best_val_bld_iou": best_val_bld_iou,
                    "history": history,
                },
                last_ckpt_path,
            )

            with open(history_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "last_epoch": epoch,
                        "best_val_miou5": best_val_miou5,
                        "best_val_bld_iou": best_val_bld_iou,
                        "best_val_miou6": best_val_miou,
                        "history": history,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            dt = time.time() - t_ep
            tags = []
            if is_best_miou5:
                tags.append("★BEST-mIoU5")
            if is_best_bld:
                tags.append("★BEST-Building")
            if is_best_miou6:
                tags.append("★BEST-mIoU6")
            star = f" [{' | '.join(tags)}]" if tags else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} ({dt:.1f}s) | "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                f"Val mIoU(5-ISPRS): {miou_5:.2f}% | Building IoU: {bld_iou:.2f}% | "
                f"mIoU(6): {miou_6:.2f}% | OA: {oa:.2f}%{star}"
            )

        if plt is not None:
            fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
            ax[0].plot(history["train_loss"], label="Train Loss", marker="o")
            ax[0].plot(history["val_loss"], label="Val Loss", marker="s")
            ax[0].set_title("Biểu đồ Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)")
            ax[0].set_xlabel("Epoch")
            ax[0].legend()
            ax[0].grid(True, alpha=0.3)

            if history.get("val_building_iou"):
                ax[1].plot(history["val_building_iou"], label="Val Building IoU (%)", marker="*")
            ax[1].plot(history["val_mIoU_5cls"], label="Val mIoU 5-cls ISPRS (%)", marker="d")
            ax[1].plot(history["val_mIoU_6cls"], label="Val mIoU 6-cls (%)", marker="o")
            ax[1].plot(history["val_mF1_6cls"], label="Val mF1 6-cls (%)", marker="s")
            ax[1].plot(history["val_OA"], label="Val OA (%)", marker="^")
            ax[1].set_title("Độ chính xác Validation (Dual-UNet ResNet-34 RGB+DSM | 18/6/14)")
            ax[1].set_xlabel("Epoch")
            ax[1].legend(fontsize=8.5)
            ax[1].grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(curves_path, dpi=200)
            plt.close(fig)

    # 5. Đánh giá định lượng trên tập Test độc lập (14 bình đồ = 2.016 mảnh) cho các Best Checkpoints
    unet_rgb_metrics_path = project_root / "experiments" / "unet_r34_rgb_baseline" / "test_metrics_unet_r34_rgb.json"
    unet_rgb_res = None
    if unet_rgb_metrics_path.exists():
        try:
            with open(unet_rgb_metrics_path, "r", encoding="utf-8") as f:
                unet_rgb_res = json.load(f)
        except Exception:
            unet_rgb_res = None

    def evaluate_single_checkpoint(
        ckpt_path: Path,
        eval_tag: str,
        eval_title: str,
        target_out_dir: Path,
        zip_filename: str,
        metrics_filename: str,
    ) -> dict:
        ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_data["model_state_dict"])
        model.eval()
        ep_num = ckpt_data.get("epoch", -1)
        val_m5 = ckpt_data.get("best_val_miou5", ckpt_data.get("metrics", {}).get("mIoU_5_foreground_classes", 0.0))
        val_bld = ckpt_data.get("best_val_bld_iou", 0.0)
        if not val_bld and "metrics" in ckpt_data and len(ckpt_data["metrics"].get("per_class", [])) > 1:
            val_bld = ckpt_data["metrics"]["per_class"][1]["iou"]
        val_m6 = ckpt_data.get("best_val_miou", ckpt_data.get("metrics", {}).get("mIoU_all_6_classes", 0.0))

        print(
            f"\n[EVAL - {eval_title}] Đã nạp checkpoint {ckpt_path.name} từ Epoch {ep_num} "
            f"(Val mIoU-5: {val_m5:.2f}% | Val Building IoU: {val_bld:.2f}% | Val mIoU-6: {val_m6:.2f}%)"
        )

        target_out_dir.mkdir(parents=True, exist_ok=True)
        sub_mask_out_dir = target_out_dir / "Mask_RGB_DSM_Outputs"
        comp_dir = sub_mask_out_dir / "visual_comparisons"
        stitch_dir = sub_mask_out_dir / "stitched_6000x6000"
        comp_dir.mkdir(parents=True, exist_ok=True)
        stitch_dir.mkdir(parents=True, exist_ok=True)

        if args.save_patch_masks:
            id_mask_dir = sub_mask_out_dir / "class_id_masks"
            color_mask_dir = sub_mask_out_dir / "color_rgb_masks"
            id_mask_dir.mkdir(parents=True, exist_ok=True)
            color_mask_dir.mkdir(parents=True, exist_ok=True)

        test_tracker = SegmentationMetricsAccumulator(num_classes=6, ignore_index=255)
        stitch_buffers: dict[str, dict] = {}
        comparisons_per_tile: dict[str, int] = {}
        stitched_tiles_count = 0

        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Test & Ghép 14 bình đồ [{eval_tag}]"):
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                dsms = batch["dsm_values"].to(device, non_blocking=True)
                lbls = batch["labels"]
                names = batch["name"]

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs, dsms)
                    preds_tensor = out["mask_rgb_dsm"]
                    probs_np = out["probs"].float().cpu().numpy()

                test_tracker.update(preds_tensor, lbls)
                preds_np = preds_tensor.cpu().numpy().astype(np.uint8)
                lbls_np = lbls.numpy()

                for i in range(len(names)):
                    stem = names[i]
                    pred_id = preds_np[i]

                    if args.save_patch_masks:
                        pred_color = mask_id_to_rgb(pred_id)
                        Image.fromarray(pred_id, mode="L").save(
                            id_mask_dir / f"{stem}_mask_id.png", format="PNG", compress_level=6
                        )
                        Image.fromarray(pred_color, mode="RGB").save(
                            color_mask_dir / f"{stem}_mask_rgb_dsm.png", format="PNG", compress_level=6
                        )

                    parts = stem.split("_")
                    tile_id = f"{parts[1]}_{parts[2]}"
                    y0 = int(parts[5][1:])
                    x0 = int(parts[6][1:])

                    if tile_id not in stitch_buffers:
                        stitch_buffers[tile_id] = {
                            "prob": np.zeros((6, 6000, 6000), dtype=np.float32),
                            "count": np.zeros((1, 6000, 6000), dtype=np.float32),
                            "seen": 0,
                        }

                    buf = stitch_buffers[tile_id]
                    buf["prob"][:, y0 : y0 + 512, x0 : x0 + 512] += probs_np[i]
                    buf["count"][:, y0 : y0 + 512, x0 : x0 + 512] += 1.0
                    buf["seen"] += 1

                    tile_comp_cnt = comparisons_per_tile.get(tile_id, 0)
                    if plt is not None and tile_comp_cnt < 2 and buf["seen"] in {1, 72}:
                        rgb_orig = denormalize_rgb(batch["pixel_values"][i])
                        dsm_rel_vis = visualize_dsm_rel_channel(batch["dsm_values"][i])
                        gt_color = mask_id_to_rgb(lbls_np[i])
                        pred_color = mask_id_to_rgb(pred_id)

                        fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
                        axes[0].imshow(rgb_orig)
                        axes[0].set_title(f"Ảnh trực giao (R,G,B)\n{stem}")
                        axes[0].axis("off")

                        im_dsm = axes[1].imshow(dsm_rel_vis, cmap="terrain")
                        axes[1].set_title("Độ cao tương đối cục bộ DSM\n(Local Relative Height)")
                        axes[1].axis("off")
                        plt.colorbar(im_dsm, ax=axes[1], fraction=0.046, pad=0.04)

                        axes[2].imshow(gt_color)
                        axes[2].set_title("Nhãn Ground Truth")
                        axes[2].axis("off")

                        axes[3].imshow(pred_color)
                        axes[3].set_title(f"Dự đoán Mask_RGB_DSM\n({eval_tag} - Ep {ep_num})")
                        axes[3].axis("off")

                        plt.tight_layout()
                        plt.savefig(comp_dir / f"compare_{stem}.png", dpi=160)
                        plt.close(fig)
                        comparisons_per_tile[tile_id] = tile_comp_cnt + 1

                    if buf["seen"] == patches_per_tile:
                        flush_single_tile_stitch_buffer(
                            tile_id=tile_id,
                            buf=buf,
                            stitch_dir=stitch_dir,
                            mask_prefix="Mask_RGB_DSM",
                            save_prob_volume=args.save_prob_volume,
                        )
                        del stitch_buffers[tile_id]
                        stitched_tiles_count += 1

        for tile_id, buf in list(stitch_buffers.items()):
            flush_single_tile_stitch_buffer(
                tile_id=tile_id,
                buf=buf,
                stitch_dir=stitch_dir,
                mask_prefix="Mask_RGB_DSM",
                save_prob_volume=args.save_prob_volume,
            )
            del stitch_buffers[tile_id]
            stitched_tiles_count += 1

        gc.collect()
        print(f"[STITCH - {eval_tag}] Đã ghép cuốn chiếu & nén hoàn chỉnh {stitched_tiles_count} bình đồ Test 6000x6000 tại: {stitch_dir}")

        test_res = test_tracker.compute()
        test_res["selected_by"] = eval_tag
        test_res["best_epoch"] = ep_num
        metrics_json_path = target_out_dir / metrics_filename
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(test_res, f, indent=2, ensure_ascii=False)

        if target_out_dir != out_dir:
            shutil.copy2(metrics_json_path, out_dir / metrics_filename)
            if curves_path.exists():
                shutil.copy2(curves_path, target_out_dir / curves_path.name)

        zip_files = [metrics_json_path, comp_dir, stitch_dir]
        if (target_out_dir / curves_path.name).exists():
            zip_files.append(target_out_dir / curves_path.name)
        elif curves_path.exists() and target_out_dir == out_dir:
            zip_files.append(curves_path)

        zip_out_path = pack_evaluation_results_zip(
            out_dir=target_out_dir,
            zip_name=zip_filename,
            files_and_dirs=zip_files,
        )
        zip_mb = zip_out_path.stat().st_size / (1024 * 1024)

        print("\n" + "=" * 98)
        print(f"KẾT QUẢ TEST (14 BÌNH ĐỒ = 2.016 MẢNH) [{eval_title} | Epoch {ep_num}]")
        print("=" * 98)
        print(
            f"{'ID':<3} | {'Tên lớp (ISPRS)':<20} | {'IoU RGB+DSM':>11} | {'F1 RGB+DSM':>10} | "
            f"{'ΔIoU vs Mốc MiT-B2':>18} | {'ΔIoU vs UNet-RGB':>16}"
        )
        print("-" * 98)
        for idx, cls_item in enumerate(test_res["per_class"]):
            iou_now = cls_item["iou"]
            f1_now = cls_item["f1"]
            d_mit = iou_now - SEGFORMER_RGB_MILESTONE["per_class_iou"][idx]
            d_mit_str = f"{d_mit:+7.2f}%"
            if unet_rgb_res is not None:
                d_unet = iou_now - unet_rgb_res["per_class"][idx]["iou"]
                d_unet_str = f"{d_unet:+7.2f}%"
            else:
                d_unet_str = "N/A"
            print(
                f"{cls_item['class_id']:<3} | {cls_item['name']:<20} | {iou_now:>10.2f}% | {f1_now:>9.2f}% | "
                f"{d_mit_str:>18} | {d_unet_str:>16}"
            )
        print("-" * 98)
        bld_cls = test_res["per_class"][1]
        print(
            f"★ Trọng tâm Tòa nhà (Building - ID 1) : IoU = {bld_cls['iou']:.2f}% | F1 = {bld_cls['f1']:.2f}% | "
            f"Precision = {bld_cls['precision']:.2f}% | Recall = {bld_cls['recall']:.2f}%"
        )
        print(
            f"Mean IoU (5 lớp chính - chuẩn ISPRS)  : {test_res['mIoU_5_foreground_classes']:.2f}% "
            f"(Mốc SegFormer RGB: {SEGFORMER_RGB_MILESTONE['mIoU_5_foreground_classes']:.2f}%)"
        )
        print(
            f"Mean IoU (Tất cả 6 lớp)               : {test_res['mIoU_all_6_classes']:.2f}% "
            f"(Mốc SegFormer RGB: {SEGFORMER_RGB_MILESTONE['mIoU_all_6_classes']:.2f}%)"
        )
        print(
            f"Mean F1-Score (5 lớp chính ISPRS)     : {test_res['mF1_5_foreground_classes']:.2f}% "
            f"(Mốc SegFormer RGB: {SEGFORMER_RGB_MILESTONE['mF1_5_foreground_classes']:.2f}%)"
        )
        print(
            f"Mean F1-Score (Tất cả 6 lớp)          : {test_res['mF1_all_6_classes']:.2f}% "
            f"(Mốc SegFormer RGB: {SEGFORMER_RGB_MILESTONE['mF1_all_6_classes']:.2f}%)"
        )
        print(
            f"Overall Pixel Accuracy (OA)           : {test_res['overall_accuracy']:.2f}% "
            f"(Mốc SegFormer RGB: {SEGFORMER_RGB_MILESTONE['overall_accuracy']:.2f}%)"
        )
        print("=" * 98)
        print(f"- Thư mục kết quả   : {target_out_dir}")
        print(f"- Gói ZIP nén tải về: {zip_out_path} ({zip_mb:.2f} MB)")
        return test_res

    # Danh sách các checkpoint cần đánh giá Test:
    # 1. best_miou5.pt        -> Lưu ở thư mục gốc out_dir (chuẩn 5 lớp chính ISPRS)
    # 2. best_building_iou.pt -> Lưu đầy đủ ở thư mục con out_dir / "eval_best_building_iou" (chuẩn Tòa nhà tính thể tích)
    if best_miou5_ckpt_path.exists():
        evaluate_single_checkpoint(
            ckpt_path=best_miou5_ckpt_path,
            eval_tag="Best_mIoU5_ISPRS",
            eval_title="CHECKPOINT ĐỈNH mIoU 5 LỚP CHÍNH (CHUẨN ISPRS)",
            target_out_dir=out_dir,
            zip_filename="unet_r34_rgb_dsm_miou5_eval_results.zip",
            metrics_filename="test_metrics_unet_r34_rgb_dsm.json",
        )
        shutil.copy2(
            out_dir / "test_metrics_unet_r34_rgb_dsm.json",
            out_dir / "test_metrics_best_miou5.json",
        )

        if best_bld_ckpt_path.exists():
            bld_eval_dir = out_dir / "eval_best_building_iou"
            evaluate_single_checkpoint(
                ckpt_path=best_bld_ckpt_path,
                eval_tag="Best_Building_IoU",
                eval_title="CHECKPOINT ĐỈNH LỚP TÒA NHÀ (BUILDING IoU - TÍNH THỂ TÍCH 3D)",
                target_out_dir=bld_eval_dir,
                zip_filename="unet_r34_rgb_dsm_building_iou_eval_results.zip",
                metrics_filename="test_metrics_unet_r34_rgb_dsm.json",
            )
            shutil.copy2(
                bld_eval_dir / "test_metrics_unet_r34_rgb_dsm.json",
                out_dir / "test_metrics_best_building_iou.json",
            )
            if history_json_path.exists():
                shutil.copy2(history_json_path, bld_eval_dir / "training_history.json")
    elif best_ckpt_path.exists():
        # Tương thích ngược với thư mục chỉ có best_unet_resnet34_rgb_dsm.pt
        evaluate_single_checkpoint(
            ckpt_path=best_ckpt_path,
            eval_tag="Best_mIoU6",
            eval_title="CHECKPOINT ĐỈNH mIoU 6 LỚP",
            target_out_dir=out_dir,
            zip_filename="unet_r34_rgb_dsm_eval_results.zip",
            metrics_filename="test_metrics_unet_r34_rgb_dsm.json",
        )
    else:
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất tại: {ckpt_dir}")


if __name__ == "__main__":
    main()
