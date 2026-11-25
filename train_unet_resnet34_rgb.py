"""
Script huấn luyện, kiểm định, đánh giá tập Test (14 bình đồ) và ghép bình đồ 6000x6000
cho Nhánh cơ sở (Baseline - Chỉ RGB) với kiến trúc U-Net (Backbone ResNet-34).

Tuân thủ 100% quy chuẩn thực nghiệm Full Benchmark 38 bình đồ (18 Train / 6 Val / 14 Test):
- Tự động kiểm tra / cắt sẵn bộ đệm 5.472 mảnh 512x512 (2.592 Train / 864 Val / 2.016 Test)
- Seed = 42, Epochs = 30, Batch Size = 8, Grad Accum = 2 (Effective BS = 16)
- Optimizer: AdamW (weight_decay = 0.01), Backbone LR = 6e-5, Decoder LR = 6e-4
- Scheduler: Linear Warmup (2 epochs = 324 bước optimizer) + Polynomial Decay (power = 1.0)
- Loss: 0.5 * CrossEntropy + 0.5 * Macro Soft Dice (dims=(0,2,3), eps=1.0)
- Hậu xử lý & Nén khi Infer:
    + On-Demand Streaming 3D Probability Volume Stitching (6 x 6000 x 6000) cho cả 14 bình đồ Test
      (ghép cuốn chiếu & giải phóng RAM ngay khi đủ 144 mảnh/bình đồ, chỉ tốn tối đa ~864 MB RAM).
    + Nén thể tích xác suất bằng np.savez_compressed (.npz) giảm ~10x dung lượng.
    + Tự động đóng gói nén toàn bộ kết quả đánh giá thành 1 file unet_r34_rgb_eval_results.zip.
"""

import argparse
import gc
import json
import os
import random
import time
import zipfile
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
from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    POTSDAM_CLASSES,
    build_dataloaders,
    mask_id_to_rgb,
)
from src.inference_mask_rgb import SegmentationMetricsAccumulator
from src.model_unet_resnet34_rgb import CombinedCELossAndDiceLoss, UNetResNet34RGBBaseline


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
    img = torch.clamp(img * 255.0, 0, 255).byte().permute(1, 2, 0).numpy()
    return img


def flush_single_tile_stitch_buffer(
    tile_id: str,
    buf: dict,
    stitch_dir: Path,
    mask_prefix: str = "Mask_RGB",
    save_prob_volume: bool = False,
):
    """
    Chuẩn hóa thể tích xác suất 3D (6 x 6000 x 6000) của 1 bình đồ Test,
    lưu ảnh 6000x6000 nén PNG (compress_level=6) và file .npz nén (nếu bật --save_prob_volume).
    """
    avg_prob = buf["prob"] / np.maximum(buf["count"], 1.0)
    full_mask_id = np.argmax(avg_prob, axis=0).astype(np.uint8)
    full_mask_color = mask_id_to_rgb(full_mask_id)

    Image.fromarray(full_mask_id, mode="L").save(
        stitch_dir / f"top_potsdam_{tile_id}_{mask_prefix}_id_6000x6000.png",
        format="PNG",
        optimize=True,
        compress_level=6,
    )
    Image.fromarray(full_mask_color, mode="RGB").save(
        stitch_dir / f"top_potsdam_{tile_id}_{mask_prefix}_color_6000x6000.png",
        format="PNG",
        optimize=True,
        compress_level=6,
    )
    if save_prob_volume:
        np.savez_compressed(
            stitch_dir / f"top_potsdam_{tile_id}_prob_volume_6x6000x6000.npz",
            prob=avg_prob.astype(np.float16),
        )


def pack_evaluation_results_zip(out_dir: Path, zip_name: str, files_and_dirs: list[Path]) -> Path:
    """
    Đóng gói nén toàn bộ kết quả đánh giá (JSON metrics, biểu đồ, ảnh so sánh, 14 bình đồ 6000x6000)
    thành 1 file .zip duy nhất để dễ dàng tải từ Server GPU về máy cá nhân.
    """
    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for item in files_and_dirs:
            if not item.exists():
                continue
            if item.is_file():
                zf.write(item, arcname=item.relative_to(out_dir))
            elif item.is_dir():
                for sub_file in sorted(item.rglob("*")):
                    if sub_file.is_file() and sub_file.suffix.lower() in {".png", ".jpg", ".json", ".txt"}:
                        zf.write(sub_file, arcname=sub_file.relative_to(out_dir))
    return zip_path


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện & Đánh giá U-Net (ResNet-34) RGB Baseline trên 38 bình đồ (18/6/14)"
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
    parser.add_argument("--output_dir", type=str, default=str(project_root / "experiments" / "unet_r34_rgb_baseline"))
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

    print("=" * 82)
    print("NHÁNH CƠ SỞ (BASELINE - CHỈ RGB) VỚI U-NET (BACKBONE RESNET-34) | 38 BÌNH ĐỒ (18/6/14)")
    print("=" * 82)
    print(f"- Thiết bị thực thi : {device}")
    if torch.cuda.is_available():
        print(f"- Tên GPU           : {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"- Dung lượng VRAM   : {vram_gb:.2f} GB")
    print("=" * 82)

    # 1. Tự động kiểm tra hoặc cắt sẵn 5.472 mảnh 512x512 (18 Train / 6 Val / 14 Test) vào thư mục đệm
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

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    mask_out_dir = out_dir / "Mask_RGB_Outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Khởi tạo DataLoaders (2.592 Train / 864 Val / 2.016 Test)
    train_loader, val_loader, test_loader = build_dataloaders(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(
        f"[DATA] Train: {len(train_loader.dataset)} mảnh (18 tấm) | "
        f"Val: {len(val_loader.dataset)} mảnh (6 tấm) | "
        f"Test: {len(test_loader.dataset)} mảnh (14 tấm)"
    )

    # 3. Khởi tạo mô hình U-Net (ResNet-34) & Hàm mất mát kết hợp (0.5 CE + 0.5 Macro Soft Dice)
    model = UNetResNet34RGBBaseline(num_classes=6, in_channels=3, pretrained=True).to(device)
    criterion = CombinedCELossAndDiceLoss(num_classes=6, ignore_index=255, ce_weight=0.5, dice_weight=0.5).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[MODEL] UNetResNet34RGBBaseline | Tổng tham số: {total_params:.2f}M (Trainable: {trainable_params:.2f}M)")

    best_ckpt_path = ckpt_dir / "best_unet_resnet34_rgb.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    curves_path = out_dir / "training_curves_unet_r34_rgb.png"

    # 4. Huấn luyện 30 Epochs (nếu không bật --eval_only)
    if not args.eval_only:
        backbone_params = [p for p in model.encoder.parameters() if p.requires_grad]
        decoder_params = [p for p in model.decoder.parameters() if p.requires_grad]

        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.backbone_lr},
                {"params": decoder_params, "lr": args.decoder_lr},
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
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mIoU_6cls": [],
            "val_mIoU_5cls": [],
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
            best_val_miou = ckpt["best_val_miou"]
            history = ckpt["history"]
            print(f"=> Tiếp tục từ Epoch {start_epoch}/{args.epochs} (Best Val mIoU 6-cls: {best_val_miou:.2f}%)")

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
                desc=f"Epoch {epoch:02d}/{args.epochs:02d} [TRAIN RGB]",
                leave=False,
            )
            for step_idx, batch in pbar:
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs)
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
                    lbls = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                        out = model(imgs)
                        v_loss = criterion(out["logits"], lbls)
                    running_val_loss += v_loss.item()
                    val_tracker.update(out["mask_rgb"], lbls)

            avg_val_loss = running_val_loss / len(val_loader)
            val_metrics = val_tracker.compute()

            miou_6 = val_metrics["mIoU_all_6_classes"]
            miou_5 = val_metrics["mIoU_5_foreground_classes"]
            mf1_6 = val_metrics["mF1_all_6_classes"]
            oa = val_metrics["overall_accuracy"]

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_mIoU_6cls"].append(miou_6)
            history["val_mIoU_5cls"].append(miou_5)
            history["val_mF1_6cls"].append(mf1_6)
            history["val_OA"].append(oa)

            is_best = miou_6 > best_val_miou
            if is_best:
                best_val_miou = miou_6
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_miou": best_val_miou,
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
                    "history": history,
                },
                last_ckpt_path,
            )

            dt = time.time() - t_ep
            star = " ★ [NEW BEST]" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} ({dt:.1f}s) | "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                f"Val mIoU(6): {miou_6:.2f}% | mIoU(5-ISPRS): {miou_5:.2f}% | "
                f"mF1: {mf1_6:.2f}% | OA: {oa:.2f}%{star}"
            )

        # Lưu biểu đồ lịch sử huấn luyện
        if plt is not None:
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
            ax[0].plot(history["train_loss"], label="Train Loss", marker="o")
            ax[0].plot(history["val_loss"], label="Val Loss", marker="s")
            ax[0].set_title("Biểu đồ Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)")
            ax[0].set_xlabel("Epoch")
            ax[0].legend()
            ax[0].grid(True, alpha=0.3)

            ax[1].plot(history["val_mIoU_5cls"], label="Val mIoU 5-cls ISPRS (%)", marker="d")
            ax[1].plot(history["val_mIoU_6cls"], label="Val mIoU 6-cls (%)", marker="o")
            ax[1].plot(history["val_mF1_6cls"], label="Val mF1 6-cls (%)", marker="s")
            ax[1].plot(history["val_OA"], label="Val OA (%)", marker="^")
            ax[1].set_title("Độ chính xác Validation (U-Net ResNet-34 | 18 Train / 6 Val)")
            ax[1].set_xlabel("Epoch")
            ax[1].legend()
            ax[1].grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(curves_path, dpi=200)
            plt.close(fig)

    # 5. Đánh giá định lượng trên tập Test độc lập (14 bình đồ = 2.016 mảnh)
    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất tại: {best_ckpt_path}")

    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()
    print(
        f"\n[EVAL] Đã nạp checkpoint tốt nhất từ Epoch {best_ckpt['epoch']} "
        f"(Best Val mIoU 6-cls = {best_ckpt['best_val_miou']:.2f}%)"
    )

    test_tracker = SegmentationMetricsAccumulator(num_classes=6, ignore_index=255)
    comp_dir = mask_out_dir / "visual_comparisons"
    stitch_dir = mask_out_dir / "stitched_6000x6000"
    comp_dir.mkdir(parents=True, exist_ok=True)
    stitch_dir.mkdir(parents=True, exist_ok=True)

    if args.save_patch_masks:
        id_mask_dir = mask_out_dir / "class_id_masks"
        color_mask_dir = mask_out_dir / "color_rgb_masks"
        id_mask_dir.mkdir(parents=True, exist_ok=True)
        color_mask_dir.mkdir(parents=True, exist_ok=True)

    # Bộ đệm Streaming Stitch (Mục 5.2): Chỉ cấp phát khi gặp bình đồ và giải phóng RAM ngay khi đủ 144 mảnh
    stitch_buffers: dict[str, dict] = {}
    comparisons_per_tile: dict[str, int] = {}
    stitched_tiles_count = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Đánh giá & Ghép cuốn chiếu 14 bình đồ TEST"):
            imgs = batch["pixel_values"].to(device, non_blocking=True)
            lbls = batch["labels"]
            names = batch["name"]

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                out = model(imgs)
                preds_tensor = out["mask_rgb"]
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
                        color_mask_dir / f"{stem}_mask_rgb.png", format="PNG", compress_level=6
                    )

                # Định dạng tên mảnh: potsdam_<row>_<col>_rXX_cYY_yYYYY_xXXXX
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

                # Lưu 2 ảnh so sánh trực quan tiêu biểu trên mỗi bình đồ Test (14 x 2 = 28 ảnh)
                tile_comp_cnt = comparisons_per_tile.get(tile_id, 0)
                if plt is not None and tile_comp_cnt < 2 and buf["seen"] in {1, 72}:
                    rgb_orig = denormalize_rgb(batch["pixel_values"][i])
                    gt_color = mask_id_to_rgb(lbls_np[i])
                    pred_color = mask_id_to_rgb(pred_id)

                    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
                    axes[0].imshow(rgb_orig)
                    axes[0].set_title(f"Ảnh trực giao (R,G,B)\n{stem}")
                    axes[0].axis("off")

                    axes[1].imshow(gt_color)
                    axes[1].set_title("Nhãn Ground Truth")
                    axes[1].axis("off")

                    axes[2].imshow(pred_color)
                    axes[2].set_title("Mặt nạ dự đoán Mask_RGB\n(U-Net ResNet-34)")
                    axes[2].axis("off")

                    plt.tight_layout()
                    plt.savefig(comp_dir / f"compare_{stem}.png", dpi=160)
                    plt.close(fig)
                    comparisons_per_tile[tile_id] = tile_comp_cnt + 1

                # Ngay khi gom đủ 144 mảnh của bình đồ tile_id -> Ghép, nén & giải phóng RAM ngay
                if buf["seen"] == patches_per_tile:
                    flush_single_tile_stitch_buffer(
                        tile_id=tile_id,
                        buf=buf,
                        stitch_dir=stitch_dir,
                        mask_prefix="Mask_RGB",
                        save_prob_volume=args.save_prob_volume,
                    )
                    del stitch_buffers[tile_id]
                    stitched_tiles_count += 1

    # Xả nốt các bộ đệm còn lại (nếu có bình đồ nào chưa đủ 144 mảnh)
    for tile_id, buf in list(stitch_buffers.items()):
        flush_single_tile_stitch_buffer(
            tile_id=tile_id,
            buf=buf,
            stitch_dir=stitch_dir,
            mask_prefix="Mask_RGB",
            save_prob_volume=args.save_prob_volume,
        )
        del stitch_buffers[tile_id]
        stitched_tiles_count += 1

    gc.collect()
    print(f"[STITCH] Đã ghép cuốn chiếu & nén hoàn chỉnh {stitched_tiles_count} bình đồ Test 6000x6000 tại: {stitch_dir}")

    test_res = test_tracker.compute()
    metrics_json_path = out_dir / "test_metrics_unet_r34_rgb.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(test_res, f, indent=2, ensure_ascii=False)

    # Đóng gói nén toàn bộ kết quả đánh giá thành 1 file .zip duy nhất để tải về máy
    zip_out_path = pack_evaluation_results_zip(
        out_dir=out_dir,
        zip_name="unet_r34_rgb_eval_results.zip",
        files_and_dirs=[metrics_json_path, curves_path, comp_dir, stitch_dir],
    )
    zip_mb = zip_out_path.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 84)
    print("KẾT QUẢ TEST (14 BÌNH ĐỒ = 2.016 MẢNH): U-NET (RESNET-34) - NHÁNH CƠ SỞ (CHỈ RGB)")
    print("=" * 84)
    print(f"{'ID':<4} | {'Tên lớp (ISPRS)':<22} | {'Tên tiếng Việt':<26} | {'IoU (%)':>9} | {'F1 / Dice (%)':>13}")
    print("-" * 84)
    for cls_item in test_res["per_class"]:
        print(
            f"{cls_item['class_id']:<4} | {cls_item['name']:<22} | {cls_item['name_vi']:<26} | "
            f"{cls_item['iou']:>8.2f}% | {cls_item['f1']:>12.2f}%"
        )
    print("-" * 84)
    print(f"Mean IoU (5 lớp chính - chuẩn ISPRS)  : {test_res['mIoU_5_foreground_classes']:.2f}%")
    print(f"Mean IoU (Tất cả 6 lớp)               : {test_res['mIoU_all_6_classes']:.2f}%")
    print(f"Mean F1-Score (5 lớp chính ISPRS)     : {test_res['mF1_5_foreground_classes']:.2f}%")
    print(f"Mean F1-Score (Tất cả 6 lớp)          : {test_res['mF1_all_6_classes']:.2f}%")
    print(f"Overall Pixel Accuracy (OA)           : {test_res['overall_accuracy']:.2f}%")
    print("=" * 84)
    print(f"- Thư mục kết quả   : {out_dir}")
    print(f"- Gói ZIP nén tải về: {zip_out_path} ({zip_mb:.2f} MB)")


if __name__ == "__main__":
    main()
