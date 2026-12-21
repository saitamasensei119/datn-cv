"""
Script huấn luyện, kiểm định, đánh giá tập Test (14 bình đồ) và ghép bình đồ 6000x6000
cho Nhánh Đa phương thức (RGB + nDSM) với kiến trúc ConvNeXt V2-Tiny + UPerNet (Early Fusion 4 kênh).

Tuân thủ 100% quy chuẩn thực nghiệm Full Benchmark 38 bình đồ (18 Train / 6 Val / 14 Test):
- Tự động kiểm tra / cắt sẵn bộ đệm 5.472 mảnh RGB + Mask + nDSM 512x512 (2.592 Train / 864 Val / 2.016 Test)
- Hỗ trợ cả GT nDSM lẫn Predicted nDSM sinh từ DSM2DTM (--ndsm_dir + --data_root riêng)
- Đầu vào 4 kênh đồng bộ: [R, G, B] (ImageNet Z-Score) + [nDSM 1 kênh Chiều cao vật lý toàn cục H_lin trong [-1, +2]]
- Tái sử dụng nguyên vẹn kiến trúc ConvNeXtV2TinyUPerNet(in_channels=4) để kiểm soát biến số tuyệt đối
  khi đối sánh Ablation với nhánh ConvNeXt V2-Tiny RGB+DSM
- Mặc định 100 epochs (Seed = 42, Batch Size = 8, Grad Accum = 2 -> Effective BS = 16 -> 16.200 bước optimizer)
- Optimizer: AdamW (weight_decay = 0.01), Backbone LR = 6e-5, Decoder LR = 6e-4, max_grad_norm = 1.0
- Scheduler: Linear Warmup (2 epochs = 324 bước optimizer) + Polynomial Decay (power = 1.0)
- Loss: 0.5 * CrossEntropy (ignore_index=255) + 0.5 * Macro Soft Dice (dims=(0,2,3), smooth=1.0) (+ 0.4 * Aux Loss khi train)
- Lưu 3 best checkpoints độc lập + last_checkpoint.pt (auto-resume)
- Ghép cuốn chiếu 14 bình đồ Test 6000x6000 (<= 864 MB RAM), xuất ảnh so sánh 4 cột [RGB | nDSM (m) | GT | Pred],
  không tự động tạo .zip và không nhân bản training_history.json / training_curves vào eval_best_building_iou/.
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
from typing import Optional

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
from scripts.prepare_potsdam_ndsm_cache import prepare_ndsm_cache
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, mask_id_to_rgb
from src.dataset_rgb_ndsm import (
    NDSM_LINEAR_SCALE_M,
    NDSM_MAX_HEIGHT_M,
    build_rgb_ndsm_dataloaders,
)
from src.inference_mask_rgb import SegmentationMetricsAccumulator
from src.model_convnextv2_seg import CombinedCELossAndDiceLoss, ConvNeXtV2TinyUPerNet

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
    img = torch.clamp(img * 255.0, 0, 255).byte().permute(1, 2, 0).numpy()
    return img


def visualize_ndsm_channel(ndsm_tensor_chw: torch.Tensor, mode: str = "linear") -> np.ndarray:
    """Khôi phục chiều cao vật lý nDSM (mét, [0..35]m) từ tensor 1 kênh để trực quan hóa."""
    ch = ndsm_tensor_chw[0].detach().cpu().numpy()
    if mode == "log":
        height_meters = np.expm1(((ch + 1.0) * 0.5) * _LOG1P_MAX_H)
    else:
        height_meters = (ch + 1.0) * NDSM_LINEAR_SCALE_M
    return np.clip(height_meters, 0.0, NDSM_MAX_HEIGHT_M)


def flush_single_tile_stitch_buffer(
    tile_id: str,
    buf: dict,
    stitch_dir: Path,
    mask_prefix: str = "Mask_RGB_nDSM",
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


def print_test_summary_table(
    res_dict: dict,
    title: str,
    convnext_rgb_res: Optional[dict] = None,
    convnext_dsm_res: Optional[dict] = None,
    segformer_ndsm_res: Optional[dict] = None,
):
    """In bảng tổng kết chi tiết IoU, BIoU, F1, Precision, Recall, OA, đối chiếu tùy chọn và hiệu năng."""
    refs: list[tuple[str, dict]] = []
    if convnext_rgb_res is not None and bool(convnext_rgb_res.get("per_class")):
        refs.append(("Δ vs CNX-RGB", convnext_rgb_res))
    if convnext_dsm_res is not None and bool(convnext_dsm_res.get("per_class")):
        refs.append(("Δ vs CNX-DSM", convnext_dsm_res))
    if segformer_ndsm_res is not None and bool(segformer_ndsm_res.get("per_class")):
        refs.append(("Δ vs SegF-nDSM", segformer_ndsm_res))

    width = 108 if not refs else (82 + 17 * len(refs))

    print("\n" + "=" * width)
    print(title)
    print("=" * width)
    if refs:
        header = (
            f"{'ID':<3} | {'Tên lớp (ISPRS)':<20} | {'IoU (%)':>8} | {'BIoU (5px)':>10} | "
            f"{'F1 (%)':>8} | {'Prec/Rec (%)':>13}"
        )
        for col_name, _ in refs:
            header += f" | {col_name:>14}"
        print(header)
    else:
        print(
            f"{'ID':<3} | {'Tên lớp (ISPRS)':<20} | {'Tên tiếng Việt':<24} | "
            f"{'IoU (%)':>8} | {'BIoU (5px)':>10} | {'F1 (%)':>8} | {'Prec/Rec (%)':>13}"
        )
    print("-" * width)

    for idx, cls_item in enumerate(res_dict["per_class"]):
        iou_v = cls_item["iou"]
        biou_v = cls_item.get("biou", 0.0)
        f1_v = cls_item["f1"]
        prec_v = cls_item.get("precision", 0.0)
        rec_v = cls_item.get("recall", 0.0)
        pr_str = f"{prec_v:.1f}/{rec_v:.1f}%"

        if refs:
            row = (
                f"{cls_item['class_id']:<3} | {cls_item['name']:<20} | {iou_v:>7.2f}% | "
                f"{biou_v:>9.2f}% | {f1_v:>7.2f}% | {pr_str:>13}"
            )
            for _, ref_dict in refs:
                ref_list = ref_dict["per_class"]
                d_str = f"{iou_v - ref_list[idx]['iou']:+7.2f}%" if idx < len(ref_list) else "N/A"
                row += f" | {d_str:>14}"
            print(row)
        else:
            print(
                f"{cls_item['class_id']:<3} | {cls_item['name']:<20} | {cls_item['name_vi']:<24} | "
                f"{iou_v:>7.2f}% | {biou_v:>9.2f}% | {f1_v:>7.2f}% | {pr_str:>13}"
            )

    print("-" * width)
    bld = res_dict["per_class"][1]
    print(
        f"★ Trọng tâm Tòa nhà (Building - ID 1) : IoU = {bld['iou']:.2f}% | BIoU (5px) = {bld.get('biou', 0.0):.2f}% | "
        f"F1 = {bld['f1']:.2f}% | Precision = {bld.get('precision', 0.0):.2f}% | Recall = {bld.get('recall', 0.0):.2f}%"
    )
    print(
        f"Mean IoU  (5 lớp chính ISPRS)         : {res_dict['mIoU_5_foreground_classes']:.2f}% | "
        f"Mean BIoU (5 lớp chính ISPRS) : {res_dict['mBIoU_5_foreground_classes']:.2f}%"
    )
    print(
        f"Mean IoU  (Tất cả 6 lớp)              : {res_dict['mIoU_all_6_classes']:.2f}% | "
        f"Mean BIoU (Tất cả 6 lớp)      : {res_dict['mBIoU_all_6_classes']:.2f}%"
    )
    print(
        f"Mean F1   (5 lớp ISPRS / 6 lớp)       : {res_dict['mF1_5_foreground_classes']:.2f}% / "
        f"{res_dict['mF1_all_6_classes']:.2f}% | Overall Pixel Accuracy (OA)   : {res_dict['overall_accuracy']:.2f}%"
    )

    eff = res_dict.get("efficiency") or {}
    if eff:
        print(
            f"Peak VRAM Train (allocated/reserved)  : {eff.get('train_peak_vram_allocated_mb', 0.0):.2f} / "
            f"{eff.get('train_peak_vram_reserved_mb', 0.0):.2f} MB | "
            f"Peak VRAM Infer (alloc/res)   : {eff.get('eval_peak_vram_allocated_mb', 0.0):.2f} / "
            f"{eff.get('eval_peak_vram_reserved_mb', 0.0):.2f} MB [{eff.get('gpu_name', 'N/A')}]"
        )
        print(
            f"Tổng thời gian Train                  : {eff.get('total_train_time_sec', 0.0):.1f}s "
            f"({eff.get('total_train_time_min', 0.0):.2f} phút = {eff.get('total_train_time_hours', 0.0):.4f} giờ GPU) | "
            f"TB: {eff.get('avg_epoch_time_sec', 0.0):.1f}s/ep | "
            f"Tới Best Ep {res_dict.get('best_epoch', 0)}: {eff.get('time_to_best_epoch_hours', 0.0):.4f}h"
        )
    print("=" * width)


def main():
    parser = argparse.ArgumentParser(
        description="Huấn luyện & Đánh giá ConvNeXt V2-Tiny + UPerNet (Early Fusion 4 kênh: RGB + nDSM) trên 38 bình đồ ISPRS Potsdam"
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
        "--ndsm_dir",
        type=str,
        default=None,
        help="Thư mục chứa ndsm_potsdam_<RR>_<CC>.tif hoặc pred_ndsm.tif từ DSM2DTM",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(project_root / "experiments" / "convnextv2_tiny_upernet_rgb_ndsm_ep100"),
        help="Thư mục lưu checkpoints, biểu đồ và kết quả đánh giá",
    )
    parser.add_argument(
        "--pretrained_model_name",
        type=str,
        default="facebook/convnextv2-tiny-1k-224",
        help="Tên model Hugging Face hoặc đường dẫn cache cục bộ (mặc định: facebook/convnextv2-tiny-1k-224)",
    )
    parser.add_argument(
        "--height_init",
        type=str,
        choices=["mean", "zero"],
        default="mean",
        help="Cách khởi tạo trọng số kênh thứ 4 (nDSM) ở stem Conv2d: 'mean' (mặc định) hoặc 'zero'",
    )
    parser.add_argument(
        "--ndsm_1ch_mode",
        type=str,
        choices=["linear", "log"],
        default="linear",
        help="Cách chuẩn hóa 1 kênh nDSM: 'linear' (H_lin in [-1,+2], mặc định) hoặc 'log' (H_log in [-1,+1])",
    )
    parser.add_argument(
        "--decoder_hidden_size",
        type=int,
        default=256,
        help="Số kênh ẩn FPN/PPM của đầu giải mã UPerNet (mặc định: 256; truyền 512 nếu dùng full ADE20K)",
    )
    parser.add_argument(
        "--no_aux_head",
        action="store_true",
        help="Tắt nhánh Auxiliary FCN Head tại stage3 (mặc định bật với trọng số aux_loss_weight=0.4)",
    )
    parser.add_argument(
        "--aux_loss_weight",
        type=float,
        default=0.4,
        help="Trọng số hàm mất mát phụ Auxiliary FCN Head khi huấn luyện (mặc định: 0.4)",
    )
    parser.add_argument(
        "--drop_path_rate",
        type=float,
        default=0.2,
        help="Tỷ lệ Stochastic Depth (DropPath) của backbone ConvNeXt V2-Tiny (mặc định: 0.2)",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Số chu kỳ huấn luyện (mặc định: 100)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--backbone_lr", type=float, default=6e-5)
    parser.add_argument("--decoder_lr", type=float, default=6e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--layer_decay",
        type=float,
        default=1.0,
        help="Hệ số Layer-wise LR Decay cho backbone ConvNeXt V2-Tiny (1.0=tắt; 0.9=chuẩn bài báo FCMAE, tự tách no_wd cho bias/norm/GRN)",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Ngưỡng cắt gradient (đặt 0 để tắt; mặc định: 1.0 giúp ổn định huấn luyện)",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Chỉ chạy đánh giá trên tập Test từ các best checkpoints đã lưu",
    )
    parser.add_argument(
        "--save_patch_masks",
        action="store_true",
        help="Lưu thêm toàn bộ 2.016 cặp ảnh mảnh lẻ 512x512 (mặc định tắt)",
    )
    parser.add_argument(
        "--save_prob_volume",
        action="store_true",
        help="Lưu thêm file nén .npz thể tích xác suất 6x6000x6000 (float16 compressed)",
    )
    parser.add_argument(
        "--convnext_rgb_metrics",
        type=str,
        default=None,
        help="Đường dẫn JSON kết quả Test của ConvNeXt V2-Tiny RGB để in cột đối chiếu ΔIoU (tùy chọn)",
    )
    parser.add_argument(
        "--convnext_dsm_metrics",
        type=str,
        default=None,
        help="Đường dẫn JSON kết quả Test của ConvNeXt V2-Tiny RGB+DSM để in cột đối chiếu ΔIoU (tùy chọn)",
    )
    parser.add_argument(
        "--segformer_ndsm_metrics",
        type=str,
        default=None,
        help="Đường dẫn JSON kết quả Test của SegFormer MiT-B2 RGB+nDSM để in cột đối chiếu ΔIoU (tùy chọn)",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    use_aux = not args.no_aux_head

    print("=" * 98)
    print("NHÁNH ĐA PHƯƠNG THỨC (RGB + nDSM) - CONVNEXT V2-TINY + UPERNET (EARLY FUSION 4 KÊNH) | 38 BÌNH ĐỒ")
    print("=" * 98)
    print(f"- Thiết bị thực thi   : {device}")
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"- Tên GPU             : {gpu_name}")
        print(f"- Dung lượng VRAM     : {vram_gb:.2f} GB")
    print(
        f"- Kiến trúc           : {args.pretrained_model_name} + UPerNet(hs={args.decoder_hidden_size}, "
        f"aux={use_aux}, height_init={args.height_init}, ndsm_mode={args.ndsm_1ch_mode}, "
        f"drop_path={args.drop_path_rate}, eval_only={args.eval_only})"
    )
    print(
        f"- Cấu hình huấn luyện : epochs={args.epochs} | BS={args.batch_size} x {args.grad_accum_steps} "
        f"(Eff BS={args.batch_size * args.grad_accum_steps}) | LR={args.backbone_lr}/{args.decoder_lr} | "
        f"wd={args.weight_decay} | layer_decay={args.layer_decay} | clip={args.max_grad_norm}"
    )
    print("=" * 98)

    # 1. Tự động kiểm tra / cắt sẵn đủ 5.472 mảnh RGB + Mask và 5.472 mảnh nDSM (.npy float32)
    data_root = Path(args.data_root)
    config_path = Path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    patches_per_tile = len(cfg["grid_offsets"]) ** 2
    exp_train = len(cfg["splits"]["train"]) * patches_per_tile
    exp_val = len(cfg["splits"]["val"]) * patches_per_tile
    exp_test = len(cfg["splits"]["test"]) * patches_per_tile

    n_train_rgb = len(list((data_root / "train" / "images").glob("*.jpg"))) if (data_root / "train" / "images").exists() else 0
    n_val_rgb = len(list((data_root / "val" / "images").glob("*.jpg"))) if (data_root / "val" / "images").exists() else 0
    n_test_rgb = len(list((data_root / "test" / "images").glob("*.jpg"))) if (data_root / "test" / "images").exists() else 0
    if not (n_train_rgb == exp_train and n_val_rgb == exp_val and n_test_rgb == exp_test):
        raw_dir = resolve_raw_potsdam_dir(project_root, args.raw_dir)
        prepare_cache(config_path=config_path, raw_dir=raw_dir, out_dir=data_root)

    n_train_ndsm = len(list((data_root / "train" / "ndsm").glob("*.npy"))) if (data_root / "train" / "ndsm").exists() else 0
    n_val_ndsm = len(list((data_root / "val" / "ndsm").glob("*.npy"))) if (data_root / "val" / "ndsm").exists() else 0
    n_test_ndsm = len(list((data_root / "test" / "ndsm").glob("*.npy"))) if (data_root / "test" / "ndsm").exists() else 0
    if not (n_train_ndsm == exp_train and n_val_ndsm == exp_val and n_test_ndsm == exp_test):
        prepare_ndsm_cache(config_path=config_path, out_dir=data_root, user_ndsm_dir=args.ndsm_dir)

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    mask_out_dir = out_dir / "Mask_RGB_nDSM_Outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Khởi tạo DataLoaders đa phương thức (RGB 3 kênh + nDSM 1 kênh Chiều cao vật lý toàn cục)
    train_loader, val_loader, test_loader = build_rgb_ndsm_dataloaders(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        ndsm_channels=1,
        ndsm_1ch_mode=args.ndsm_1ch_mode,
    )
    print(
        f"[DATA] Train: {len(train_loader.dataset)} mảnh ({len(cfg['splits']['train'])} tấm) | "
        f"Val: {len(val_loader.dataset)} mảnh ({len(cfg['splits']['val'])} tấm) | "
        f"Test: {len(test_loader.dataset)} mảnh ({len(cfg['splits']['test'])} tấm) | "
        f"Input: 4 kênh (RGB + nDSM[{args.ndsm_1ch_mode}])"
    )

    # 3. Khởi tạo mô hình ConvNeXt V2-Tiny + UPerNet (Early Fusion 4 kênh) & Hàm mất mát
    model = ConvNeXtV2TinyUPerNet(
        in_channels=4,
        pretrained_model_name=args.pretrained_model_name,
        num_classes=6,
        ignore_index=255,
        pretrained=not args.eval_only,
        height_init=args.height_init,
        decoder_hidden_size=args.decoder_hidden_size,
        use_auxiliary_head=use_aux,
        drop_path_rate=args.drop_path_rate,
    ).to(device)
    criterion = CombinedCELossAndDiceLoss(
        num_classes=6,
        ignore_index=255,
        ce_weight=0.5,
        dice_weight=0.5,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(
        f"[MODEL] ConvNeXtV2TinyUPerNet (in_ch={model.in_channels}, height_init={args.height_init}, "
        f"hs={args.decoder_hidden_size}, aux={use_aux}, fp32_grn={model.num_patched_grn}) | "
        f"Tổng tham số: {total_params:.2f}M (Trainable: {trainable_params:.2f}M)"
    )

    best_miou5_ckpt_path = ckpt_dir / "best_miou5.pt"
    best_miou6_ckpt_path = ckpt_dir / "best_miou6.pt"
    best_bld_ckpt_path = ckpt_dir / "best_building_iou.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"

    curves_path = out_dir / "training_curves_convnextv2_tiny_rgb_ndsm.png"
    history_json_path = out_dir / "training_history.json"
    llrd_tag = f", llrd={args.layer_decay}" if args.layer_decay < 1.0 else ""
    model_desc = (
        f"ConvNeXtV2TinyUPerNet ({args.pretrained_model_name}, 4ch RGB+nDSM, "
        f"height_init={args.height_init}, ndsm_mode={args.ndsm_1ch_mode}, "
        f"hs={args.decoder_hidden_size}, aux={use_aux}{llrd_tag})"
    )

    train_peak_vram_allocated_mb = 0.0
    train_peak_vram_reserved_mb = 0.0
    total_train_time_sec = 0.0
    epoch_times_sec: list[float] = []

    # 4. Huấn luyện (mặc định 100 Epochs) nếu không bật --eval_only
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
        best_val_miou5 = 0.0
        best_val_miou6 = 0.0
        best_val_bld_iou = 0.0
        best_val_bld_biou = 0.0
        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mIoU_5cls": [],
            "val_mBIoU_5cls": [],
            "val_building_iou": [],
            "val_building_biou": [],
            "val_mIoU_6cls": [],
            "val_mBIoU_6cls": [],
            "val_mF1_5cls": [],
            "val_mF1_6cls": [],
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
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_miou6 = float(ckpt.get("best_val_miou6", ckpt.get("best_val_miou", 0.0)))
            best_val_miou5 = float(ckpt.get("best_val_miou5", best_val_miou6))
            best_val_bld_iou = float(ckpt.get("best_val_bld_iou", 0.0))
            best_val_bld_biou = float(ckpt.get("best_val_bld_biou", 0.0))
            train_peak_vram_allocated_mb = float(ckpt.get("train_peak_vram_allocated_mb", 0.0))
            train_peak_vram_reserved_mb = float(ckpt.get("train_peak_vram_reserved_mb", 0.0))
            total_train_time_sec = float(ckpt.get("total_train_time_sec", 0.0))
            saved_hist = ckpt.get("history", {})
            for k in history:
                if k in saved_hist:
                    history[k] = list(saved_hist[k])
            if total_train_time_sec == 0.0 and history["epoch_time_sec"]:
                total_train_time_sec = float(sum(history["epoch_time_sec"]))
            print(
                f"=> Tiếp tục từ Epoch {start_epoch}/{args.epochs} "
                f"(Best mIoU5: {best_val_miou5:.2f}% | Best mIoU6: {best_val_miou6:.2f}% | "
                f"Best Bld IoU: {best_val_bld_iou:.2f}% | Đã train: {total_train_time_sec / 60.0:.2f} phút)"
            )
            del ckpt

        val_tracker = SegmentationMetricsAccumulator(num_classes=6, ignore_index=255, boundary_dilation=5)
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
                desc=f"Epoch {epoch:03d}/{args.epochs:03d} [TRAIN ConvNeXtV2 RGB+nDSM]",
                leave=False,
            )
            for step_idx, batch in pbar:
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                lbls = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs, ndsms)
                    raw_loss = criterion(out["logits"], lbls)
                    if "aux_logits" in out and args.aux_loss_weight > 0.0:
                        raw_loss = raw_loss + args.aux_loss_weight * criterion(out["aux_logits"], lbls)
                    loss = raw_loss / args.grad_accum_steps

                scaler.scale(loss).backward()

                if step_idx % args.grad_accum_steps == 0 or step_idx == len(train_loader):
                    if args.max_grad_norm > 0.0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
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
                    ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                    lbls = batch["labels"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                        out = model(imgs, ndsms)
                        v_loss = criterion(out["logits"], lbls)
                    running_val_loss += v_loss.item()
                    val_tracker.update(out["mask_rgb_dsm"], lbls)

            avg_val_loss = running_val_loss / len(val_loader)
            val_metrics = val_tracker.compute()

            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t_ep
            total_train_time_sec += dt

            miou_5 = val_metrics["mIoU_5_foreground_classes"]
            mbiou_5 = val_metrics["mBIoU_5_foreground_classes"]
            miou_6 = val_metrics["mIoU_all_6_classes"]
            mbiou_6 = val_metrics["mBIoU_all_6_classes"]
            bld_iou = val_metrics["building_iou"]
            bld_biou = val_metrics["building_biou"]
            mf1_5 = val_metrics["mF1_5_foreground_classes"]
            mf1_6 = val_metrics["mF1_all_6_classes"]
            oa = val_metrics["overall_accuracy"]

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_mIoU_5cls"].append(miou_5)
            history["val_mBIoU_5cls"].append(mbiou_5)
            history["val_building_iou"].append(bld_iou)
            history["val_building_biou"].append(bld_biou)
            history["val_mIoU_6cls"].append(miou_6)
            history["val_mBIoU_6cls"].append(mbiou_6)
            history["val_mF1_5cls"].append(mf1_5)
            history["val_mF1_6cls"].append(mf1_6)
            history["val_OA"].append(oa)
            history["epoch_time_sec"].append(round(dt, 2))

            if bld_biou > best_val_bld_biou:
                best_val_bld_biou = bld_biou

            stars = []
            if miou_5 > best_val_miou5:
                best_val_miou5 = miou_5
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_miou5": best_val_miou5,
                        "best_val_miou6": miou_6,
                        "metrics": val_metrics,
                    },
                    best_miou5_ckpt_path,
                )
                stars.append("★mIoU5")

            if miou_6 > best_val_miou6:
                best_val_miou6 = miou_6
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_miou6": best_val_miou6,
                        "best_val_miou5": miou_5,
                        "metrics": val_metrics,
                    },
                    best_miou6_ckpt_path,
                )
                stars.append("★mIoU6")

            if bld_iou > best_val_bld_iou:
                best_val_bld_iou = bld_iou
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "best_val_bld_iou": best_val_bld_iou,
                        "best_val_miou5": miou_5,
                        "best_val_miou6": miou_6,
                        "metrics": val_metrics,
                    },
                    best_bld_ckpt_path,
                )
                stars.append("★BldIoU")

            if torch.cuda.is_available():
                cur_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
                cur_res_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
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
                    "best_val_miou5": best_val_miou5,
                    "best_val_miou6": best_val_miou6,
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
                        "model": model_desc,
                        "last_epoch": epoch,
                        "gpu_name": gpu_name,
                        "total_params_m": round(total_params, 2),
                        "trainable_params_m": round(trainable_params, 2),
                        "best_val_miou5": best_val_miou5,
                        "best_val_miou6": best_val_miou6,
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

            star_str = f" [{' '.join(stars)}]" if stars else ""
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} ({dt:.1f}s | Σ={total_train_time_sec / 60.0:.1f}m) | "
                f"Loss: {avg_train_loss:.4f}/{avg_val_loss:.4f} | "
                f"mIoU5: {miou_5:.2f}% (BIoU5: {mbiou_5:.2f}%) | "
                f"BldIoU: {bld_iou:.2f}% (BldBIoU: {bld_biou:.2f}%) | "
                f"mIoU6: {miou_6:.2f}% | OA: {oa:.2f}% | VRAM: {train_peak_vram_allocated_mb:.0f}MB{star_str}"
            )

        epoch_times_sec = list(history["epoch_time_sec"])
        avg_ep_final = total_train_time_sec / max(1, len(epoch_times_sec))
        print(
            f"[TRAIN DONE] Tổng thời gian huấn luyện ({len(epoch_times_sec)} epochs): "
            f"{total_train_time_sec:.1f}s ({total_train_time_sec / 60.0:.2f} phút = "
            f"{total_train_time_sec / 3600.0:.4f} giờ GPU) | TB: {avg_ep_final:.1f}s/epoch | "
            f"Peak VRAM Train: {train_peak_vram_allocated_mb:.2f} MB"
        )

        if plt is not None and history["train_loss"]:
            fig, ax = plt.subplots(1, 2, figsize=(13.8, 4.8))
            ax[0].plot(history["train_loss"], label="Train Loss (Main + Aux)", linewidth=1.8)
            ax[0].plot(history["val_loss"], label="Val Loss (Main)", linewidth=1.8)
            ax[0].set_title("Biểu đồ Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)")
            ax[0].set_xlabel("Epoch")
            ax[0].legend()
            ax[0].grid(True, alpha=0.3)

            if history.get("val_building_iou"):
                ax[1].plot(history["val_building_iou"], label="Val Building IoU (%)", linewidth=1.8)
            if history.get("val_building_biou"):
                ax[1].plot(
                    history["val_building_biou"],
                    label="Val Building BIoU - Viền 5px (%)",
                    linestyle="--",
                    linewidth=1.6,
                )
            ax[1].plot(history["val_mIoU_5cls"], label="Val mIoU 5-cls ISPRS (%)", linewidth=1.8)
            ax[1].plot(history["val_mIoU_6cls"], label="Val mIoU 6-cls (%)", linewidth=1.6)
            ax[1].plot(history["val_mF1_6cls"], label="Val mF1 6-cls (%)", linewidth=1.5)
            ax[1].plot(history["val_OA"], label="Val OA (%)", linewidth=1.5)
            ax[1].set_title("Độ chính xác Validation (ConvNeXt V2-Tiny UPerNet RGB+nDSM Early4ch | 18/6)")
            ax[1].set_xlabel("Epoch")
            ax[1].legend(fontsize=8.0)
            ax[1].grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(curves_path, dpi=200)
            plt.close(fig)

        model.zero_grad(set_to_none=True)
        del optimizer, scheduler, scaler
        imgs = ndsms = lbls = out = raw_loss = loss = v_loss = batch = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Đánh giá định lượng trên tập Test độc lập (14 bình đồ = 2.016 mảnh)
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
            train_peak_vram_allocated_mb == 0.0
            or total_train_time_sec == 0.0
            or not epoch_times_sec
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

    convnext_rgb_res = None
    if args.convnext_rgb_metrics and Path(args.convnext_rgb_metrics).exists():
        with open(args.convnext_rgb_metrics, "r", encoding="utf-8") as f:
            convnext_rgb_res = json.load(f)

    convnext_dsm_res = None
    if args.convnext_dsm_metrics and Path(args.convnext_dsm_metrics).exists():
        with open(args.convnext_dsm_metrics, "r", encoding="utf-8") as f:
            convnext_dsm_res = json.load(f)

    segformer_ndsm_res = None
    if args.segformer_ndsm_metrics and Path(args.segformer_ndsm_metrics).exists():
        with open(args.segformer_ndsm_metrics, "r", encoding="utf-8") as f:
            segformer_ndsm_res = json.load(f)

    def run_test_eval_for_checkpoint(
        ckpt_file: Path,
        target_out_dir: Path,
        tag_label: str,
        metrics_filename: str = "test_metrics_convnextv2_tiny_rgb_ndsm.json",
    ) -> dict:
        ckpt_data = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        ep_num = int(ckpt_data["epoch"])
        model.load_state_dict(ckpt_data["model_state_dict"])
        del ckpt_data
        model.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        print(f"\n[EVAL - {tag_label}] Đã nạp checkpoint {ckpt_file.name} từ Epoch {ep_num}")

        target_mask_dir = target_out_dir / "Mask_RGB_nDSM_Outputs"
        t_comp_dir = target_mask_dir / "visual_comparisons"
        t_stitch_dir = target_mask_dir / "stitched_6000x6000"
        t_comp_dir.mkdir(parents=True, exist_ok=True)
        t_stitch_dir.mkdir(parents=True, exist_ok=True)

        if args.save_patch_masks:
            t_id_dir = target_mask_dir / "class_id_masks"
            t_col_dir = target_mask_dir / "color_rgb_masks"
            t_id_dir.mkdir(parents=True, exist_ok=True)
            t_col_dir.mkdir(parents=True, exist_ok=True)

        tracker = SegmentationMetricsAccumulator(num_classes=6, ignore_index=255, boundary_dilation=5)
        s_buffers: dict[str, dict] = {}
        comp_per_tile: dict[str, int] = {}
        s_count = 0

        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Đánh giá & Ghép cuốn chiếu 14 bình đồ TEST [{tag_label}]"):
                imgs = batch["pixel_values"].to(device, non_blocking=True)
                ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                lbls = batch["labels"]
                names = batch["name"]

                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                    out = model(imgs, ndsms)
                    preds_tensor = out["mask_rgb_dsm"]
                    probs_np = out["probs"].float().cpu().numpy()

                tracker.update(preds_tensor, lbls)
                preds_np = preds_tensor.cpu().numpy().astype(np.uint8)
                lbls_np = lbls.numpy()

                for i in range(len(names)):
                    stem = names[i]
                    pred_id = preds_np[i]

                    if args.save_patch_masks:
                        pred_color = mask_id_to_rgb(pred_id)
                        Image.fromarray(pred_id, mode="L").save(
                            t_id_dir / f"{stem}_mask_id.png", format="PNG", compress_level=6
                        )
                        Image.fromarray(pred_color, mode="RGB").save(
                            t_col_dir / f"{stem}_mask_rgb_ndsm.png", format="PNG", compress_level=6
                        )

                    parts = stem.split("_")
                    tile_id = f"{parts[1]}_{parts[2]}"
                    y0 = int(parts[5][1:])
                    x0 = int(parts[6][1:])

                    if tile_id not in s_buffers:
                        s_buffers[tile_id] = {
                            "prob": np.zeros((6, 6000, 6000), dtype=np.float32),
                            "count": np.zeros((1, 6000, 6000), dtype=np.float32),
                            "seen": 0,
                        }

                    buf = s_buffers[tile_id]
                    buf["prob"][:, y0 : y0 + 512, x0 : x0 + 512] += probs_np[i]
                    buf["count"][:, y0 : y0 + 512, x0 : x0 + 512] += 1.0
                    buf["seen"] += 1

                    tile_comp_cnt = comp_per_tile.get(tile_id, 0)
                    if plt is not None and tile_comp_cnt < 2 and buf["seen"] in {1, 72}:
                        rgb_orig = denormalize_rgb(batch["pixel_values"][i])
                        ndsm_m = visualize_ndsm_channel(batch["ndsm_values"][i], mode=args.ndsm_1ch_mode)
                        gt_color = mask_id_to_rgb(lbls_np[i])
                        pred_color = mask_id_to_rgb(pred_id)

                        fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6))
                        axes[0].imshow(rgb_orig)
                        axes[0].set_title(f"Ảnh trực giao (R,G,B)\n{stem}")
                        axes[0].axis("off")

                        im_ndsm = axes[1].imshow(ndsm_m, cmap="viridis", vmin=0.0, vmax=25.0)
                        axes[1].set_title(f"nDSM Chiều cao vật thể (m)\n(Early 4th ch, {args.ndsm_1ch_mode})")
                        axes[1].axis("off")
                        fig.colorbar(im_ndsm, ax=axes[1], fraction=0.046, pad=0.03)

                        axes[2].imshow(gt_color)
                        axes[2].set_title("Nhãn Ground Truth")
                        axes[2].axis("off")

                        axes[3].imshow(pred_color)
                        axes[3].set_title(f"Dự đoán Mask_RGB_nDSM ({tag_label})\n(ConvNeXt V2-Tiny UPerNet)")
                        axes[3].axis("off")

                        plt.tight_layout()
                        plt.savefig(t_comp_dir / f"compare_{stem}.png", dpi=160)
                        plt.close(fig)
                        comp_per_tile[tile_id] = tile_comp_cnt + 1

                    if buf["seen"] == patches_per_tile:
                        flush_single_tile_stitch_buffer(
                            tile_id=tile_id,
                            buf=buf,
                            stitch_dir=t_stitch_dir,
                            mask_prefix="Mask_RGB_nDSM",
                            save_prob_volume=args.save_prob_volume,
                        )
                        del s_buffers[tile_id]
                        s_count += 1

        for tile_id, buf in list(s_buffers.items()):
            flush_single_tile_stitch_buffer(
                tile_id=tile_id,
                buf=buf,
                stitch_dir=t_stitch_dir,
                mask_prefix="Mask_RGB_nDSM",
                save_prob_volume=args.save_prob_volume,
            )
            del s_buffers[tile_id]
            s_count += 1

        eval_peak_vram_allocated_mb = 0.0
        eval_peak_vram_reserved_mb = 0.0
        if torch.cuda.is_available():
            eval_peak_vram_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            eval_peak_vram_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)

        gc.collect()
        print(
            f"[STITCH - {tag_label}] Đã ghép cuốn chiếu & nén {s_count} bình đồ Test 6000x6000 tại: {t_stitch_dir} | "
            f"Peak VRAM Infer: {eval_peak_vram_allocated_mb:.2f} MB (reserved: {eval_peak_vram_reserved_mb:.2f} MB)"
        )

        res_dict = tracker.compute()
        res_dict["model"] = model_desc
        res_dict["selected_by"] = tag_label
        res_dict["best_epoch"] = ep_num
        res_dict["evaluated_checkpoint"] = str(ckpt_file.name)
        res_dict["evaluated_epoch"] = ep_num

        avg_ep_sec = total_train_time_sec / len(epoch_times_sec) if epoch_times_sec else 0.0
        time_to_best_sec = (
            float(sum(epoch_times_sec[:ep_num]))
            if (ep_num > 0 and len(epoch_times_sec) >= ep_num)
            else total_train_time_sec
        )
        res_dict["efficiency"] = {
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

        metrics_out_path = target_out_dir / metrics_filename
        with open(metrics_out_path, "w", encoding="utf-8") as f:
            json.dump(res_dict, f, indent=2, ensure_ascii=False)
        return res_dict

    primary_res = None
    primary_tag = None
    bld_res = None

    if best_miou5_ckpt_path.exists():
        primary_tag = "BEST_mIoU5"
        primary_res = run_test_eval_for_checkpoint(
            ckpt_file=best_miou5_ckpt_path,
            target_out_dir=out_dir,
            tag_label=primary_tag,
        )
        shutil.copy2(
            out_dir / "test_metrics_convnextv2_tiny_rgb_ndsm.json",
            out_dir / "test_metrics_best_miou5.json",
        )
    elif best_miou6_ckpt_path.exists():
        primary_tag = "BEST_mIoU6"
        primary_res = run_test_eval_for_checkpoint(
            ckpt_file=best_miou6_ckpt_path,
            target_out_dir=out_dir,
            tag_label=primary_tag,
        )
        shutil.copy2(
            out_dir / "test_metrics_convnextv2_tiny_rgb_ndsm.json",
            out_dir / "test_metrics_best_miou6.json",
        )
    else:
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint tốt nhất (best_miou5.pt hoặc best_miou6.pt) tại: {ckpt_dir}"
        )

    if best_bld_ckpt_path.exists():
        bld_eval_dir = out_dir / "eval_best_building_iou"
        bld_res = run_test_eval_for_checkpoint(
            ckpt_file=best_bld_ckpt_path,
            target_out_dir=bld_eval_dir,
            tag_label="BEST_Building_IoU",
        )
        shutil.copy2(
            bld_eval_dir / "test_metrics_convnextv2_tiny_rgb_ndsm.json",
            out_dir / "test_metrics_best_building_iou.json",
        )

    print_test_summary_table(
        primary_res,
        f"KẾT QUẢ TEST (14 BÌNH ĐỒ = 2.016 MẢNH): CONVNEXT V2-TINY UPERNET RGB+nDSM (EARLY 4CH) [{primary_tag} | Epoch {primary_res['best_epoch']}]",
        convnext_rgb_res=convnext_rgb_res,
        convnext_dsm_res=convnext_dsm_res,
        segformer_ndsm_res=segformer_ndsm_res,
    )
    if bld_res is not None:
        print_test_summary_table(
            bld_res,
            f"KẾT QUẢ TEST (14 BÌNH ĐỒ = 2.016 MẢNH): CONVNEXT V2-TINY UPERNET RGB+nDSM (EARLY 4CH) [BEST_Building_IoU | Epoch {bld_res['best_epoch']}]",
            convnext_rgb_res=convnext_rgb_res,
            convnext_dsm_res=convnext_dsm_res,
            segformer_ndsm_res=segformer_ndsm_res,
        )

    print(f"- Thư mục kết quả chính : {out_dir}")
    print(f"- File metrics chính    : {out_dir / 'test_metrics_convnextv2_tiny_rgb_ndsm.json'}")
    if bld_res is not None:
        print(f"- Thư mục Building IoU  : {out_dir / 'eval_best_building_iou'}")


if __name__ == "__main__":
    main()
