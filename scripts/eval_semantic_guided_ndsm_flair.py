"""
Thực nghiệm kiểm chứng Hiệu chỉnh & Khôi phục `nDSM` Dẫn Đường Ngữ Nghĩa
trên tập Test Cross-Domain FLAIR-HUB (1.231 mảnh 512 x 512: D012-2019 & D083-2020, GSD = 20 cm/px).

Tuân thủ 100% PLAN_SEMANTIC_GUIDED_NDSM_REFINEMENT.md:
  - Không rò rỉ GT DTM: mặt nạ phân đoạn đầu vào chỉ lấy từ các mô hình thuần RGB / RGB+DSM
    (`UNet-R34 Chỉ RGB`, `ConvNeXtV2-T RGB+DSM`, `CMX-B2 RGB+DSM`) + đối chiếu `GT Mask (Oracle)`.
  - Đọc `pred_dtm.tif` CHƯA CLIP từ `/home/work2/datct/data/flair_pred_dtm/` và `DSM` gốc từ
    `data/flair_hub_512/test/dsm/*.npy`.
  - Đánh giá đủ 5 phương pháp: M0, M1a, M1b, M2 (Harmonic DTM bảo toàn độ dốc sườn núi!), M3 (Adaptive Hybrid).
  - Đo cả chất lượng thượng nguồn (All-MAE, Building-MAE/Bias, Ground-MAE, r), hạ nguồn Thể tích 3D
    (Global RVE, Bias, Patch MAPE, R², E_abs/GT), phân tách theo 2 tỉnh (`D012` vs `D083`),
    và Kiểm toán rủi ro `False Ground`.
  - Tùy chọn `--save_refined_dir`: lưu kết quả `M3` (hoặc `--save_method`) của mask tốt nhất ra `.npy`
    để sẵn sàng chạy kiểm chứng vòng lặp khép kín (`--eval_only --ndsm_dir ...`).

Cách chạy trên Server (~3–4 phút: GPU infer 3 model + CPU đa luồng):
    python3 scripts/eval_semantic_guided_ndsm_flair.py \
      --exp_root /home/work2/datct/experiments \
      --data_root data/flair_hub_512 \
      --pred_dtm_dir /home/work2/datct/data/flair_pred_dtm \
      --out_dir /home/work2/datct/experiments/flair_semantic_ndsm_refinement
"""

import argparse
import csv
import gc
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.evaluate_flair_volume import _build_flair_model_and_loader, _find_saved_mask_dir
from src.semantic_ndsm_refiner import (
    aggregate_unit_stats,
    audit_false_ground_rate,
    build_safe_ground_mask,
    compute_ndsm_and_volume_unit_stats,
    refine_ndsm_all_methods,
)

# 4 mức chất lượng mặt nạ (3 thực tế thuần RGB / RGB+DSM + 1 Oracle)
FLAIR_MASK_SOURCES: List[Tuple[str, str, str, Optional[str]]] = [
    ("UNet-R34 (Chỉ RGB)", "UNet-R34", "rgb", "flair_unet_r34_rgb_ep100"),
    ("ConvNeXtV2-T (RGB+DSM)", "ConvNeXtV2-T", "dsm", "flair_convnextv2_tiny_rgb_dsm_llrd_ep100"),
    ("CMX-B2 (RGB+DSM)", "CMX-B2", "dsm", "flair_cmx_mit_b2_rgb_dsm_ep100"),
    ("GT Mask (Oracle)", "Oracle", "oracle", None),
]

# Lớp mặt đất bảo thủ FLAIR-12: Impervious(1), Pervious(2), Bare(3), Water(4), Herbaceous(5), Agri(6), Plowed(7)
# Loại trừ: Building(0), Vineyard(8), Deciduous(9), Coniferous(10), Brushwood(11)
FLAIR_GROUND_IDS = (1, 2, 3, 4, 5, 6, 7)
METHOD_ORDER = ("M0", "M1a", "M1b", "M2", "M3")


def locate_flair_pred_dtm(pred_dtm_root: Path, stem: str) -> Optional[Path]:
    """Tự động dò file pred_dtm.tif của 1 mảnh FLAIR trong nhiều bố cục thư mục khác nhau."""
    candidates = [
        pred_dtm_root / "test" / stem / "pred_dtm.tif",
        pred_dtm_root / "test" / "inference" / stem / "pred_dtm.tif",
        pred_dtm_root / stem / "pred_dtm.tif",
        pred_dtm_root / "inference" / stem / "pred_dtm.tif",
        pred_dtm_root / "test" / f"{stem}_pred_dtm.tif",
        pred_dtm_root / f"{stem}_pred_dtm.tif",
        pred_dtm_root / "test" / f"{stem}.tif",
        pred_dtm_root / f"{stem}.tif",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def read_pred_dtm_tif(path: Path) -> np.ndarray:
    try:
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
            nodata = src.nodata
        if nodata is not None and np.isfinite(nodata):
            arr = np.where(np.isclose(arr, float(nodata), atol=1e-3), np.nan, arr)
    except ImportError:
        try:
            import tifffile

            arr = tifffile.imread(str(path)).astype(np.float32)
        except ImportError:
            arr = np.array(Image.open(path), dtype=np.float32)

    invalid = ~np.isfinite(arr) | (arr < -500.0) | (arr > 6000.0)
    if np.any(invalid):
        valid_vals = arr[~invalid]
        fill = float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0
        arr = arr.copy()
        arr[invalid] = fill
    return arr.astype(np.float32)


def infer_all_test_masks(
    arch: str,
    inp_key: str,
    exp_dir: Path,
    data_root: Path,
    stems: List[str],
    ckpt_name: str,
    batch_size: int,
    num_workers: int,
) -> Dict[str, np.ndarray]:
    """Lấy toàn bộ 1.231 mặt nạ dự đoán (uint8) từ đĩa (nếu có sẵn) hoặc forward 1 lượt trên GPU."""
    saved_dir = _find_saved_mask_dir(exp_dir, len(stems))
    if saved_dir is not None:
        return {
            s: np.array(Image.open(saved_dir / f"{s}_mask_id.png").convert("L"), dtype=np.uint8)
            for s in stems
        }

    import torch
    from tqdm.auto import tqdm

    ckpt_path = exp_dir / "checkpoints" / f"{ckpt_name}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loader, modality = _build_flair_model_and_loader(
        arch=arch,
        inp_key=inp_key,
        data_root=data_root,
        pred_ndsm_dir=None,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    del ckpt
    model = model.to(device).eval()

    pred_masks: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Infer {arch} ({inp_key})", leave=False):
            imgs = batch["pixel_values"].to(device, non_blocking=True)
            names = batch["name"]
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                if modality == "rgb":
                    out = model(imgs)
                else:
                    dsms = batch["dsm_values"].to(device, non_blocking=True)
                    out = model(imgs, dsms)
                preds = out["mask_rgb"].cpu().numpy().astype(np.uint8)
            for i, s in enumerate(names):
                pred_masks[s] = preds[i]

    del model, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pred_masks


def save_flair_visual(
    stem: str,
    dsm: np.ndarray,
    gt_ndsm: np.ndarray,
    ndsms: Dict[str, np.ndarray],
    mask_name: str,
    out_path: Path,
) -> None:
    if plt is None:
        return
    panels = [
        ("DSM gốc (m — núi dốc)", dsm, "terrain", float(np.percentile(dsm, 2)), float(np.percentile(dsm, 98))),
        ("GT nDSM IGN (m)", gt_ndsm, "viridis", 0, 22),
        ("M0: DSM2DTM Zero-Shot", ndsms["M0"], "viridis", 0, 22),
        ("M1b: Residual Smooth", ndsms["M1b"], "viridis", 0, 22),
        ("M2: Ground Harmonic", ndsms["M2"], "viridis", 0, 22),
        ("M3: Adaptive Hybrid", ndsms["M3"], "viridis", 0, 22),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 10.2))
    for ax, (title, img, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle(f"FLAIR-HUB Patch {stem} | Semantic-Guided nDSM Refinement ({mask_name})", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_markdown_report(
    rows: List[dict],
    domain_rows: List[dict],
    risk_rows: List[dict],
    diag_summary: Dict[str, dict],
) -> str:
    lines: List[str] = []
    lines.append("# Báo Cáo Kiểm Chứng: Hiệu Chỉnh `nDSM` Dẫn Đường Ngữ Nghĩa (`Semantic-Guided nDSM Refinement`) — FLAIR-HUB Cross-Domain (1.231 Mảnh Test)")
    lines.append("")
    lines.append("- **Nguyên tắc không rò rỉ GT:** Mặt nạ đầu vào lấy từ các mô hình thuần `RGB` / `RGB+DSM` (`UNet RGB`, `ConvNeXtV2 RGB+DSM`, `CMX RGB+DSM`), đối chiếu song hành với `GT Mask (Oracle)`.")
    lines.append("- **Đầu vào:** `DSM` gốc (`512×512`, `20 cm/px`) + `pred_dtm.tif` chưa clip từ `DSM2DTM` zero-shot. Tập `Ground = {Impervious, Pervious, Bare soil, Water, Herbaceous, Agricultural, Plowed}`, `erode = 2 px (40 cm)`, lọc ngoại lai cục bộ `> +2.5 m`.")
    lines.append("")

    # Bảng 1: Kiểm toán rủi ro False Ground + Chẩn đoán M3
    lines.append("## 1. Kiểm Toán Rủi Ro Phân Đoạn Sai (`False Ground %`) & Tham Số Tự Chẩn Đoán Của `M3`")
    lines.append("")
    lines.append("| Nguồn mặt nạ | `False Ground` gốc | Sau `Erode 2px` | Sau lọc ngoại lai | TB `r_med` (m) | TB `σ_MAD` (m) | TB trọng số `α` (M3→M1b) | Fallback (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for rr in risk_rows:
        m_name = rr["mask_source"]
        ds = diag_summary.get(m_name, {})
        lines.append(
            f"| {m_name} | {rr['raw_false_ground_pct']:.2f}% | {rr['safe_false_ground_pct']:.2f}% | "
            f"**{rr['clean_false_ground_pct']:.2f}%** | {ds.get('mean_r_med_m', 0.0):+.3f} | "
            f"{ds.get('mean_sigma_mad_m', 0.0):.3f} | **{ds.get('mean_alpha_m3', 0.0):.3f}** | "
            f"{ds.get('fallback_pct', 0.0):.1f}% |"
        )
    lines.append("")

    # Bảng 2: Chất lượng thượng nguồn nDSM
    lines.append("## 2. Chất Lượng Thượng Nguồn `nDSM` Sau Hiệu Chỉnh (So Với `GT nDSM IGN` — 1.231 Mảnh Test)")
    lines.append("")
    lines.append("| Nguồn mặt nạ | Phương pháp | **All MAE (m)** | All RMSE (m) | All Bias (m) | **Pearson r** | **Bld MAE (m)** | Bld RMSE (m) | **Bld Bias (m)** | Gnd MAE (m) | Win-Rate (Bld) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        wr = f"{r['bld_mae_win_rate_pct']:.1f}%" if r["bld_mae_win_rate_pct"] is not None else "—"
        lines.append(
            f"| {r['mask_source']} | **{r['method']}** | **{r['all_mae_m']:.4f}** | {r['all_rmse_m']:.4f} | "
            f"{r['all_bias_m']:+.4f} | **{r['pearson_r']:.4f}** | **{r['bld_mae_m']:.4f}** | {r['bld_rmse_m']:.4f} | "
            f"**{r['bld_bias_m']:+.4f}** | {r['gnd_mae_m']:.4f} | {wr} |"
        )
    lines.append("")

    # Bảng 3: Chất lượng hạ nguồn Thể tích 3D End-to-End
    lines.append("## 3. Tác Động Lên Thể Tích 3D Tòa Nhà End-to-End (`Pred Mask × Refined nDSM`)")
    lines.append("")
    lines.append("| Nguồn mặt nạ | Phương pháp | **Global RVE** | **Global Bias** | Patch MAPE | Patch $R^2$ | **E_abs / GT** | Share Height-TP |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        lines.append(
            f"| {r['mask_source']} | **{r['method']}** | **{r['vol_global_rve_pct']:.2f}%** | "
            f"**{r['vol_global_bias_pct']:+.2f}%** | {r['vol_unit_mape_pct']:.2f}% | **{r['vol_r2']:.4f}** | "
            f"**{r['vol_e_abs_pct']:.2f}%** | {r['vol_share_h_tp_pct']:.1f}% |"
        )
    lines.append("")

    # Bảng 4: Phân tách theo 2 tỉnh Test Cross-Domain (D012 vs D083)
    if domain_rows:
        lines.append("## 4. Phân Tách Kết Quả Theo Từng Tỉnh Cross-Domain (`D012-2019` vs `D083-2020`)")
        lines.append("")
        lines.append("| Tỉnh | Nguồn mặt nạ | Phương pháp | All MAE (m) | Pearson r | Bld MAE (m) | Bld Bias (m) | Vol Bias (%) | Vol E_abs (%) | Vol $R^2$ |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in domain_rows:
            lines.append(
                f"| {r['domain']} | {r['mask_source']} | **{r['method']}** | {r['all_mae_m']:.3f} | "
                f"{r['pearson_r']:.4f} | {r['bld_mae_m']:.3f} | {r['bld_bias_m']:+.3f} | "
                f"{r['vol_global_bias_pct']:+.2f}% | {r['vol_e_abs_pct']:.2f}% | {r['vol_r2']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm chứng Semantic-Guided nDSM Refinement trên 1.231 mảnh Test FLAIR-HUB.")
    parser.add_argument("--exp_root", type=str, default="/home/work2/datct/experiments")
    parser.add_argument("--data_root", type=str, default="data/flair_hub_512")
    parser.add_argument("--pred_dtm_dir", type=str, default="/home/work2/datct/data/flair_pred_dtm")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--ckpt", type=str, choices=["best_miou12", "best_building_iou"], default="best_miou12")
    parser.add_argument("--gsd", type=float, default=0.20)
    parser.add_argument("--erode_radius", type=int, default=2)
    parser.add_argument("--m1b_grid_px", type=int, default=64)
    parser.add_argument("--m2_downsample", type=int, default=2)
    parser.add_argument("--tau_sigma", type=float, default=1.0)
    parser.add_argument("--outlier_thresh", type=float, default=2.5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument(
        "--save_refined_dir",
        type=str,
        default=None,
        help="Tùy chọn: lưu nDSM sau hiệu chỉnh (M3 từ CMX-B2 RGB+DSM) ra <dir>/test/ndsm/<stem>.npy",
    )
    parser.add_argument("--save_method", type=str, choices=list(METHOD_ORDER), default="M3")
    args = parser.parse_args()

    from tqdm.auto import tqdm

    exp_root = Path(args.exp_root)
    data_root = Path(args.data_root)
    pred_dtm_root = Path(args.pred_dtm_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (exp_root / "flair_semantic_ndsm_refinement")
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    save_ref_dir = (Path(args.save_refined_dir) / "test" / "ndsm") if args.save_refined_dir else None
    if save_ref_dir is not None:
        save_ref_dir.mkdir(parents=True, exist_ok=True)

    pixel_area = args.gsd * args.gsd

    # 1. Nạp trước toàn bộ 1.231 mảnh Test (GT Mask, DSM gốc, GT nDSM, Pred DTM chưa clip)
    gt_mask_dir = data_root / "test" / "masks"
    dsm_dir = data_root / "test" / "dsm"
    gt_ndsm_dir = data_root / "test" / "ndsm"
    all_stems = [p.stem for p in sorted(gt_mask_dir.glob("*.png"))]

    print(f"[PRELOAD] Đang nạp {len(all_stems)} mảnh Test FLAIR-HUB (GT Mask, DSM, GT nDSM, Pred DTM chưa clip)...")
    valid_stems: List[str] = []
    gt_masks: Dict[str, np.ndarray] = {}
    dsms: Dict[str, np.ndarray] = {}
    gt_ndsms: Dict[str, np.ndarray] = {}
    pred_dtms: Dict[str, np.ndarray] = {}
    domains: Dict[str, str] = {}
    missing_dtm = 0

    for stem in tqdm(all_stems, desc="Preload FLAIR"):
        dtm_p = locate_flair_pred_dtm(pred_dtm_root, stem)
        if dtm_p is None:
            missing_dtm += 1
            continue
        gt_masks[stem] = np.array(Image.open(gt_mask_dir / f"{stem}.png").convert("L"), dtype=np.uint8)
        dsms[stem] = np.load(dsm_dir / f"{stem}.npy").astype(np.float32)
        gt_ndsms[stem] = np.maximum(np.load(gt_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0)
        pred_dtms[stem] = read_pred_dtm_tif(dtm_p)
        domains[stem] = stem.split("_")[0]
        valid_stems.append(stem)

    if not valid_stems:
        raise FileNotFoundError(
            f"Không tìm thấy bất kỳ file pred_dtm.tif nào khớp trong {pred_dtm_root}. "
            f"Kiểm tra cấu trúc thư mục --pred_dtm_dir!"
        )
    print(f"[PRELOAD OK] Khớp {len(valid_stems)}/{len(all_stems)} mảnh (thiếu pred_dtm: {missing_dtm}).")

    # Chọn 4 mảnh tiêu biểu có Building >= 8% (2 D012 + 2 D083) để xuất ảnh minh họa
    vis_stems: set = set()
    for dom in ("D012-2019", "D083-2020"):
        picked = 0
        for s in valid_stems:
            if domains[s] == dom and float(np.mean(gt_masks[s] == 0)) >= 0.08:
                vis_stems.add(s)
                picked += 1
                if picked >= 2:
                    break

    summary_rows: List[dict] = []
    domain_rows: List[dict] = []
    risk_rows: List[dict] = []
    diag_summary: Dict[str, dict] = {}

    for mask_label, arch, inp_key, folder in FLAIR_MASK_SOURCES:
        if folder is None:
            pred_masks = gt_masks
        else:
            exp_dir = exp_root / folder
            if not exp_dir.is_dir():
                print(f"[SKIP] Không thấy thư mục: {exp_dir}")
                continue
            print(f"\n[MASK] Đang lấy mặt nạ dự đoán cho {mask_label}...")
            pred_masks = infer_all_test_masks(
                arch=arch,
                inp_key=inp_key,
                exp_dir=exp_dir,
                data_root=data_root,
                stems=valid_stems,
                ckpt_name=args.ckpt,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )

        def _process_one(stem: str):
            gm = gt_masks[stem]
            pm = pred_masks[stem]
            dsm = dsms[stem]
            gn = gt_ndsms[stem]
            pdtm = pred_dtms[stem]
            valid = (gm != 255) & (gm < 12)
            gt_bld = (gm == 0) & valid
            pred_bld = (pm == 0) & valid
            gt_gnd = np.isin(gm, FLAIR_GROUND_IDS) & valid

            # Tính 1 lần duy nhất (safe_g, clean_g) với valid_mask=None (100% Zero-GT Leakage!)
            grounds = build_safe_ground_mask(
                pred_mask=pm,
                ground_class_ids=FLAIR_GROUND_IDS,
                erode_radius=args.erode_radius,
                dsm=dsm,
                gsd_m=args.gsd,
                reject_outliers=True,
                outlier_sigma_m=8.0,
                outlier_thresh_m=args.outlier_thresh,
                valid_mask=None,
            )
            fg = audit_false_ground_rate(
                pred_mask=pm,
                gt_mask=gm,
                ground_class_ids=FLAIR_GROUND_IDS,
                erode_radius=args.erode_radius,
                dsm=dsm,
                gsd_m=args.gsd,
                outlier_thresh_m=args.outlier_thresh,
                precomputed_grounds=grounds,
            )
            ndsms, diag = refine_ndsm_all_methods(
                dsm=dsm,
                pred_dtm=pdtm,
                pred_mask=pm,
                ground_class_ids=FLAIR_GROUND_IDS,
                gsd_m=args.gsd,
                erode_radius=args.erode_radius,
                m1b_grid_px=args.m1b_grid_px,
                m2_work_downsample=args.m2_downsample,
                tau_sigma_m=args.tau_sigma,
                outlier_thresh_m=args.outlier_thresh,
                valid_mask=None,
                precomputed_grounds=grounds,
            )

            recs = {}
            for m_key in METHOD_ORDER:
                r = compute_ndsm_and_volume_unit_stats(
                    pred_ndsm=ndsms[m_key],
                    gt_ndsm=gn,
                    pred_bld=pred_bld,
                    gt_bld=gt_bld,
                    gt_ground=gt_gnd,
                    valid=valid,
                    pixel_area=pixel_area,
                )
                r["domain"] = domains[stem]
                recs[m_key] = r

            if save_ref_dir is not None and mask_label == "CMX-B2 (RGB+DSM)":
                np.save(save_ref_dir / f"{stem}.npy", ndsms[args.save_method].astype(np.float32))

            vis_payload = (stem, ndsms) if (stem in vis_stems and mask_label == "CMX-B2 (RGB+DSM)") else None
            return fg, diag, recs, vis_payload

        with ThreadPoolExecutor(max_workers=max(1, args.cpu_threads)) as pool:
            out_list = list(
                tqdm(
                    pool.map(_process_one, valid_stems),
                    total=len(valid_stems),
                    desc=f"Refine [{mask_label}]",
                )
            )

        # Vẽ 4 ảnh minh họa tuần tự ở main thread (tránh matplotlib không thread-safe)
        for item in out_list:
            if item[3] is not None:
                v_stem, v_ndsms = item[3]
                save_flair_visual(
                    v_stem,
                    dsms[v_stem],
                    gt_ndsms[v_stem],
                    v_ndsms,
                    mask_label,
                    vis_dir / f"refine_flair_{v_stem}_cmx.png",
                )

        fg_list = [x[0] for x in out_list]
        diag_list = [x[1] for x in out_list]
        recs_by_method: Dict[str, List[dict]] = {m: [x[2][m] for x in out_list] for m in METHOD_ORDER}

        risk_rows.append(
            {
                "mask_source": mask_label,
                "raw_false_ground_pct": round(float(np.mean([x["raw_false_ground_pct"] for x in fg_list])), 2),
                "safe_false_ground_pct": round(float(np.mean([x["safe_false_ground_pct"] for x in fg_list])), 2),
                "clean_false_ground_pct": round(float(np.mean([x["clean_false_ground_pct"] for x in fg_list])), 2),
            }
        )
        diag_summary[mask_label] = {
            "mean_r_med_m": round(float(np.mean([x["r_med_m"] for x in diag_list])), 4),
            "mean_sigma_mad_m": round(float(np.mean([x["sigma_mad_m"] for x in diag_list])), 4),
            "mean_alpha_m3": round(float(np.mean([x["alpha_m3"] for x in diag_list])), 4),
            "fallback_pct": round(float(np.mean([x["fallback_triggered"] for x in diag_list])) * 100.0, 2),
        }

        m0_recs = recs_by_method["M0"]
        for m_key in METHOD_ORDER:
            agg = aggregate_unit_stats(
                meta={"mask_source": mask_label, "method": m_key},
                unit_records=recs_by_method[m_key],
                m0_unit_records=None if m_key == "M0" else m0_recs,
                min_vol_for_mape=100.0,
            )
            summary_rows.append(agg)

            for dom in ("D012-2019", "D083-2020"):
                sub = [r for r in recs_by_method[m_key] if r["domain"] == dom]
                sub0 = [r for r in m0_recs if r["domain"] == dom]
                if not sub:
                    continue
                domain_rows.append(
                    aggregate_unit_stats(
                        meta={"domain": dom, "mask_source": mask_label, "method": m_key},
                        unit_records=sub,
                        m0_unit_records=None if m_key == "M0" else sub0,
                        min_vol_for_mape=100.0,
                    )
                )

    md_text = generate_markdown_report(summary_rows, domain_rows, risk_rows, diag_summary)
    md_path = out_dir / "flair_refined_ndsm_report.md"
    csv_path = out_dir / "flair_refined_ndsm_summary.csv"
    dom_csv_path = out_dir / "flair_refined_ndsm_by_domain.csv"
    json_path = out_dir / "flair_refined_ndsm_results.json"

    md_path.write_text(md_text, encoding="utf-8")
    write_csv(summary_rows, csv_path)
    write_csv(domain_rows, dom_csv_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "FLAIR_HUB_1231_Test_Patches",
                "summary": summary_rows,
                "by_domain": domain_rows,
                "risk_audit": risk_rows,
                "diagnostics": diag_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 124)
    print("KẾT QUẢ KIỂM CHỨNG SEMANTIC-GUIDED nDSM REFINEMENT — FLAIR-HUB CROSS-DOMAIN (1.231 MẢNH TEST)")
    print("=" * 124)
    print(
        f"{'Nguồn mặt nạ':<24} | {'M':<3} | {'AllMAE':>6} | {'r':>6} | {'BldMAE':>6} | {'BldBias':>7} | "
        f"{'VolRVE':>6} | {'VolBias':>7} | {'E_abs%':>6} | {'VolR2':>6} | {'Win%':>5}"
    )
    print("-" * 124)
    for r in summary_rows:
        wr = f"{r['bld_mae_win_rate_pct']:4.1f}%" if r["bld_mae_win_rate_pct"] is not None else "    —"
        print(
            f"{r['mask_source']:<24} | {r['method']:<3} | {r['all_mae_m']:6.3f} | {r['pearson_r']:6.4f} | "
            f"{r['bld_mae_m']:6.3f} | {r['bld_bias_m']:+7.3f} | {r['vol_global_rve_pct']:5.2f}% | "
            f"{r['vol_global_bias_pct']:+6.2f}% | {r['vol_e_abs_pct']:5.2f}% | {r['vol_r2']:6.4f} | {wr:>5}"
        )
    print("=" * 124)
    print(f"[DONE] Đã xuất báo cáo tại: {md_path}")


if __name__ == "__main__":
    main()
