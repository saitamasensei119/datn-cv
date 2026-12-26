"""
Thực nghiệm kiểm chứng Hiệu chỉnh & Khôi phục `nDSM` Dẫn Đường Ngữ Nghĩa
trên tập Test 14 bình đồ ISPRS Potsdam (6000 x 6000, GSD = 5 cm/px).

Tuân thủ 100% PLAN_SEMANTIC_GUIDED_NDSM_REFINEMENT.md:
  - Không rò rỉ GT DTM: mặt nạ phân đoạn đầu vào chỉ lấy từ các mô hình thuần RGB / RGB+DSM
    (`UNet-R34 Chỉ RGB`, `ConvNeXtV2-T RGB+DSM`, `CMX-B2 RGB+DSM`) + đối chiếu `GT Mask (Oracle)`.
  - Đọc trực tiếp `pred_dtm.tif` CHƯA CLIP từ `/home/work2/datct/datasets/potsdam_dataset/potsdam_eval_test_dtm`
    và `dsm` gốc từ `rasters/test/dsm` để giữ nguyên dấu độ lệch `r = DSM - pred_dtm`.
  - Đánh giá đủ 5 phương pháp: M0 (DSM2DTM gốc), M1a (Global Median), M1b (Smooth Local Residual),
    M2 (Semantic Ground-Anchored Harmonic DTM), M3 (Ground-Consistency Adaptive Hybrid).
  - Đo cả chất lượng thượng nguồn (All-MAE, Building-MAE/Bias, Ground-MAE, r), hạ nguồn Thể tích 3D
    (Global RVE, Bias, Tile MAPE, R², E_abs/GT, Inst MAPE 534 tòa nhà) và Kiểm toán rủi ro `False Ground`.

Cách chạy trên Server (CPU, RAM < 2 GB, ~3–5 phút):
    python3 scripts/eval_semantic_guided_ndsm_potsdam.py \
      --exp_root /home/work2/datct/experiments \
      --gt_cache_root /home/work2/datct/data/potsdam_512 \
      --dsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/dsm \
      --pred_dtm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam_eval_test_dtm \
      --gt_ndsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/ndsm \
      --out_dir /home/work2/datct/experiments/potsdam_semantic_ndsm_refinement
"""

import argparse
import csv
import json
import sys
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

Image.MAX_IMAGE_PIXELS = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.evaluate_potsdam_volume import (
    DEFAULT_TEST_TILES,
    assemble_tile_from_cache,
    extract_gt_instances,
    find_tile_pred_mask,
    load_tile_ndsm,
    load_tif_2d,
    resolve_stitch_dir,
    tile_id_to_2digit,
    _pad_or_crop_to_shape,
)
from src.semantic_ndsm_refiner import (
    aggregate_unit_stats,
    audit_false_ground_rate,
    build_safe_ground_mask,
    compute_ndsm_and_volume_unit_stats,
    refine_ndsm_all_methods,
)

# 4 mức chất lượng mặt nạ (3 thực tế không dùng GT nDSM + 1 Oracle)
POTSDAM_MASK_SOURCES: List[Tuple[str, Optional[str]]] = [
    ("UNet-R34 (Chỉ RGB)", "unet_r34_rgb_baseline"),
    ("ConvNeXtV2-T (RGB+DSM)", "convnextv2_tiny_upernet_rgb_dsm_ep100"),
    ("CMX-B2 (RGB+DSM)", "cmx_mit_b2_rgb_dsm_ep100"),
    ("GT Mask (Oracle)", None),
]

POTSDAM_GROUND_IDS = (0, 2)  # Impervious (0), LowVeg (2) — loại trừ Building(1), Tree(3), Car(4), Clutter(5)
METHOD_ORDER = ("M0", "M1a", "M1b", "M2", "M3")


def load_tile_dsm_or_dtm(
    tile_id: str,
    root_dir: Path,
    kind: str,
    tile_size: int = 6000,
) -> Optional[np.ndarray]:
    """Đọc DSM gốc hoặc pred_dtm.tif chưa clip (6000x6000 float32)."""
    code = tile_id_to_2digit(tile_id)
    candidates: List[Path] = []
    if kind == "dsm":
        candidates = [
            root_dir / f"dsm_potsdam_{code}.tif",
            root_dir / f"dsm_potsdam_{tile_id}.tif",
            root_dir / "test" / "dsm" / f"dsm_potsdam_{code}.tif",
            root_dir / "dsm" / f"dsm_potsdam_{code}.tif",
        ]
    else:
        candidates = [
            root_dir / f"dsm_potsdam_{code}" / "pred_dtm.tif",
            root_dir / f"dsm_potsdam_{tile_id}" / "pred_dtm.tif",
            root_dir / "inference" / f"dsm_potsdam_{code}" / "pred_dtm.tif",
            root_dir / f"dsm_potsdam_{code}_pred_dtm.tif",
            root_dir / f"dtm_potsdam_{code}.tif",
        ]

    for p in candidates:
        if p.is_file():
            arr = _pad_or_crop_to_shape(load_tif_2d(p), tile_size, tile_size)
            # Xử lý điểm khuyết hiếm bằng trung vị hợp lệ (giữ nguyên cao độ tuyệt đối, KHÔNG clip về 0!)
            invalid = ~np.isfinite(arr) | (arr < -500.0) | (arr > 6000.0)
            if np.any(invalid):
                valid_vals = arr[~invalid]
                fill = float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0
                arr = arr.copy()
                arr[invalid] = fill
            return arr.astype(np.float32)
    return None


def compute_instance_apes(
    pred_bld: np.ndarray,
    eval_ndsm: np.ndarray,
    inst_labels: Optional[np.ndarray],
    gt_instances: List[dict],
    pixel_area: float,
) -> List[float]:
    if inst_labels is None or not gt_instances:
        return []
    vol_map = np.where(pred_bld, eval_ndsm, 0.0).astype(np.float64)
    pred_h_sums = np.bincount(
        inst_labels.ravel(),
        weights=vol_map.ravel(),
        minlength=int(inst_labels.max()) + 1,
    )
    apes: List[float] = []
    for inst in gt_instances:
        v_p = float(pred_h_sums[inst["comp_id"]] * pixel_area)
        v_g = inst["v_gt_m3"]
        apes.append(abs(v_p - v_g) / max(v_g, 1e-6) * 100.0)
    return apes


def save_tile_visual(
    tile_id: str,
    dsm: np.ndarray,
    gt_ndsm: np.ndarray,
    ndsms: Dict[str, np.ndarray],
    mask_name: str,
    out_path: Path,
) -> None:
    if plt is None:
        return
    # Hạ mẫu 6x (1000x1000) cho hình vẽ nhẹ & sắc nét
    step = 6
    panels = [
        ("GT nDSM (Chuẩn, m)", gt_ndsm[::step, ::step], "viridis", 0, 25),
        ("M0: DSM2DTM gốc", ndsms["M0"][::step, ::step], "viridis", 0, 25),
        ("M1b: Residual Smooth", ndsms["M1b"][::step, ::step], "viridis", 0, 25),
        ("M2: Ground Harmonic", ndsms["M2"][::step, ::step], "viridis", 0, 25),
        ("M3: Adaptive Hybrid", ndsms["M3"][::step, ::step], "viridis", 0, 25),
        ("ΔSai số (|M3−GT| − |M0−GT|)\nXanh = M3 tốt hơn", (np.abs(ndsms["M3"] - gt_ndsm) - np.abs(ndsms["M0"] - gt_ndsm))[::step, ::step], "RdBu_r", -2.0, 2.0),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.5))
    for ax, (title, img, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle(f"ISPRS Potsdam Tile {tile_id} | Semantic-Guided nDSM Refinement ({mask_name})", fontsize=13.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def generate_markdown_report(
    rows: List[dict],
    risk_rows: List[dict],
    diag_summary: Dict[str, dict],
) -> str:
    lines: List[str] = []
    lines.append("# Báo Cáo Kiểm Chứng: Hiệu Chỉnh `nDSM` Dẫn Đường Ngữ Nghĩa (`Semantic-Guided nDSM Refinement`) — ISPRS Potsdam (14 Bình Đồ Test)")
    lines.append("")
    lines.append("- **Nguyên tắc không rò rỉ GT:** Các cấu hình thực tế dùng mặt nạ từ mô hình thuần `RGB` / `RGB+DSM` (không dùng `GT nDSM`), đối chiếu song hành với `GT Mask (Oracle)` để đo chính xác rủi ro phân đoạn sai.")
    lines.append("- **Đầu vào:** `DSM` gốc + `pred_dtm.tif` chưa clip từ `DSM2DTM`. Tập `Ground = {Impervious, LowVeg}`, `erode = 5 px (25 cm)`, lọc ngoại lai cục bộ `> +2.5 m`.")
    lines.append("")

    # Bảng 1: Kiểm toán rủi ro False Ground + Chẩn đoán M3 alpha
    lines.append("## 1. Kiểm Toán Rủi Ro Phân Đoạn Sai (`False Ground %`) & Tham Số Tự Chẩn Đoán Của `M3`")
    lines.append("")
    lines.append("| Nguồn mặt nạ | `False Ground` gốc | Sau `Erode 5px` | Sau lọc ngoại lai | TB `r_med` (m) | TB `σ_MAD` (m) | TB trọng số `α` (M3→M1b) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for rr in risk_rows:
        m_name = rr["mask_source"]
        ds = diag_summary.get(m_name, {})
        lines.append(
            f"| {m_name} | {rr['raw_false_ground_pct']:.2f}% | {rr['safe_false_ground_pct']:.2f}% | "
            f"**{rr['clean_false_ground_pct']:.2f}%** | {ds.get('mean_r_med_m', 0.0):+.3f} | "
            f"{ds.get('mean_sigma_mad_m', 0.0):.3f} | {ds.get('mean_alpha_m3', 0.0):.3f} |"
        )
    lines.append("")

    # Bảng 2: Chất lượng thượng nguồn nDSM (All / Building / Ground)
    lines.append("## 2. Chất Lượng Thượng Nguồn `nDSM` Sau Hiệu Chỉnh (So Với `GT nDSM` — 14 Bình Đồ)")
    lines.append("")
    lines.append("| Nguồn mặt nạ | Phương pháp | **All MAE (m)** | All RMSE (m) | All Bias (m) | Pearson r | **Bld MAE (m)** | Bld RMSE (m) | **Bld Bias (m)** | Gnd MAE (m) | Win-Rate (Bld) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        wr = f"{r['bld_mae_win_rate_pct']:.1f}%" if r["bld_mae_win_rate_pct"] is not None else "—"
        lines.append(
            f"| {r['mask_source']} | **{r['method']}** | **{r['all_mae_m']:.4f}** | {r['all_rmse_m']:.4f} | "
            f"{r['all_bias_m']:+.4f} | {r['pearson_r']:.4f} | **{r['bld_mae_m']:.4f}** | {r['bld_rmse_m']:.4f} | "
            f"**{r['bld_bias_m']:+.4f}** | {r['gnd_mae_m']:.4f} | {wr} |"
        )
    lines.append("")

    # Bảng 3: Chất lượng hạ nguồn Thể tích 3D End-to-End
    lines.append("## 3. Tác Động Lên Thể Tích 3D Tòa Nhà End-to-End (`Pred Mask × Refined nDSM`)")
    lines.append("")
    lines.append("| Nguồn mặt nạ | Phương pháp | **Global RVE** | **Global Bias** | Tile MAPE | Tile $R^2$ | **E_abs / GT** | Share Height-TP | **Inst MAPE (534 nhà)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        inst_s = f"{r['inst_mape_pct']:.2f}%" if r.get("inst_mape_pct") is not None else "—"
        lines.append(
            f"| {r['mask_source']} | **{r['method']}** | **{r['vol_global_rve_pct']:.2f}%** | "
            f"**{r['vol_global_bias_pct']:+.2f}%** | {r['vol_unit_mape_pct']:.2f}% | {r['vol_r2']:.4f} | "
            f"**{r['vol_e_abs_pct']:.2f}%** | {r['vol_share_h_tp_pct']:.1f}% | **{inst_s}** |"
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
    parser = argparse.ArgumentParser(description="Kiểm chứng Semantic-Guided nDSM Refinement trên 14 bình đồ Test Potsdam.")
    parser.add_argument("--exp_root", type=str, default="/home/work2/datct/experiments")
    parser.add_argument("--gt_cache_root", type=str, default="/home/work2/datct/data/potsdam_512")
    parser.add_argument("--dsm_dir", type=str, default="/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/dsm")
    parser.add_argument("--pred_dtm_dir", type=str, default="/home/work2/datct/datasets/potsdam_dataset/potsdam_eval_test_dtm")
    parser.add_argument("--gt_ndsm_dir", type=str, default="/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/ndsm")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--tiles", nargs="+", default=DEFAULT_TEST_TILES)
    parser.add_argument("--gsd", type=float, default=0.05)
    parser.add_argument("--erode_radius", type=int, default=5)
    parser.add_argument("--m1b_grid_px", type=int, default=256)
    parser.add_argument("--m2_downsample", type=int, default=8)
    parser.add_argument("--tau_sigma", type=float, default=1.0)
    parser.add_argument("--outlier_thresh", type=float, default=2.5)
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    gt_cache_root = Path(args.gt_cache_root)
    dsm_dir = Path(args.dsm_dir)
    pred_dtm_dir = Path(args.pred_dtm_dir)
    gt_ndsm_dir = Path(args.gt_ndsm_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (exp_root / "potsdam_semantic_ndsm_refinement")
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    pixel_area = args.gsd * args.gsd

    # Tìm thư mục stitched_6000x6000 cho từng mask source
    active_sources: List[Tuple[str, Optional[Path]]] = []
    for label, folder in POTSDAM_MASK_SOURCES:
        if folder is None:
            active_sources.append((label, None))
            continue
        sdir = resolve_stitch_dir(exp_root / folder)
        if sdir is None:
            print(f"[SKIP] Không tìm thấy stitched_6000x6000 cho {label} ({folder})")
            continue
        active_sources.append((label, sdir))

    unit_acc: Dict[Tuple[str, str], List[dict]] = {}
    inst_ape_acc: Dict[Tuple[str, str], List[float]] = {}
    risk_acc: Dict[str, List[dict]] = {lbl: [] for lbl, _ in active_sources}
    diag_acc: Dict[str, List[dict]] = {lbl: [] for lbl, _ in active_sources}

    vis_tiles = set(args.tiles[:2])

    for t_idx, tile_id in enumerate(args.tiles, 1):
        gt_mask = assemble_tile_from_cache(gt_cache_root / "test" / "masks", tile_id, kind="mask")
        dsm = load_tile_dsm_or_dtm(tile_id, dsm_dir, kind="dsm")
        pred_dtm = load_tile_dsm_or_dtm(tile_id, pred_dtm_dir, kind="dtm")
        gt_ndsm = load_tile_ndsm(tile_id, gt_ndsm_dir, gt_cache_root)

        if any(x is None for x in (gt_mask, dsm, pred_dtm, gt_ndsm)):
            print(
                f"[WARN] Thiếu dữ liệu cho tile {tile_id}: "
                f"gt_mask={gt_mask is not None}, dsm={dsm is not None}, "
                f"pred_dtm={pred_dtm is not None}, gt_ndsm={gt_ndsm is not None}"
            )
            continue

        valid = gt_mask != 255
        gt_bld = (gt_mask == 1) & valid
        gt_gnd = np.isin(gt_mask, POTSDAM_GROUND_IDS) & valid
        inst_labels, gt_instances = extract_gt_instances(gt_bld, gt_ndsm, pixel_area=pixel_area, min_area_m2=15.0)

        print(f"[{t_idx:02d}/{len(args.tiles):02d}] Bình đồ {tile_id} | {len(gt_instances)} tòa nhà >=15m²")

        for mask_label, sdir in active_sources:
            if sdir is None:
                pred_mask = gt_mask
            else:
                mp = find_tile_pred_mask(sdir, tile_id)
                if mp is None:
                    continue
                pred_mask = _pad_or_crop_to_shape(np.array(Image.open(mp).convert("L"), dtype=np.uint8), gt_mask.shape[0], gt_mask.shape[1])

            pred_bld = (pred_mask == 1) & valid

            # Tính 1 lần duy nhất (safe_g, clean_g) với valid_mask=None (100% Zero-GT Leakage!)
            grounds = build_safe_ground_mask(
                pred_mask=pred_mask,
                ground_class_ids=POTSDAM_GROUND_IDS,
                erode_radius=args.erode_radius,
                dsm=dsm,
                gsd_m=args.gsd,
                reject_outliers=True,
                outlier_sigma_m=8.0,
                outlier_thresh_m=args.outlier_thresh,
                valid_mask=None,
            )

            # Kiểm toán rủi ro False Ground
            fg = audit_false_ground_rate(
                pred_mask=pred_mask,
                gt_mask=gt_mask,
                ground_class_ids=POTSDAM_GROUND_IDS,
                erode_radius=args.erode_radius,
                dsm=dsm,
                gsd_m=args.gsd,
                outlier_thresh_m=args.outlier_thresh,
                precomputed_grounds=grounds,
            )
            risk_acc[mask_label].append(fg)

            # Chạy cả 5 phương pháp M0, M1a, M1b, M2, M3 (valid_mask=None: không dùng bất kỳ thông tin GT nào)
            ndsms, diag = refine_ndsm_all_methods(
                dsm=dsm,
                pred_dtm=pred_dtm,
                pred_mask=pred_mask,
                ground_class_ids=POTSDAM_GROUND_IDS,
                gsd_m=args.gsd,
                erode_radius=args.erode_radius,
                m1b_grid_px=args.m1b_grid_px,
                m2_work_downsample=args.m2_downsample,
                tau_sigma_m=args.tau_sigma,
                outlier_thresh_m=args.outlier_thresh,
                valid_mask=None,
                precomputed_grounds=grounds,
            )
            diag_acc[mask_label].append(diag)

            for m_key in METHOD_ORDER:
                rec = compute_ndsm_and_volume_unit_stats(
                    pred_ndsm=ndsms[m_key],
                    gt_ndsm=gt_ndsm,
                    pred_bld=pred_bld,
                    gt_bld=gt_bld,
                    gt_ground=gt_gnd,
                    valid=valid,
                    pixel_area=pixel_area,
                )
                unit_acc.setdefault((mask_label, m_key), []).append(rec)
                inst_apes = compute_instance_apes(pred_bld, ndsms[m_key], inst_labels, gt_instances, pixel_area)
                inst_ape_acc.setdefault((mask_label, m_key), []).extend(inst_apes)

            if tile_id in vis_tiles and mask_label in ("CMX-B2 (RGB+DSM)", "ConvNeXtV2-T (RGB+DSM)"):
                slug = mask_label.split()[0].lower().replace("-", "_")
                save_tile_visual(tile_id, dsm, gt_ndsm, ndsms, mask_label, vis_dir / f"refine_tile_{tile_id}_{slug}.png")

    # Tổng hợp bảng kết quả
    summary_rows: List[dict] = []
    for mask_label, _ in active_sources:
        m0_recs = unit_acc.get((mask_label, "M0"))
        if not m0_recs:
            continue
        for m_key in METHOD_ORDER:
            recs = unit_acc.get((mask_label, m_key))
            if not recs:
                continue
            agg = aggregate_unit_stats(
                meta={"mask_source": mask_label, "method": m_key},
                unit_records=recs,
                m0_unit_records=None if m_key == "M0" else m0_recs,
                min_vol_for_mape=100.0,
            )
            apes = inst_ape_acc.get((mask_label, m_key), [])
            agg["inst_mape_pct"] = round(float(np.mean(apes)), 2) if apes else None
            summary_rows.append(agg)

    risk_rows: List[dict] = []
    diag_summary: Dict[str, dict] = {}
    for mask_label, _ in active_sources:
        rl = risk_acc.get(mask_label, [])
        dl = diag_acc.get(mask_label, [])
        if rl:
            risk_rows.append(
                {
                    "mask_source": mask_label,
                    "raw_false_ground_pct": round(float(np.mean([x["raw_false_ground_pct"] for x in rl])), 2),
                    "safe_false_ground_pct": round(float(np.mean([x["safe_false_ground_pct"] for x in rl])), 2),
                    "clean_false_ground_pct": round(float(np.mean([x["clean_false_ground_pct"] for x in rl])), 2),
                }
            )
        if dl:
            diag_summary[mask_label] = {
                "mean_r_med_m": round(float(np.mean([x["r_med_m"] for x in dl])), 4),
                "mean_sigma_mad_m": round(float(np.mean([x["sigma_mad_m"] for x in dl])), 4),
                "mean_alpha_m3": round(float(np.mean([x["alpha_m3"] for x in dl])), 4),
            }

    md_text = generate_markdown_report(summary_rows, risk_rows, diag_summary)
    md_path = out_dir / "potsdam_refined_ndsm_report.md"
    csv_path = out_dir / "potsdam_refined_ndsm_summary.csv"
    json_path = out_dir / "potsdam_refined_ndsm_results.json"

    md_path.write_text(md_text, encoding="utf-8")
    write_csv(summary_rows, csv_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "ISPRS_Potsdam_14_Test_Tiles",
                "summary": summary_rows,
                "risk_audit": risk_rows,
                "diagnostics": diag_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 124)
    print("KẾT QUẢ KIỂM CHỨNG SEMANTIC-GUIDED nDSM REFINEMENT — ISPRS POTSDAM (14 BÌNH ĐỒ TEST)")
    print("=" * 124)
    print(
        f"{'Nguồn mặt nạ':<24} | {'M':<3} | {'AllMAE':>6} | {'BldMAE':>6} | {'BldBias':>7} | "
        f"{'VolRVE':>6} | {'VolBias':>7} | {'E_abs%':>6} | {'InstMAPE':>8} | {'Win%':>5}"
    )
    print("-" * 124)
    for r in summary_rows:
        wr = f"{r['bld_mae_win_rate_pct']:4.1f}%" if r["bld_mae_win_rate_pct"] is not None else "    —"
        im = f"{r['inst_mape_pct']:6.2f}%" if r.get("inst_mape_pct") is not None else "      —"
        print(
            f"{r['mask_source']:<24} | {r['method']:<3} | {r['all_mae_m']:6.4f} | {r['bld_mae_m']:6.4f} | "
            f"{r['bld_bias_m']:+7.4f} | {r['vol_global_rve_pct']:5.2f}% | {r['vol_global_bias_pct']:+6.2f}% | "
            f"{r['vol_e_abs_pct']:5.2f}% | {im:>8} | {wr:>5}"
        )
    print("=" * 124)
    print(f"[DONE] Đã xuất báo cáo tại: {md_path}")


if __name__ == "__main__":
    main()
