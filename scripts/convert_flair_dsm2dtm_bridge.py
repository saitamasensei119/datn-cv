"""
Cầu nối chuyển đổi 2 chiều (.npy <-> .tif) giữa bộ đệm FLAIR-HUB (`data/flair_hub_512/`)
và pipeline DSM2DTM của `hailm` (`tools/infer.py`, `tools/compute_ndsm_from_dtm.py`).

Hai lệnh con (subcommands):
  1. `npy2tif`: Chuyển `data/flair_hub_512/{split}/dsm/<patch_id>.npy`
                -> `<tif_dir>/{split}/<patch_id>.tif` (GeoTIFF 1 band float32, GSD=0.20m, EPSG:2154).
                Nếu truyền thêm `--raw_dir`, sẽ giữ nguyên CRS & Affine transform gốc từ `DEM_ELEV`.

  2. `tif2npy`: Chuyển kết quả dự đoán từ DSM2DTM (`pred_ndsm.tif` hoặc tự tính `max(DSM - pred_dtm, 0)`
                nếu chỉ có `pred_dtm.tif`)
                -> `<out_dir>/{split}/ndsm/<patch_id>.npy` (float32, 512x512)
                tương thích 100% với cờ `--ndsm_dir <out_dir>` của toàn bộ script `train_flair_*_rgb_ndsm.py`.
                Đồng thời tự động tính MAE / RMSE / Bias / P95 / P99 / Pearson r so với GT nDSM
                để trích thẳng số liệu đối chứng vào báo cáo.

Ví dụ chạy đầy đủ trên Server:
  # Bước 1: Xuất DSM .npy -> .tif phẳng 1 band cho DSM2DTM
  python3 scripts/convert_flair_dsm2dtm_bridge.py npy2tif \
      --data_root data/flair_hub_512 \
      --out_dir /tmp/flair_dsm_tif \
      --splits train val test

  # Bước 2: Chạy DSM2DTM trong repo của hailm (lặp cho train / val / test)
  #   python tools/infer.py --from_experiment experiments/potsdam_dtm_pixel_loss_20k \
  #       --input_dir /tmp/flair_dsm_tif/test --output_dir /tmp/flair_pred_dtm/test
  #   (Tùy chọn: chạy thêm tools/compute_ndsm_from_dtm.py hoặc để Bước 3 tự trừ DSM - pred_dtm)

  # Bước 3: Đổi pred_ndsm.tif (hoặc pred_dtm.tif) -> .npy chuẩn FLAIR + tính báo cáo sai số
  python3 scripts/convert_flair_dsm2dtm_bridge.py tif2npy \
      --infer_root /tmp/flair_pred_dtm \
      --data_root data/flair_hub_512 \
      --out_dir data/flair_hub_512_pred_ndsm \
      --splits train val test

  # Bước 4: Huấn luyện / đánh giá FLAIR RGB+nDSM với Predicted nDSM
  #   python3 train_flair_convnextv2_tiny_rgb_ndsm.py \
  #       --data_root data/flair_hub_512 \
  #       --ndsm_dir data/flair_hub_512_pred_ndsm
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm.auto import tqdm


def _require_rasterio():
    try:
        import rasterio
        from rasterio.transform import from_origin
        return rasterio, from_origin
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt `rasterio` để đọc/ghi GeoTIFF (ví dụ: pip install rasterio)."
        ) from exc


DEFAULT_CRS = "EPSG:2154"  # IGN France Lambert-93 (chuẩn FLAIR-HUB)
DEFAULT_GSD_M = 0.20       # 20 cm/pixel
NODATA_SENTINEL = -9000.0  # Đồng bộ với src/data/nodata.py trong repo DSM2DTM


def _find_raw_dem_tif(raw_dir: Optional[Path], patch_id: str) -> Optional[Path]:
    """Tìm file DEM_ELEV gốc trong flair_hub_subset để sao chép chính xác CRS/transform nếu có."""
    if raw_dir is None:
        return None
    parts = patch_id.split("_")
    if len(parts) != 3:
        return None
    dom, zone, rc = parts
    cand = raw_dir / f"{dom}_DEM_ELEV" / zone / f"{dom}_DEM_ELEV_{zone}_{rc}.tif"
    return cand if cand.is_file() else None


def _convert_one_npy_to_tif(
    npy_path: Path,
    out_tif_path: Path,
    raw_dir: Optional[Path],
    gsd: float,
    crs: str,
) -> Tuple[str, bool, str]:
    rasterio, from_origin = _require_rasterio()
    patch_id = npy_path.stem
    arr = np.load(npy_path).astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        return patch_id, False, f"Shape không phải 2D: {arr.shape}"

    h, w = arr.shape
    raw_crs = crs
    raw_transform = from_origin(0.0, float(h) * gsd, gsd, gsd)

    raw_tif = _find_raw_dem_tif(raw_dir, patch_id)
    if raw_tif is not None:
        try:
            with rasterio.open(raw_tif) as src:
                if src.crs is not None:
                    raw_crs = src.crs
                if src.transform is not None:
                    raw_transform = src.transform
        except Exception:
            pass

    # Đảm bảo không còn NaN/Inf trước khi đưa vào DSM2DTM
    invalid = ~np.isfinite(arr) | (arr <= NODATA_SENTINEL)
    if np.any(invalid):
        valid_vals = arr[~invalid]
        fill_val = float(np.median(valid_vals)) if valid_vals.size > 0 else 0.0
        arr = arr.copy()
        arr[invalid] = fill_val

    out_tif_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": raw_crs,
        "transform": raw_transform,
        "nodata": None,
        "compress": "lzw",
    }
    with rasterio.open(out_tif_path, "w", **profile) as dst:
        dst.write(arr, 1)

    return patch_id, True, ""


def run_npy2tif(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    out_root = Path(args.out_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else None

    total_ok = 0
    total_err = 0

    for split in args.splits:
        dsm_dir = data_root / split / "dsm"
        if not dsm_dir.is_dir():
            print(f"[SKIP] Không tìm thấy thư mục: {dsm_dir}")
            continue

        npy_files = sorted(dsm_dir.glob("*.npy"))
        if args.limit is not None and args.limit > 0:
            npy_files = npy_files[: args.limit]

        split_out_dir = out_root / split
        split_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== [npy2tif] {split.upper()}: {len(npy_files)} mảnh -> {split_out_dir} ===")

        tasks = [
            (p, split_out_dir / f"{p.stem}.tif", raw_dir, args.gsd, args.crs)
            for p in npy_files
        ]

        with ThreadPoolExecutor(max_workers=max(1, args.num_threads)) as pool:
            results = list(
                tqdm(
                    pool.map(lambda t: _convert_one_npy_to_tif(*t), tasks),
                    total=len(tasks),
                    desc=f"npy2tif [{split}]",
                )
            )

        for patch_id, ok, msg in results:
            if ok:
                total_ok += 1
            else:
                total_err += 1
                print(f"  [ERR] {patch_id}: {msg}")

    print(f"[DONE npy2tif] Thành công: {total_ok} | Lỗi: {total_err} | Đầu ra: {out_root}")


def _resolve_split_infer_dir(infer_root: Path, split: str, n_splits: int) -> Optional[Path]:
    """Hỗ trợ cả bố cục `<infer_root>/<split>/inference/...`, `<infer_root>/<split>/...`, hoặc trỏ thẳng 1 split."""
    candidates = [
        infer_root / split / "inference",
        infer_root / split,
    ]
    if n_splits == 1:
        candidates.extend([infer_root / "inference", infer_root])
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _locate_pred_tif(split_infer_dir: Path, patch_id: str, prefer_dtm: bool = False) -> Tuple[Optional[Path], str]:
    """
    Tìm file dự đoán cho `patch_id` theo đúng bố cục của `hailm`:
      - `<dir>/<patch_id>/pred_ndsm.tif`  (sau tools/compute_ndsm_from_dtm.py)
      - `<dir>/<patch_id>/pred_dtm.tif`   (sau tools/infer.py)
      - hoặc file phẳng `<dir>/<patch_id>_pred_ndsm.tif` / `<dir>/<patch_id>.tif`
    Trả về `(path, kind)` với `kind in {"ndsm", "dtm", ""}`.
    """
    ndsm_candidates = [
        split_infer_dir / patch_id / "pred_ndsm.tif",
        split_infer_dir / f"{patch_id}_pred_ndsm.tif",
        split_infer_dir / f"{patch_id}_ndsm.tif",
    ]
    dtm_candidates = [
        split_infer_dir / patch_id / "pred_dtm.tif",
        split_infer_dir / f"{patch_id}_pred_dtm.tif",
        split_infer_dir / f"{patch_id}_dtm.tif",
    ]
    flat_fallback = split_infer_dir / f"{patch_id}.tif"

    search_order = (
        [(dtm_candidates, "dtm"), (ndsm_candidates, "ndsm")]
        if prefer_dtm
        else [(ndsm_candidates, "ndsm"), (dtm_candidates, "dtm")]
    )
    for cands, kind in search_order:
        for p in cands:
            if p.is_file():
                return p, kind

    if flat_fallback.is_file():
        return flat_fallback, ("dtm" if prefer_dtm else "ndsm")
    return None, ""


def _read_single_band_tif(tif_path: Path) -> Tuple[np.ndarray, Optional[float]]:
    rasterio, _ = _require_rasterio()
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
    return arr, nodata


def _compute_metrics_from_stats(
    n_px: int,
    sum_abs: float,
    sum_sq: float,
    sum_err: float,
    sum_p: float,
    sum_g: float,
    sum_pp: float,
    sum_gg: float,
    sum_pg: float,
    abs_samples: List[np.ndarray],
) -> Dict[str, float]:
    if n_px == 0:
        return {}
    mae = sum_abs / n_px
    rmse = float(np.sqrt(sum_sq / n_px))
    bias = sum_err / n_px

    mean_p = sum_p / n_px
    mean_g = sum_g / n_px
    cov = (sum_pg / n_px) - mean_p * mean_g
    var_p = max((sum_pp / n_px) - mean_p * mean_p, 1e-12)
    var_g = max((sum_gg / n_px) - mean_g * mean_g, 1e-12)
    corr = float(cov / np.sqrt(var_p * var_g))

    p95 = p99 = float("nan")
    if abs_samples:
        cat = np.concatenate(abs_samples)
        p95 = float(np.percentile(cat, 95))
        p99 = float(np.percentile(cat, 99))

    return {
        "valid_pixels": int(n_px),
        "mae_m": round(float(mae), 4),
        "rmse_m": round(float(rmse), 4),
        "bias_m": round(float(bias), 4),
        "p95_abs_m": round(p95, 4),
        "p99_abs_m": round(p99, 4),
        "pearson_r": round(corr, 4),
    }


def run_tif2npy(args: argparse.Namespace) -> None:
    infer_root = Path(args.infer_root)
    data_root = Path(args.data_root)
    out_root = Path(args.out_dir)

    report: Dict = {
        "infer_root": str(infer_root),
        "data_root": str(data_root),
        "out_dir": str(out_root),
        "clip_negative_to_zero": not args.no_clip,
        "splits": {},
    }

    total_ok = 0
    total_missing = 0

    for split in args.splits:
        split_infer_dir = _resolve_split_infer_dir(infer_root, split, len(args.splits))
        dsm_dir = data_root / split / "dsm"
        gt_ndsm_dir = data_root / split / "ndsm"

        if split_infer_dir is None:
            print(f"[SKIP] Không tìm thấy thư mục kết quả DSM2DTM cho split '{split}' trong {infer_root}")
            continue
        if not dsm_dir.is_dir():
            print(f"[SKIP] Không tìm thấy thư mục DSM cache: {dsm_dir}")
            continue

        patch_ids = [p.stem for p in sorted(dsm_dir.glob("*.npy"))]
        out_ndsm_dir = out_root / split / "ndsm"
        out_ndsm_dir.mkdir(parents=True, exist_ok=True)

        print(f"=== [tif2npy] {split.upper()}: đọc từ {split_infer_dir} -> {out_ndsm_dir} ===")

        split_ok = 0
        split_missing = 0
        from_ndsm_cnt = 0
        from_dtm_cnt = 0
        total_invalid_px = 0

        # Tích lũy thống kê sai số (so với GT nDSM) toàn split và theo từng domain
        def _empty_acc():
            return {
                "n_patches": 0,
                "n_px": 0,
                "sum_abs": 0.0,
                "sum_sq": 0.0,
                "sum_err": 0.0,
                "sum_p": 0.0,
                "sum_g": 0.0,
                "sum_pp": 0.0,
                "sum_gg": 0.0,
                "sum_pg": 0.0,
                "abs_samples": [],
            }

        overall_acc = _empty_acc()
        domain_accs: Dict[str, dict] = {}

        for patch_id in tqdm(patch_ids, desc=f"tif2npy [{split}]"):
            tif_path, kind = _locate_pred_tif(
                split_infer_dir, patch_id, prefer_dtm=args.force_from_dtm
            )
            if tif_path is None:
                split_missing += 1
                continue

            pred_arr, tif_nodata = _read_single_band_tif(tif_path)
            dsm_gt = np.load(dsm_dir / f"{patch_id}.npy").astype(np.float32)

            # Căn kích thước nếu lệch biên (hiếm gặp)
            if pred_arr.shape != dsm_gt.shape:
                h = min(pred_arr.shape[0], dsm_gt.shape[0])
                w = min(pred_arr.shape[1], dsm_gt.shape[1])
                fixed = np.zeros_like(dsm_gt, dtype=np.float32)
                fixed[:h, :w] = pred_arr[:h, :w]
                pred_arr = fixed

            valid = np.isfinite(pred_arr) & (pred_arr > NODATA_SENTINEL)
            if tif_nodata is not None and np.isfinite(tif_nodata):
                valid &= ~np.isclose(pred_arr, float(tif_nodata), atol=1e-3)

            n_inv = int(np.count_nonzero(~valid))
            total_invalid_px += n_inv

            if kind == "dtm":
                from_dtm_cnt += 1
                pred_ndsm = np.zeros_like(dsm_gt, dtype=np.float32)
                pred_ndsm[valid] = dsm_gt[valid] - pred_arr[valid]
            else:
                from_ndsm_cnt += 1
                pred_ndsm = np.zeros_like(dsm_gt, dtype=np.float32)
                pred_ndsm[valid] = pred_arr[valid]

            if not args.no_clip:
                pred_ndsm = np.maximum(pred_ndsm, 0.0)

            np.save(out_ndsm_dir / f"{patch_id}.npy", pred_ndsm.astype(np.float32))
            split_ok += 1

            # Đối chiếu sai số với GT nDSM nếu có
            gt_path = gt_ndsm_dir / f"{patch_id}.npy"
            if gt_path.is_file():
                gt_ndsm = np.load(gt_path).astype(np.float32)
                eval_valid = valid & np.isfinite(gt_ndsm)
                if np.any(eval_valid):
                    p_v = pred_ndsm[eval_valid].astype(np.float64)
                    g_v = gt_ndsm[eval_valid].astype(np.float64)
                    err = p_v - g_v
                    abs_err = np.abs(err)
                    # Subsample 4096 px/patch để ước lượng P95/P99 chính xác mà tốn rất ít RAM
                    step = max(1, abs_err.size // 4096)
                    abs_sub = abs_err[::step].astype(np.float32)

                    dom = patch_id.split("_")[0]
                    if dom not in domain_accs:
                        domain_accs[dom] = _empty_acc()

                    for acc in (overall_acc, domain_accs[dom]):
                        acc["n_patches"] += 1
                        acc["n_px"] += int(p_v.size)
                        acc["sum_abs"] += float(abs_err.sum())
                        acc["sum_sq"] += float((err * err).sum())
                        acc["sum_err"] += float(err.sum())
                        acc["sum_p"] += float(p_v.sum())
                        acc["sum_g"] += float(g_v.sum())
                        acc["sum_pp"] += float((p_v * p_v).sum())
                        acc["sum_gg"] += float((g_v * g_v).sum())
                        acc["sum_pg"] += float((p_v * g_v).sum())
                        acc["abs_samples"].append(abs_sub)

        total_ok += split_ok
        total_missing += split_missing

        overall_m = _compute_metrics_from_stats(
            overall_acc["n_px"],
            overall_acc["sum_abs"],
            overall_acc["sum_sq"],
            overall_acc["sum_err"],
            overall_acc["sum_p"],
            overall_acc["sum_g"],
            overall_acc["sum_pp"],
            overall_acc["sum_gg"],
            overall_acc["sum_pg"],
            overall_acc["abs_samples"],
        )
        per_domain_m = {}
        for dom, acc in sorted(domain_accs.items()):
            per_domain_m[dom] = {
                "n_patches": acc["n_patches"],
                **_compute_metrics_from_stats(
                    acc["n_px"],
                    acc["sum_abs"],
                    acc["sum_sq"],
                    acc["sum_err"],
                    acc["sum_p"],
                    acc["sum_g"],
                    acc["sum_pp"],
                    acc["sum_gg"],
                    acc["sum_pg"],
                    acc["abs_samples"],
                ),
            }

        report["splits"][split] = {
            "converted_patches": split_ok,
            "missing_patches": split_missing,
            "source_pred_ndsm_tif": from_ndsm_cnt,
            "source_pred_dtm_tif_computed": from_dtm_cnt,
            "invalid_pixels_zeroed": total_invalid_px,
            "vs_gt_ndsm_overall": overall_m,
            "vs_gt_ndsm_by_domain": per_domain_m,
        }

        print(
            f"  -> {split.upper()}: OK={split_ok} (từ pred_ndsm={from_ndsm_cnt}, "
            f"tự trừ từ pred_dtm={from_dtm_cnt}) | Thiếu={split_missing}"
        )
        if overall_m:
            print(
                f"  -> [Pred nDSM vs GT nDSM] MAE={overall_m['mae_m']:.4f} m | "
                f"RMSE={overall_m['rmse_m']:.4f} m | Bias={overall_m['bias_m']:+.4f} m | "
                f"P95={overall_m['p95_abs_m']:.4f} m | r={overall_m['pearson_r']:.4f}"
            )

    report_path = out_root / "pred_ndsm_vs_gt_metrics.json"
    out_root.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"\n[DONE tif2npy] Tổng chuyển đổi: {total_ok} | Thiếu: {total_missing}\n"
        f"  - Thư mục dùng cho --ndsm_dir : {out_root}\n"
        f"  - Báo cáo sai số đối chứng    : {report_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cầu nối .npy <-> .tif giữa bộ đệm FLAIR-HUB và DSM2DTM (hailm)."
    )
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    # Subcommand 1: npy2tif
    p1 = subparsers.add_parser(
        "npy2tif",
        help="Chuyển data/flair_hub_512/{split}/dsm/*.npy -> GeoTIFF 1 band float32 cho DSM2DTM",
    )
    p1.add_argument("--data_root", type=str, default="data/flair_hub_512")
    p1.add_argument("--out_dir", type=str, required=True, help="Thư mục xuất .tif phẳng theo từng split")
    p1.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Tùy chọn: thư mục flair_hub_subset gốc để giữ nguyên CRS/transform thật",
    )
    p1.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p1.add_argument("--gsd", type=float, default=DEFAULT_GSD_M, help="Pixel size mét/px (mặc định 0.20)")
    p1.add_argument("--crs", type=str, default=DEFAULT_CRS, help="CRS mặc định (EPSG:2154)")
    p1.add_argument("--limit", type=int, default=None, help="Chỉ xuất N mảnh đầu mỗi split để test nhanh")
    p1.add_argument("--num_threads", type=int, default=8)
    p1.set_defaults(func=run_npy2tif)

    # Subcommand 2: tif2npy
    p2 = subparsers.add_parser(
        "tif2npy",
        help="Chuyển pred_ndsm.tif (hoặc pred_dtm.tif) từ DSM2DTM -> .npy chuẩn --ndsm_dir + tính MAE/RMSE",
    )
    p2.add_argument(
        "--infer_root",
        type=str,
        required=True,
        help="Thư mục gốc chứa output của DSM2DTM (theo split hoặc trỏ thẳng 1 split)",
    )
    p2.add_argument("--data_root", type=str, default="data/flair_hub_512")
    p2.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Thư mục đầu ra chứa {split}/ndsm/<patch_id>.npy (truyền thẳng vào --ndsm_dir)",
    )
    p2.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p2.add_argument(
        "--force_from_dtm",
        action="store_true",
        help="Luôn ưu tiên đọc pred_dtm.tif và tự tính DSM - pred_dtm (bỏ qua pred_ndsm.tif nếu có)",
    )
    p2.add_argument(
        "--no_clip",
        action="store_true",
        help="Không clip giá trị âm về 0.0 (mặc định clip max(nDSM, 0.0))",
    )
    p2.set_defaults(func=run_tif2npy)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
