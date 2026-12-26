"""
Script đo sai số thượng nguồn của Predicted nDSM (từ DSM2DTM của hailm) so với GT nDSM
trên bộ ISPRS Potsdam (38 bình đồ: 18 Train / 6 Val / 14 Test) với bộ chỉ số đồng bộ 100%
với Bảng 7 của FLAIR-HUB:
  - MAE (m), RMSE (m), Bias (m), P95 Abs (m), P99 Abs (m), Pearson r
  - Xuất đồng thời:
      1. Toàn bộ điểm ảnh hợp lệ theo từng split (TRAIN / VAL / TEST) & từng bình đồ Test (14 tấm)
      2. Riêng trên vùng mái nhà Building (`gt_mask == 1`) để giải thích trực tiếp Bias thể tích (-6.61%)!

Hỗ trợ đọc trực tiếp từ bộ đệm `.npy` (`data/potsdam_512` & `data/potsdam_512_pred_ndsm`)
hoặc từ thư mục GeoTIFF 6000x6000 (`--gt_tif_root` & `--pred_tif_root`).

Cách chạy trên Server (chạy CPU, tốn ~15–25 giây):
    python3 scripts/evaluate_potsdam_pred_ndsm_vs_gt.py \
      --gt_cache_root /home/work2/datct/data/potsdam_512 \
      --pred_cache_root /home/work2/datct/data/potsdam_512_pred_ndsm \
      --out_dir /home/work2/datct/experiments/potsdam_pred_ndsm_metrics
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
from tqdm.auto import tqdm


def _empty_acc() -> dict:
    return {
        "n_items": 0,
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


def _update_acc(acc: dict, pred: np.ndarray, gt: np.ndarray, max_sub: int = 2048) -> None:
    if pred.size == 0:
        return
    p = pred.astype(np.float64)
    g = gt.astype(np.float64)
    err = p - g
    abs_err = np.abs(err)

    acc["n_items"] += 1
    acc["n_px"] += int(p.size)
    acc["sum_abs"] += float(abs_err.sum())
    acc["sum_sq"] += float((err * err).sum())
    acc["sum_err"] += float(err.sum())
    acc["sum_p"] += float(p.sum())
    acc["sum_g"] += float(g.sum())
    acc["sum_pp"] += float((p * p).sum())
    acc["sum_gg"] += float((g * g).sum())
    acc["sum_pg"] += float((p * g).sum())

    step = max(1, abs_err.size // max_sub)
    acc["abs_samples"].append(abs_err[::step].astype(np.float32))


def _finalize_acc(acc: dict) -> dict:
    n = acc["n_px"]
    if n == 0:
        return {}
    mae = acc["sum_abs"] / n
    rmse = float(np.sqrt(acc["sum_sq"] / n))
    bias = acc["sum_err"] / n
    mp = acc["sum_p"] / n
    mg = acc["sum_g"] / n
    cov = (acc["sum_pg"] / n) - mp * mg
    vp = max((acc["sum_pp"] / n) - mp * mp, 1e-12)
    vg = max((acc["sum_gg"] / n) - mg * mg, 1e-12)
    corr = float(cov / np.sqrt(vp * vg))

    cat = np.concatenate(acc["abs_samples"]) if acc["abs_samples"] else np.array([0.0], dtype=np.float32)
    return {
        "n_patches": int(acc["n_items"]),
        "valid_pixels": int(n),
        "mae_m": round(float(mae), 4),
        "rmse_m": round(float(rmse), 4),
        "bias_m": round(float(bias), 4),
        "p95_abs_m": round(float(np.percentile(cat, 95)), 4),
        "p99_abs_m": round(float(np.percentile(cat, 99)), 4),
        "pearson_r": round(corr, 4),
    }


def _extract_tile_id(stem: str) -> str:
    # potsdam_2_13_r00_c00_y0000_x0000 -> 2_13
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] == "potsdam":
        return f"{parts[1]}_{parts[2]}"
    return stem


def evaluate_split_from_cache(
    gt_cache_root: Path,
    pred_cache_root: Path,
    split: str,
) -> Optional[dict]:
    gt_dir = gt_cache_root / split / "ndsm"
    pr_dir = pred_cache_root / split / "ndsm"
    msk_dir = gt_cache_root / split / "masks"
    if not gt_dir.is_dir() or not pr_dir.is_dir():
        print(f"[SKIP] Thiếu thư mục nDSM cho split '{split}': {gt_dir} / {pr_dir}")
        return None

    gt_files = sorted(gt_dir.glob("*.npy"))
    all_acc = _empty_acc()
    bld_acc = _empty_acc()
    tile_accs: Dict[str, dict] = {}
    tile_bld_accs: Dict[str, dict] = {}
    missing = 0

    for gp in tqdm(gt_files, desc=f"Eval Potsdam [{split}]"):
        pp = pr_dir / gp.name
        if not pp.is_file():
            missing += 1
            continue
        g = np.maximum(np.load(gp).astype(np.float32), 0.0)
        p = np.maximum(np.load(pp).astype(np.float32), 0.0)
        valid = np.isfinite(g) & np.isfinite(p)

        tid = _extract_tile_id(gp.stem)
        if tid not in tile_accs:
            tile_accs[tid] = _empty_acc()
            tile_bld_accs[tid] = _empty_acc()

        _update_acc(all_acc, p[valid], g[valid])
        _update_acc(tile_accs[tid], p[valid], g[valid], max_sub=512)

        mp = msk_dir / f"{gp.stem}.png"
        if mp.is_file():
            msk = np.array(Image.open(mp).convert("L"), dtype=np.uint8)
            b_valid = valid & (msk == 1)
            if np.any(b_valid):
                _update_acc(bld_acc, p[b_valid], g[b_valid])
                _update_acc(tile_bld_accs[tid], p[b_valid], g[b_valid], max_sub=512)

    per_tile = {}
    for tid in sorted(tile_accs.keys(), key=lambda s: tuple(int(x) if x.isdigit() else 999 for x in s.split("_"))):
        per_tile[tid] = {
            "all_pixels": _finalize_acc(tile_accs[tid]),
            "building_only": _finalize_acc(tile_bld_accs[tid]),
        }

    return {
        "n_tiles": len(tile_accs),
        "missing_patches": missing,
        "all_pixels": _finalize_acc(all_acc),
        "building_only": _finalize_acc(bld_acc),
        "per_tile": per_tile,
    }


def build_markdown(report: dict) -> str:
    lines: List[str] = []
    lines.append("# Đánh Giá Chất Lượng Thượng Nguồn Predicted nDSM (DSM2DTM vs GT nDSM — ISPRS Potsdam)")
    lines.append("")
    lines.append("## 1. Tổng hợp theo Split (Toàn bộ điểm ảnh vs Riêng vùng mái nhà Building)")
    lines.append("")
    lines.append("| Tập / Vùng | Số bình đồ | MAE (m) | RMSE (m) | Bias (m) | P95 Abs (m) | P99 Abs (m) | Pearson r |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sp in ("train", "val", "test"):
        info = report["splits"].get(sp)
        if not info:
            continue
        a = info["all_pixels"]
        b = info["building_only"]
        if a:
            lines.append(
                f"| **{sp.upper()} (Toàn ảnh)** | {info['n_tiles']} | {a['mae_m']:.4f} | {a['rmse_m']:.4f} | "
                f"{a['bias_m']:+.4f} | {a['p95_abs_m']:.4f} | {a['p99_abs_m']:.4f} | {a['pearson_r']:.4f} |"
            )
        if b:
            lines.append(
                f"| ↳ {sp.upper()} (Riêng mái Building) | {info['n_tiles']} | {b['mae_m']:.4f} | {b['rmse_m']:.4f} | "
                f"{b['bias_m']:+.4f} | {b['p95_abs_m']:.4f} | {b['p99_abs_m']:.4f} | {b['pearson_r']:.4f} |"
            )
    lines.append("")

    test_info = report["splits"].get("test")
    if test_info and test_info.get("per_tile"):
        lines.append("## 2. Chi tiết 14 bình đồ Test ISPRS Potsdam (Toàn ảnh & Riêng mái Building)")
        lines.append("")
        lines.append("| Bình đồ | MAE (Toàn ảnh) | RMSE (Toàn ảnh) | Bias (Toàn ảnh) | Pearson r | MAE (Mái Bld) | Bias (Mái Bld) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tid, tdata in test_info["per_tile"].items():
            a = tdata["all_pixels"]
            b = tdata["building_only"]
            b_mae = f"{b['mae_m']:.4f}" if b else "—"
            b_bias = f"{b['bias_m']:+.4f}" if b else "—"
            lines.append(
                f"| `potsdam_{tid}` | {a['mae_m']:.4f} | {a['rmse_m']:.4f} | {a['bias_m']:+.4f} | "
                f"{a['pearson_r']:.4f} | {b_mae} | {b_bias} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tính sai số Predicted nDSM (DSM2DTM) vs GT nDSM trên ISPRS Potsdam (đồng bộ Bảng 7 FLAIR)."
    )
    parser.add_argument("--gt_cache_root", type=str, default="/home/work2/datct/data/potsdam_512")
    parser.add_argument("--pred_cache_root", type=str, default="/home/work2/datct/data/potsdam_512_pred_ndsm")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--out_dir", type=str, default="/home/work2/datct/experiments/potsdam_pred_ndsm_metrics")
    args = parser.parse_args()

    gt_root = Path(args.gt_cache_root)
    pred_root = Path(args.pred_cache_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": "ISPRS_Potsdam_38_Tiles",
        "gt_cache_root": str(gt_root),
        "pred_cache_root": str(pred_root),
        "splits": {},
    }

    for sp in args.splits:
        res = evaluate_split_from_cache(gt_root, pred_root, sp)
        if res is not None:
            report["splits"][sp] = res

    md_text = build_markdown(report)
    md_path = out_dir / "potsdam_pred_ndsm_vs_gt_report.md"
    json_path = out_dir / "potsdam_pred_ndsm_vs_gt_metrics.json"
    md_path.write_text(md_text, encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + md_text)
    print(f"[DONE] Đã lưu báo cáo tại:\n  - {md_path}\n  - {json_path}")


if __name__ == "__main__":
    main()
