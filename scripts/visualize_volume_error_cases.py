"""
Script tự động lọc và xuất các hình ảnh "Giải phẫu Sai số Thể tích 3D" (Volume Error Anatomy, 6 ô, 300 DPI)
cho cả ISPRS Potsdam và FLAIR-HUB nhằm soi trực quan bằng mắt thường sai số thực sự nằm ở đâu:

  Bố cục 2 hàng × 3 cột (6 ô) cho mỗi mảnh tiêu biểu:
    Hàng 1 (Bối cảnh & Chiều cao):
      [1] Ảnh quang học RGB
      [2] Ground Truth (6 lớp Potsdam / 12 lớp FLAIR) — soi rõ FP đè lên Clutter / Imp / Herbaceous nào
      [3] Chênh lệch độ cao ΔH = Pred nDSM − GT nDSM (m) + đường viền mái GT (xanh = DSM2DTM bào thấp)
    Hàng 2 (Giải phẫu Sai số Mặt nạ & Thể tích):
      [4] Mask Error Map — Mô hình đối chiếu (Chỉ RGB hoặc mô hình bị lỗi outlier)
      [5] Mask Error Map — Mô hình mục tiêu (RGB + GT nDSM hoặc CMX)
          (5 màu: Xám=TP | Cam=Biên FP | Đỏ=Xa biên FP | Xanh nhạt=Biên FN | Xanh đậm=Lõi FN)
      [6] Bản đồ sai số Thể tích End-to-End ΔV(y,x) = H_pred·1_Pred − H_gt·1_GT (Đỏ = Thừa, Xanh = Thiếu)

  4 kịch bản chẩn đoán tự động chọn:
    - Potsdam (cắt 1024x1024, chạy thuần CPU từ stitched_6000x6000):
        + Case P1: Lỗi phình biên FP (5px) + Clutter + Nhà thấp (< 8m) lớn nhất
        + Case P2: Lỗi chiều cao Height-TP (DSM2DTM) lớn nhất trên mái nhà
        + Case P3: Cải thiện thể tích mạnh nhất từ Chỉ RGB -> RGB + GT nDSM
    - FLAIR-HUB (mảnh 512x512, chỉ forward 3 checkpoint trên GPU ~30s):
        + Case F1: Truy tìm Top-2 mảnh outlier ở D012 gây FP Herbaceous = 54-56% & sập R² = 0.24/0.46
                   (so trực diện ConvNeXtV2/UNet GT nDSM vs CMX GT nDSM + in bảng thống kê độ cao!)
        + Case F2: Top-2 mảnh điển hình giàu nhà ở D012/D083 (so Chỉ RGB vs RGB+GT nDSM + hụt Pred nDSM)

Cách chạy trên Server:
    # Chạy cả 2 bộ dữ liệu (hoặc --mode potsdam / --mode flair)
    python3 scripts/visualize_volume_error_cases.py \
      --mode both \
      --exp_root /home/work2/datct/experiments \
      --potsdam_cache_root /home/work2/datct/data/potsdam_512 \
      --potsdam_gt_ndsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/ndsm \
      --potsdam_pred_ndsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam_pred_ndsm/test/ndsm \
      --flair_data_root data/flair_hub_512 \
      --flair_pred_ndsm_dir data/flair_hub_512_pred_ndsm \
      --out_dir /home/work2/datct/experiments/volume_error_visuals
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise ImportError("Cần cài đặt `matplotlib` để xuất hình ảnh trực quan.") from exc

Image.MAX_IMAGE_PIXELS = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.evaluate_potsdam_volume import (
    DEFAULT_GRID_OFFSETS,
    DEFAULT_TEST_TILES,
    MODEL_REGISTRY as POTSDAM_REGISTRY,
    _binary_morph_square,
    _pad_or_crop_to_shape,
    assemble_tile_from_cache,
    compute_boundary_bands,
    find_tile_pred_mask,
    load_tile_ndsm,
    resolve_stitch_dir,
)
from src.dataset import POTSDAM_CLASSES, mask_id_to_rgb
from src.metrics_flair_hub import FLAIR_CLASSES, flair_mask_id_to_rgb

# Bảng màu 5 trạng thái giải phẫu lỗi mặt nạ Building (trên nền xám tối dịu cho vùng Background đúng)
MASK_ERR_COLORS = {
    "bg": np.array([238, 240, 243], dtype=np.uint8),       # Nền đúng (TN): xám rất sáng
    "tp": np.array([150, 158, 168], dtype=np.uint8),       # Mái đúng (TP): xám trung tính
    "fp_bnd": np.array([243, 156, 18], dtype=np.uint8),    # Biên FP: cam sáng
    "fp_far": np.array([192, 57, 43], dtype=np.uint8),     # Xa biên FP: đỏ đậm
    "fn_bnd": np.array([93, 173, 226], dtype=np.uint8),    # Biên FN: xanh dương nhạt
    "fn_int": np.array([27, 79, 114], dtype=np.uint8),     # Lõi FN: xanh đậm
    "ignore": np.array([40, 40, 40], dtype=np.uint8),      # Ignore: đen xám
}


def build_mask_error_rgb(
    gt_bld: np.ndarray,
    pred_bld: np.ndarray,
    inner_bnd: np.ndarray,
    outer_bnd: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    h, w = gt_bld.shape
    canvas = np.broadcast_to(MASK_ERR_COLORS["bg"], (h, w, 3)).copy()
    g = gt_bld & valid
    p = pred_bld & valid
    tp = g & p
    fp = (~g) & p
    fn = g & (~p)

    canvas[tp] = MASK_ERR_COLORS["tp"]
    canvas[fp & outer_bnd] = MASK_ERR_COLORS["fp_bnd"]
    canvas[fp & (~outer_bnd)] = MASK_ERR_COLORS["fp_far"]
    canvas[fn & inner_bnd] = MASK_ERR_COLORS["fn_bnd"]
    canvas[fn & (~inner_bnd)] = MASK_ERR_COLORS["fn_int"]
    canvas[~valid] = MASK_ERR_COLORS["ignore"]
    return canvas


def compute_crop_error_metrics(
    gt_bld: np.ndarray,
    pred_bld: np.ndarray,
    gt_ndsm: np.ndarray,
    eval_ndsm: np.ndarray,
    inner_bnd: np.ndarray,
    outer_bnd: np.ndarray,
    valid: np.ndarray,
    pixel_area: float,
) -> dict:
    g = gt_bld & valid
    p = pred_bld & valid
    tp = g & p
    fp = (~g) & p
    fn = g & (~p)

    v_gt = float(np.sum(gt_ndsm[g], dtype=np.float64) * pixel_area)
    v_pr = float(np.sum(eval_ndsm[p], dtype=np.float64) * pixel_area)
    v_fp_b = float(np.sum(eval_ndsm[fp & outer_bnd], dtype=np.float64) * pixel_area)
    v_fp_f = float(np.sum(eval_ndsm[fp & (~outer_bnd)], dtype=np.float64) * pixel_area)
    v_fn_b = float(np.sum(gt_ndsm[fn & inner_bnd], dtype=np.float64) * pixel_area)
    v_fn_i = float(np.sum(gt_ndsm[fn & (~inner_bnd)], dtype=np.float64) * pixel_area)
    v_h_abs = float(np.sum(np.abs(eval_ndsm[tp].astype(np.float64) - gt_ndsm[tp].astype(np.float64))) * pixel_area)
    e_abs = v_fp_b + v_fp_f + v_fn_b + v_fn_i + v_h_abs
    denom = max(e_abs, 1e-9)

    tp_px = int(np.count_nonzero(tp))
    fp_px = int(np.count_nonzero(fp))
    fn_px = int(np.count_nonzero(fn))
    iou = tp_px / max(tp_px + fp_px + fn_px, 1) * 100.0

    return {
        "v_gt": v_gt,
        "v_pred": v_pr,
        "bias_pct": (v_pr - v_gt) / max(v_gt, 1e-6) * 100.0,
        "e_abs_pct": e_abs / max(v_gt, 1e-6) * 100.0,
        "iou": iou,
        "bnd_pct": (v_fp_b + v_fn_b) / denom * 100.0,
        "non_bnd_pct": (v_fp_f + v_fn_i) / denom * 100.0,
        "h_tp_pct": v_h_abs / denom * 100.0,
        "v_fp_b": v_fp_b,
        "v_fp_f": v_fp_f,
        "v_fn_b": v_fn_b,
        "v_fn_i": v_fn_i,
        "v_h_abs": v_h_abs,
    }


def render_6panel_volume_anatomy(
    out_path: Path,
    suptitle: str,
    rgb: np.ndarray,
    gt_color: np.ndarray,
    gt_bld: np.ndarray,
    gt_ndsm: np.ndarray,
    pred_ndsm: Optional[np.ndarray],
    pred_bld_left: np.ndarray,
    pred_bld_right: np.ndarray,
    left_title: str,
    right_title: str,
    inner_bnd: np.ndarray,
    outer_bnd: np.ndarray,
    valid: np.ndarray,
    pixel_area: float,
    bnd_label: str,
    gt_legend_items: List[Tuple[str, Tuple[int, int, int]]],
    panel3_mode: str = "delta_h",
    panel6_use_pred_ndsm: bool = True,
    panel6_target: str = "right",
) -> None:
    """Vẽ hình 2x3 (6 ô) 300 DPI giải phẫu sai số thể tích."""
    m_left = compute_crop_error_metrics(gt_bld, pred_bld_left, gt_ndsm, gt_ndsm, inner_bnd, outer_bnd, valid, pixel_area)
    m_right = compute_crop_error_metrics(gt_bld, pred_bld_right, gt_ndsm, gt_ndsm, inner_bnd, outer_bnd, valid, pixel_area)

    eval_h = pred_ndsm if (panel6_use_pred_ndsm and pred_ndsm is not None) else gt_ndsm
    p6_bld = pred_bld_left if panel6_target == "left" else pred_bld_right
    p6_src_lbl = left_title.split("—")[0].strip() if panel6_target == "left" else right_title.split("—")[0].strip()
    m_e2e = compute_crop_error_metrics(gt_bld, p6_bld, gt_ndsm, eval_h, inner_bnd, outer_bnd, valid, pixel_area)

    err_map_left = build_mask_error_rgb(gt_bld, pred_bld_left, inner_bnd, outer_bnd, valid)
    err_map_right = build_mask_error_rgb(gt_bld, pred_bld_right, inner_bnd, outer_bnd, valid)

    # Đường biên mảnh 1px của GT Building để phủ lên bản đồ độ cao cho dễ định vị mái nhà
    gt_edge = gt_bld & (~_binary_morph_square(gt_bld, radius=1, mode="erode"))

    fig, axes = plt.subplots(2, 3, figsize=(20.5, 13.8))

    # [1] RGB
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title(
        f"[1] Ảnh quang học RGB\nV_GT = {m_right['v_gt']:,.0f} m³ | Tỷ lệ nhà = {100.0 * np.mean(gt_bld & valid):.1f}%",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    axes[0, 0].axis("off")

    # [2] Ground Truth Semantic Mask
    axes[0, 1].imshow(gt_color)
    axes[0, 1].set_title(
        "[2] Nhãn thực tế (Ground Truth)\n(Đối chiếu lớp gốc bị FP đè lên)",
        fontsize=10.8,
        fontweight="bold",
        pad=8,
    )
    axes[0, 1].axis("off")

    # [3] ΔH = Pred nDSM - GT nDSM hoặc GT nDSM (cho ca outlier GT nDSM)
    if panel3_mode == "gt_ndsm" or pred_ndsm is None:
        vmax_h = max(15.0, float(np.percentile(gt_ndsm, 99.5)))
        im3 = axes[0, 2].imshow(gt_ndsm, cmap="viridis", vmin=0.0, vmax=vmax_h)
        # Phủ viền đỏ mảnh quanh GT Building để thấy chỗ nào ngoài nhà mà GT nDSM vẫn cao!
        edge_rgba = np.zeros((*gt_edge.shape, 4), dtype=np.float32)
        edge_rgba[gt_edge] = [1.0, 0.15, 0.15, 0.95]
        axes[0, 2].imshow(edge_rgba)
        axes[0, 2].set_title(
            f"[3] Chiều cao GT nDSM (m) + Viền đỏ mái GT\nMax={gt_ndsm.max():.1f}m | Mean trên mái={gt_ndsm[gt_bld].mean() if np.any(gt_bld) else 0:.1f}m",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
        cbar3 = fig.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.025)
        cbar3.set_label("m", fontsize=9.0)
    else:
        dh = (pred_ndsm - gt_ndsm).astype(np.float32)
        dh_bld = dh[gt_bld & valid]
        mean_dh = float(np.mean(dh_bld)) if dh_bld.size > 0 else 0.0
        mae_dh = float(np.mean(np.abs(dh_bld))) if dh_bld.size > 0 else 0.0
        vlim = max(3.0, min(12.0, float(np.percentile(np.abs(dh_bld), 97)) if dh_bld.size > 0 else 5.0))
        im3 = axes[0, 2].imshow(dh, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        edge_rgba = np.zeros((*gt_edge.shape, 4), dtype=np.float32)
        edge_rgba[gt_edge] = [0.0, 0.0, 0.0, 0.9]
        axes[0, 2].imshow(edge_rgba)
        axes[0, 2].set_title(
            f"[3] ΔH = Pred nDSM − GT nDSM (m) + Viền mái GT\nTrên mái: Bias={mean_dh:+.2f}m | MAE={mae_dh:.2f}m (Xanh=Bào thấp)",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
        )
        cbar3 = fig.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.025)
        cbar3.set_label("ΔH (m)", fontsize=9.0)
    axes[0, 2].axis("off")

    # [4] Mask Error Map Left (Baseline / Outlier model)
    axes[1, 0].imshow(err_map_left)
    axes[1, 0].set_title(
        f"[4] {left_title}\n"
        f"Bld IoU={m_left['iou']:.1f}% | E_abs(×GT)={m_left['e_abs_pct']:.1f}% | "
        f"Biên {bnd_label}={m_left['bnd_pct']:.0f}% | Ngoài={m_left['non_bnd_pct']:.0f}%",
        fontsize=10.0,
        fontweight="bold",
        pad=8,
    )
    axes[1, 0].axis("off")

    # [5] Mask Error Map Right (Target model)
    axes[1, 1].imshow(err_map_right)
    axes[1, 1].set_title(
        f"[5] {right_title}\n"
        f"Bld IoU={m_right['iou']:.1f}% | E_abs(×GT)={m_right['e_abs_pct']:.1f}% | "
        f"Biên {bnd_label}={m_right['bnd_pct']:.0f}% | Ngoài={m_right['non_bnd_pct']:.0f}%",
        fontsize=10.0,
        fontweight="bold",
        pad=8,
    )
    axes[1, 1].axis("off")

    # [6] Bản đồ sai số Thể tích (theo độ cao tương đương m trên từng pixel: H_pred*1_P - H_gt*1_G)
    dv_h = (np.where(p6_bld & valid, eval_h, 0.0) - np.where(gt_bld & valid, gt_ndsm, 0.0)).astype(np.float32)
    nz = np.abs(dv_h[np.abs(dv_h) > 0.05])
    vlim_v = max(4.0, min(18.0, float(np.percentile(nz, 97)) if nz.size > 0 else 8.0))
    im6 = axes[1, 2].imshow(dv_h, cmap="RdBu_r", vmin=-vlim_v, vmax=vlim_v)
    mode_lbl = f"{p6_src_lbl} × Pred nDSM" if (panel6_use_pred_ndsm and pred_ndsm is not None) else f"{p6_src_lbl} × GT nDSM"
    axes[1, 2].set_title(
        f"[6] Sai số Thể tích ΔV — {mode_lbl}\n"
        f"Bias={m_e2e['bias_pct']:+.1f}% | E_abs={m_e2e['e_abs_pct']:.1f}% | "
        f"H-TP={m_e2e['h_tp_pct']:.0f}% (Đỏ=Thừa, Xanh=Thiếu)",
        fontsize=10.0,
        fontweight="bold",
        pad=8,
    )
    cbar6 = fig.colorbar(im6, ax=axes[1, 2], fraction=0.046, pad=0.025)
    cbar6.set_label("ΔH hiệu dụng (m)", fontsize=9.0)
    axes[1, 2].axis("off")

    # Chú giải 2 hàng ở đáy ảnh: hàng 1 = 5 màu Mask Error, hàng 2 = màu GT class
    err_handles = [
        mpatches.Patch(facecolor=MASK_ERR_COLORS["tp"] / 255.0, edgecolor="black", label="TP (Đúng mái nhà)"),
        mpatches.Patch(facecolor=MASK_ERR_COLORS["fp_bnd"] / 255.0, edgecolor="black", label=f"Biên FP ({bnd_label}) — Phình biên"),
        mpatches.Patch(facecolor=MASK_ERR_COLORS["fp_far"] / 255.0, edgecolor="black", label="Xa biên FP — Rò rỉ đối tượng ngoài"),
        mpatches.Patch(facecolor=MASK_ERR_COLORS["fn_bnd"] / 255.0, edgecolor="black", label=f"Biên FN ({bnd_label}) — Hụt biên"),
        mpatches.Patch(facecolor=MASK_ERR_COLORS["fn_int"] / 255.0, edgecolor="black", label="Lõi FN — Bỏ sót mái / tòa nhà"),
    ]
    gt_handles = [
        mpatches.Patch(facecolor=np.array(rgb_c) / 255.0, edgecolor="black", label=name)
        for name, rgb_c in gt_legend_items
    ]

    fig.legend(
        handles=err_handles,
        loc="lower center",
        ncol=5,
        fontsize=9.2,
        frameon=True,
        title="Chú giải Bản đồ Lỗi Mặt nạ [Ô 4 & Ô 5]",
        title_fontsize=9.5,
        bbox_to_anchor=(0.5, 0.068),
    )
    fig.legend(
        handles=gt_handles,
        loc="lower center",
        ncol=min(len(gt_handles), 7),
        fontsize=8.6,
        frameon=True,
        title="Chú giải Lớp Nhãn Thực Tế [Ô 2]",
        title_fontsize=9.2,
        bbox_to_anchor=(0.5, 0.005),
    )

    fig.suptitle(suptitle, fontsize=13.6, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.02, right=0.97, top=0.915, bottom=0.155, wspace=0.08, hspace=0.16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[IMG] -> {out_path}")


def assemble_tile_rgb_from_cache(
    img_dir: Path,
    tile_id: str,
    tile_size: int = 6000,
    patch_size: int = 512,
    grid_offsets: List[int] = DEFAULT_GRID_OFFSETS,
) -> Optional[np.ndarray]:
    if not img_dir.is_dir():
        return None
    full = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
    found = False
    for r_idx, py in enumerate(grid_offsets):
        for c_idx, px in enumerate(grid_offsets):
            stem = f"potsdam_{tile_id}_r{r_idx:02d}_c{c_idx:02d}_y{py:04d}_x{px:04d}"
            p = img_dir / f"{stem}.jpg"
            if not p.is_file():
                p = img_dir / f"{stem}.png"
            if not p.is_file():
                continue
            patch = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
            full[py : py + patch_size, px : px + patch_size] = patch
            found = True
    return full if found else None


def run_potsdam_visuals(args: argparse.Namespace, out_dir: Path) -> dict:
    exp_root = Path(args.exp_root)
    cache_root = Path(args.potsdam_cache_root)
    gt_ndsm_dir = Path(args.potsdam_gt_ndsm_dir) if args.potsdam_gt_ndsm_dir else None
    pred_ndsm_dir = Path(args.potsdam_pred_ndsm_dir) if args.potsdam_pred_ndsm_dir else None
    pred_cache = Path(args.potsdam_pred_ndsm_cache_root) if args.potsdam_pred_ndsm_cache_root else None

    arch = args.potsdam_arch
    rgb_folder = POTSDAM_REGISTRY[arch]["rgb"] or POTSDAM_REGISTRY["SegFormer-B2"]["rgb"]
    ndsm_folder = POTSDAM_REGISTRY[arch]["gt_ndsm"]

    rgb_sdir = resolve_stitch_dir(exp_root / rgb_folder)
    ndsm_sdir = resolve_stitch_dir(exp_root / ndsm_folder)
    if rgb_sdir is None or ndsm_sdir is None:
        print(f"[SKIP Potsdam] Không tìm thấy stitched_6000x6000 cho {arch} ({rgb_folder} / {ndsm_folder}).")
        return {}

    pixel_area = 0.05 * 0.05
    crop_size = args.potsdam_crop_size
    offsets = list(range(0, 6000 - crop_size + 1, crop_size))
    if offsets[-1] != 6000 - crop_size:
        offsets.append(6000 - crop_size)

    candidates: List[dict] = []
    print(f"[POTSDAM] Quét lưới {crop_size}x{crop_size} trên {len(DEFAULT_TEST_TILES)} bình đồ Test ({arch}: RGB vs GT nDSM)...")

    for tile_id in DEFAULT_TEST_TILES:
        gt_mask = assemble_tile_from_cache(cache_root / "test" / "masks", tile_id, kind="mask")
        gt_ndsm = load_tile_ndsm(tile_id, gt_ndsm_dir, cache_root)
        pred_ndsm = load_tile_ndsm(tile_id, pred_ndsm_dir, pred_cache)
        p_rgb_path = find_tile_pred_mask(rgb_sdir, tile_id)
        p_ndsm_path = find_tile_pred_mask(ndsm_sdir, tile_id)
        if gt_mask is None or gt_ndsm is None or p_rgb_path is None or p_ndsm_path is None:
            continue

        pred_rgb = _pad_or_crop_to_shape(np.array(Image.open(p_rgb_path).convert("L"), dtype=np.uint8), 6000, 6000)
        pred_ndsm_m = _pad_or_crop_to_shape(np.array(Image.open(p_ndsm_path).convert("L"), dtype=np.uint8), 6000, 6000)

        gt_bld = (gt_mask == 1)
        in5, out5 = compute_boundary_bands(gt_bld, radius=5)

        for y0 in offsets:
            for x0 in offsets:
                sl = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))
                gm = gt_mask[sl]
                gb = gt_bld[sl]
                gn = gt_ndsm[sl]
                valid = gm != 255
                v_gt = float(np.sum(gn[gb & valid], dtype=np.float64) * pixel_area)
                bld_ratio = float(np.mean(gb & valid))
                if v_gt < 3000.0 or bld_ratio < 0.12 or bld_ratio > 0.78:
                    continue

                pr_r = (pred_rgb[sl] == 1)
                pr_n = (pred_ndsm_m[sl] == 1)
                i5, o5 = in5[sl], out5[sl]

                m_r = compute_crop_error_metrics(gb, pr_r, gn, gn, i5, o5, valid, pixel_area)
                m_n = compute_crop_error_metrics(gb, pr_n, gn, gn, i5, o5, valid, pixel_area)
                fp_clutter = float(np.sum(gn[(~gb) & pr_n & (gm == 5) & valid], dtype=np.float64) * pixel_area)
                mean_h = float(np.mean(gn[gb & valid]))

                h_tp_err = 0.0
                if pred_ndsm is not None:
                    pn = pred_ndsm[sl]
                    tp = gb & pr_n & valid
                    h_tp_err = float(np.sum(np.abs(pn[tp] - gn[tp]), dtype=np.float64) * pixel_area)

                candidates.append(
                    {
                        "tile_id": tile_id,
                        "y0": y0,
                        "x0": x0,
                        "v_gt": v_gt,
                        "mean_h": mean_h,
                        "fp_bnd_clutter_score": m_n["v_fp_b"] + fp_clutter + (500.0 if mean_h < 9.0 else 0.0),
                        "h_tp_err_m3": h_tp_err,
                        "e_abs_gain_pct": m_r["e_abs_pct"] - m_n["e_abs_pct"],
                        "m_rgb_e_abs": m_r["e_abs_pct"],
                        "m_ndsm_e_abs": m_n["e_abs_pct"],
                    }
                )

    def _pick_diverse(rows: List[dict], key_fn, k: int) -> List[dict]:
        chosen, seen_tiles = [], set()
        for r in sorted(rows, key=key_fn, reverse=True):
            if r["tile_id"] in seen_tiles:
                continue
            chosen.append(r)
            seen_tiles.add(r["tile_id"])
            if len(chosen) >= k:
                break
        return chosen

    k = args.top_k
    picks = {
        "case1_boundary_clutter_lowbld": _pick_diverse(candidates, lambda r: r["fp_bnd_clutter_score"], k),
        "case2_height_tp_error": _pick_diverse(candidates, lambda r: r["h_tp_err_m3"], k),
        "case3_ndsm_vs_rgb_gain": _pick_diverse(candidates, lambda r: r["e_abs_gain_pct"], k),
    }

    gt_legend = [(c["name"], c["rgb"]) for c in POTSDAM_CLASSES]
    potsdam_out = out_dir / "potsdam"
    tile_cache: Dict[str, tuple] = {}

    for case_name, rows in picks.items():
        for rank, r in enumerate(rows, 1):
            tid = r["tile_id"]
            if tid not in tile_cache:
                rgb_full = assemble_tile_rgb_from_cache(cache_root / "test" / "images", tid)
                gm_full = assemble_tile_from_cache(cache_root / "test" / "masks", tid, kind="mask")
                gn_full = load_tile_ndsm(tid, gt_ndsm_dir, cache_root)
                pn_full = load_tile_ndsm(tid, pred_ndsm_dir, pred_cache)
                pr_rgb = _pad_or_crop_to_shape(np.array(Image.open(find_tile_pred_mask(rgb_sdir, tid)).convert("L"), dtype=np.uint8), 6000, 6000)
                pr_ndsm = _pad_or_crop_to_shape(np.array(Image.open(find_tile_pred_mask(ndsm_sdir, tid)).convert("L"), dtype=np.uint8), 6000, 6000)
                tile_cache[tid] = (rgb_full, gm_full, gn_full, pn_full, pr_rgb, pr_ndsm)

            rgb_full, gm_full, gn_full, pn_full, pr_rgb, pr_ndsm = tile_cache[tid]
            y0, x0 = r["y0"], r["x0"]
            sl = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))
            rgb_c = rgb_full[sl]
            gm_c = gm_full[sl]
            gn_c = gn_full[sl]
            pn_c = pn_full[sl] if pn_full is not None else None
            gb_c = (gm_c == 1)
            in5_c, out5_c = compute_boundary_bands(gb_c, radius=5)

            fname = f"{case_name}_rank{rank}_tile{tid}_y{y0}_x{x0}.png"
            render_6panel_volume_anatomy(
                out_path=potsdam_out / fname,
                suptitle=f"ISPRS Potsdam ({arch}) | {case_name} | Tile {tid} (y={y0}, x={x0}, {crop_size}px, H_mean={r['mean_h']:.1f}m)",
                rgb=rgb_c,
                gt_color=mask_id_to_rgb(gm_c),
                gt_bld=gb_c,
                gt_ndsm=gn_c,
                pred_ndsm=pn_c,
                pred_bld_left=(pr_rgb[sl] == 1),
                pred_bld_right=(pr_ndsm[sl] == 1),
                left_title=f"{arch} — Chỉ RGB",
                right_title=f"{arch} — RGB + GT nDSM",
                inner_bnd=in5_c,
                outer_bnd=out5_c,
                valid=(gm_c != 255),
                pixel_area=pixel_area,
                bnd_label="5px",
                gt_legend_items=gt_legend,
                panel3_mode="delta_h",
                panel6_use_pred_ndsm=True,
            )

    return picks


def _infer_flair_single_model(
    exp_root: Path,
    arch: str,
    inp_key: str,
    folder: str,
    data_root: Path,
    pred_ndsm_root: Optional[Path],
    batch_size: int,
    num_workers: int,
) -> Dict[str, np.ndarray]:
    import torch
    from tqdm.auto import tqdm
    from scripts.evaluate_flair_volume import _build_flair_model_and_loader

    ckpt_path = exp_root / folder / "checkpoints" / "best_miou12.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loader, modality = _build_flair_model_and_loader(
        arch=arch,
        inp_key=inp_key,
        data_root=data_root,
        pred_ndsm_dir=pred_ndsm_root,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    del ckpt
    model = model.to(device).eval()

    preds_map: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Infer FLAIR {arch} ({inp_key})", leave=False):
            imgs = batch["pixel_values"].to(device, non_blocking=True)
            names = batch["name"]
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                if modality == "rgb":
                    out = model(imgs)
                elif modality == "rgb_dsm":
                    out = model(imgs, batch["dsm_values"].to(device, non_blocking=True))
                else:
                    out = model(imgs, batch["ndsm_values"].to(device, non_blocking=True))
                preds = out["mask_rgb"].cpu().numpy()
            for i, stem in enumerate(names):
                preds_map[stem] = (preds[i] == 0)

    del model, loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds_map


def run_flair_visuals(args: argparse.Namespace, out_dir: Path) -> dict:
    exp_root = Path(args.exp_root)
    data_root = Path(args.flair_data_root)
    pred_ndsm_root = Path(args.flair_pred_ndsm_dir) if args.flair_pred_ndsm_dir else None

    img_dir = data_root / "test" / "images"
    msk_dir = data_root / "test" / "masks"
    gt_ndsm_dir = data_root / "test" / "ndsm"
    pred_ndsm_dir = None
    if pred_ndsm_root is not None:
        cand = pred_ndsm_root / "test" / "ndsm"
        pred_ndsm_dir = cand if cand.is_dir() else (pred_ndsm_root if pred_ndsm_root.is_dir() else None)

    if not msk_dir.is_dir():
        print(f"[SKIP FLAIR] Không tìm thấy {msk_dir}")
        return {}

    # Chỉ chạy 3 mô hình tiêu biểu nhất để giải mã cả Outlier D012 lẫn đối chứng RGB vs nDSM (~35 giây trên GPU)
    print("[FLAIR] Đang chạy suy luận 3 mô hình tiêu biểu (ConvNeXtV2 RGB, ConvNeXtV2 GT nDSM, CMX GT nDSM)...")
    p_cnxt_rgb = _infer_flair_single_model(
        exp_root, "ConvNeXtV2-T", "rgb", "flair_convnextv2_tiny_rgb_llrd_ep100",
        data_root, pred_ndsm_root, args.batch_size, args.num_workers,
    )
    p_cnxt_ndsm = _infer_flair_single_model(
        exp_root, "ConvNeXtV2-T", "gt_ndsm", "flair_convnextv2_tiny_rgb_ndsm_llrd_ep100",
        data_root, pred_ndsm_root, args.batch_size, args.num_workers,
    )
    p_cmx_ndsm = _infer_flair_single_model(
        exp_root, "CMX-B2", "gt_ndsm", "flair_cmx_mit_b2_rgb_ndsm_ep100",
        data_root, pred_ndsm_root, args.batch_size, args.num_workers,
    )

    pixel_area = 0.20 * 0.20
    stems = sorted(p_cnxt_ndsm.keys())
    outlier_rows: List[dict] = []
    typical_rows: List[dict] = []

    for stem in stems:
        gm = np.array(Image.open(msk_dir / f"{stem}.png").convert("L"), dtype=np.uint8)
        gn = np.maximum(np.load(gt_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0)
        valid = (gm != 255) & (gm < 12)
        gb = (gm == 0) & valid
        v_gt = float(np.sum(gn[gb], dtype=np.float64) * pixel_area)

        pr_c = p_cnxt_ndsm[stem] & valid
        pr_x = p_cmx_ndsm[stem] & valid
        pr_r = p_cnxt_rgb[stem] & valid

        # Truy tìm outlier FP Herbaceous trên ConvNeXtV2 GT nDSM
        fp_herb_mask = (~gb) & pr_c & (gm == 5)
        v_fp_herb = float(np.sum(gn[fp_herb_mask], dtype=np.float64) * pixel_area)
        if v_fp_herb > 100.0:
            fp_herb_h = gn[fp_herb_mask]
            fp_herb_cmx = float(np.sum(gn[(~gb) & pr_x & (gm == 5)], dtype=np.float64) * pixel_area)
            outlier_rows.append(
                {
                    "stem": stem,
                    "domain": stem.split("_")[0],
                    "v_gt_m3": round(v_gt, 1),
                    "v_fp_herb_cnxt_m3": round(v_fp_herb, 1),
                    "v_fp_herb_cmx_m3": round(fp_herb_cmx, 1),
                    "fp_herb_area_m2": round(float(np.count_nonzero(fp_herb_mask)) * pixel_area, 1),
                    "fp_herb_mean_gt_ndsm_m": round(float(np.mean(fp_herb_h)), 2),
                    "fp_herb_max_gt_ndsm_m": round(float(np.max(fp_herb_h)), 2),
                }
            )

        # Tìm mảnh điển hình giàu tòa nhà (không bị outlier Herbaceous)
        if v_gt >= 15000.0 and v_fp_herb < 500.0:
            v_err_r = float(np.sum(gn[gb ^ pr_r], dtype=np.float64) * pixel_area)
            v_err_c = float(np.sum(gn[gb ^ pr_c], dtype=np.float64) * pixel_area)
            typical_rows.append(
                {
                    "stem": stem,
                    "domain": stem.split("_")[0],
                    "v_gt_m3": round(v_gt, 1),
                    "rgb_err_m3": round(v_err_r, 1),
                    "ndsm_err_m3": round(v_err_c, 1),
                    "gain_m3": round(v_err_r - v_err_c, 1),
                }
            )

    outlier_rows.sort(key=lambda r: r["v_fp_herb_cnxt_m3"], reverse=True)
    typical_rows.sort(key=lambda r: r["gain_m3"], reverse=True)

    print("\n=== TOP-5 MẢNH OUTLIER FP_HERBACEOUS TRÊN FLAIR-HUB (ConvNeXtV2 GT nDSM vs CMX GT nDSM) ===")
    for r in outlier_rows[:5]:
        print(
            f"  {r['stem']:<28} | V_GT={r['v_gt_m3']:>8.0f} m³ | "
            f"FP_Herb(CnXt)={r['v_fp_herb_cnxt_m3']:>9.0f} m³ (Area={r['fp_herb_area_m2']:>6.0f} m², "
            f"GT_nDSM mean={r['fp_herb_mean_gt_ndsm_m']:>5.1f}m, max={r['fp_herb_max_gt_ndsm_m']:>5.1f}m) | "
            f"FP_Herb(CMX)={r['v_fp_herb_cmx_m3']:>7.0f} m³"
        )

    gt_legend = [(c["name"], c["rgb"]) for c in FLAIR_CLASSES]
    flair_out = out_dir / "flair"
    k = args.top_k

    # Case F1: Outlier Herbaceous (Panel 3 = GT nDSM để thấy chiều cao thật trên vùng Herbaceous!)
    for rank, r in enumerate(outlier_rows[:k], 1):
        stem = r["stem"]
        rgb = np.array(Image.open(img_dir / f"{stem}.jpg").convert("RGB"), dtype=np.uint8)
        gm = np.array(Image.open(msk_dir / f"{stem}.png").convert("L"), dtype=np.uint8)
        gn = np.maximum(np.load(gt_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0)
        pn = np.maximum(np.load(pred_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0) if (pred_ndsm_dir and (pred_ndsm_dir / f"{stem}.npy").is_file()) else None
        gb = (gm == 0)
        in2, out2 = compute_boundary_bands(gb, radius=2)

        render_6panel_volume_anatomy(
            out_path=flair_out / f"case1_d012_herbaceous_outlier_rank{rank}_{stem}.png",
            suptitle=(
                f"FLAIR-HUB Outlier FP_Herbaceous (Rank {rank}) | {stem} | "
                f"FP_Herb(CnXt)={r['v_fp_herb_cnxt_m3']:,.0f} m³ (GT_nDSM max={r['fp_herb_max_gt_ndsm_m']:.1f}m) vs CMX={r['v_fp_herb_cmx_m3']:,.0f} m³"
            ),
            rgb=rgb,
            gt_color=flair_mask_id_to_rgb(gm),
            gt_bld=gb,
            gt_ndsm=gn,
            pred_ndsm=pn,
            pred_bld_left=p_cnxt_ndsm[stem],
            pred_bld_right=p_cmx_ndsm[stem],
            left_title="ConvNeXtV2-T (RGB + GT nDSM) — Bị Outlier",
            right_title="CMX-B2 (RGB + GT nDSM) — Ổn định",
            inner_bnd=in2,
            outer_bnd=out2,
            valid=(gm != 255) & (gm < 12),
            pixel_area=pixel_area,
            bnd_label="2px",
            gt_legend_items=gt_legend,
            panel3_mode="gt_ndsm",
            panel6_use_pred_ndsm=False,
            panel6_target="left",
        )

    # Case F2: Mảnh điển hình Cross-Domain (1 mảnh D012 + 1 mảnh D083 nếu k>=2)
    chosen_typ = []
    seen_dom = set()
    for r in typical_rows:
        if len(chosen_typ) < k and (r["domain"] not in seen_dom or len(seen_dom) >= 2):
            chosen_typ.append(r)
            seen_dom.add(r["domain"])
        if len(chosen_typ) >= k:
            break

    for rank, r in enumerate(chosen_typ, 1):
        stem = r["stem"]
        rgb = np.array(Image.open(img_dir / f"{stem}.jpg").convert("RGB"), dtype=np.uint8)
        gm = np.array(Image.open(msk_dir / f"{stem}.png").convert("L"), dtype=np.uint8)
        gn = np.maximum(np.load(gt_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0)
        pn = np.maximum(np.load(pred_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0) if (pred_ndsm_dir and (pred_ndsm_dir / f"{stem}.npy").is_file()) else None
        gb = (gm == 0)
        in2, out2 = compute_boundary_bands(gb, radius=2)

        render_6panel_volume_anatomy(
            out_path=flair_out / f"case2_cross_domain_typical_rank{rank}_{stem}.png",
            suptitle=f"FLAIR-HUB Cross-Domain Điển hình (Rank {rank}) | {stem} | RGB vs RGB+GT nDSM & Hụt độ cao Pred nDSM",
            rgb=rgb,
            gt_color=flair_mask_id_to_rgb(gm),
            gt_bld=gb,
            gt_ndsm=gn,
            pred_ndsm=pn,
            pred_bld_left=p_cnxt_rgb[stem],
            pred_bld_right=p_cnxt_ndsm[stem],
            left_title="ConvNeXtV2-T — Chỉ RGB",
            right_title="ConvNeXtV2-T — RGB + GT nDSM",
            inner_bnd=in2,
            outer_bnd=out2,
            valid=(gm != 255) & (gm < 12),
            pixel_area=pixel_area,
            bnd_label="2px",
            gt_legend_items=gt_legend,
            panel3_mode="delta_h",
            panel6_use_pred_ndsm=True,
        )

    return {"top5_herbaceous_outliers": outlier_rows[:5], "typical_selected": chosen_typ}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Xuất các hình ảnh Giải phẫu Sai số Thể tích 3D (6 ô, 300 DPI) cho Potsdam & FLAIR-HUB."
    )
    parser.add_argument("--mode", type=str, choices=["potsdam", "flair", "both"], default="both")
    parser.add_argument("--exp_root", type=str, default="/home/work2/datct/experiments")
    parser.add_argument("--potsdam_arch", type=str, choices=list(POTSDAM_REGISTRY.keys()), default="ConvNeXtV2-T")
    parser.add_argument("--potsdam_cache_root", type=str, default="/home/work2/datct/data/potsdam_512")
    parser.add_argument("--potsdam_pred_ndsm_cache_root", type=str, default="/home/work2/datct/data/potsdam_512_pred_ndsm")
    parser.add_argument("--potsdam_gt_ndsm_dir", type=str, default="/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/ndsm")
    parser.add_argument("--potsdam_pred_ndsm_dir", type=str, default="/home/work2/datct/datasets/potsdam_dataset/potsdam_pred_ndsm/test/ndsm")
    parser.add_argument("--potsdam_crop_size", type=int, default=1024)
    parser.add_argument("--flair_data_root", type=str, default="data/flair_hub_512")
    parser.add_argument("--flair_pred_ndsm_dir", type=str, default="data/flair_hub_512_pred_ndsm")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=2, help="Số ảnh xuất cho mỗi kịch bản (mặc định: 2)")
    parser.add_argument("--out_dir", type=str, default="/home/work2/datct/experiments/volume_error_visuals")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    if args.mode in ("potsdam", "both"):
        summary["potsdam"] = run_potsdam_visuals(args, out_dir)
    if args.mode in ("flair", "both"):
        summary["flair"] = run_flair_visuals(args, out_dir)

    json_path = out_dir / "diagnostic_cases_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Đã xuất toàn bộ hình ảnh giải phẫu sai số tại: {out_dir}")
    print(f"  - Bảng tóm tắt ca đã chọn: {json_path}")


if __name__ == "__main__":
    main()
