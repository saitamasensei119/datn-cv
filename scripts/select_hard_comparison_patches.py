"""
Script tự động lọc các mảnh Test "khó" / có mức cải thiện rõ rệt nhất giữa các nhánh mô hình
(ví dụ: RGB vs RGB+DSM vs RGB+nDSM) trên tập Test 14 bình đồ ISPRS Potsdam
để xuất hình ảnh so sánh trực quan và bảng CSV báo cáo cho giảng viên.

Đặc điểm:
- Chạy hoàn toàn trên CPU từ các file đã xuất sẵn (không cần chạy lại inference GPU).
- Mặc định cắt mảnh kích thước 1024x1024 (tự ghép từ bộ đệm 512x512 trong data_root/test,
  tùy chỉnh qua --crop_size và --crop_stride).
- Tự động chia bố cục nhiều hàng cân đối với tối đa --max_cols cột/hàng (mặc định: 4 cột/hàng),
  chống đè chữ tiêu đề lên ảnh.
- Tự động nhận diện thư mục stitched_6000x6000 khi truyền đường dẫn thư mục experiment gốc
  hoặc đường dẫn trực tiếp tới stitched_6000x6000.
- Hỗ trợ lọc theo danh sách bình đồ cụ thể qua --tiles (ví dụ: --tiles 5_15 6_15).
- Lọc 2 tầng:
    + Tầng 1 (Điều kiện nội dung): Mảnh phải đủ đa dạng (Building >= 10%, Tree >= 8%,
      LowVeg >= 5%, tối thiểu 4/6 lớp xuất hiện) để tránh mảnh trống/đơn điệu.
    + Tầng 2 (Chấm điểm & Xếp hạng theo từng nhóm ca khó):
        1. top_overall_gain    : ΔmIoU_5 (target - baseline) cao nhất.
        2. top_building_gain   : ΔBuilding IoU & ΔBuilding BIoU (5px) cao nhất (mép mái nhà / bóng đổ).
        3. top_tree_lowveg_fix : Số pixel sửa nhầm giữa Tree <-> Low vegetation nhiều nhất.
        4. top_ndsm_vs_dsm     : (tùy chọn khi truyền --dsm_branch) ΔmIoU_5 (target - dsm_branch) cao nhất.
- Xuất ảnh ghép lưới [RGB | nDSM/DSM (m) | Ground Truth | Nhánh 1 | Nhánh 2 | ...]
  kèm chú thích màu 6 lớp ISPRS và điểm mIoU5 / Bld IoU / Bld BIoU ngay trên từng ô.

Ví dụ sử dụng:
    python scripts/select_hard_comparison_patches.py \
      --branch "ConvNeXtV2 RGB=experiments/convnextv2_tiny_upernet_rgb_ep100" \
      --branch "ConvNeXtV2 DSM=experiments/convnextv2_tiny_upernet_rgb_dsm_ep100" \
      --branch "ConvNeXtV2 nDSM=experiments/convnextv2_tiny_upernet_rgb_ndsm_ep100" \
      --branch "CMX nDSM=experiments/cmx_mit_b2_rgb_ndsm_ep100" \
      --baseline "ConvNeXtV2 RGB" \
      --target "ConvNeXtV2 nDSM" \
      --dsm_branch "ConvNeXtV2 DSM" \
      --crop_size 1024 --max_cols 4 --top_k 5 \
      --out_dir experiments/hard_patches_1024
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
except ImportError:
    mpatches = None
    plt = None
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.dataset import POTSDAM_CLASSES, mask_id_to_rgb


def resolve_stitch_dir(path_str: str) -> Path:
    """Tự động tìm thư mục stitched_6000x6000 từ đường dẫn experiment hoặc đường dẫn trực tiếp."""
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn nhánh: {p}")

    if list(p.glob("top_potsdam_*_id_6000x6000.png")):
        return p

    candidates = [
        p / "stitched_6000x6000",
        p / "Mask_RGB_nDSM_Outputs" / "stitched_6000x6000",
        p / "Mask_RGB_DSM_Outputs" / "stitched_6000x6000",
        p / "Mask_RGB_Outputs" / "stitched_6000x6000",
    ]
    for c in candidates:
        if c.is_dir() and list(c.glob("top_potsdam_*_id_6000x6000.png")):
            return c

    found = list(p.rglob("top_potsdam_*_id_6000x6000.png"))
    if found:
        # Ưu tiên thư mục không nằm trong eval_best_building_iou nếu người dùng trỏ vào gốc experiment
        non_bld = [f.parent for f in found if "eval_best_building_iou" not in f.parts]
        return non_bld[0] if non_bld else found[0].parent

    raise FileNotFoundError(
        f"Không tìm thấy các file top_potsdam_*_id_6000x6000.png bên trong: {p}"
    )


def find_tile_id_mask(stitch_dir: Path, tile_id: str) -> Path:
    """Tìm file mặt nạ chỉ số lớp 6000x6000 của 1 bình đồ Test trong thư mục stitch_dir."""
    matches = sorted(stitch_dir.glob(f"top_potsdam_{tile_id}_*_id_6000x6000.png"))
    if not matches:
        raise FileNotFoundError(
            f"Không tìm thấy file top_potsdam_{tile_id}_*_id_6000x6000.png trong {stitch_dir}"
        )
    return matches[0]


def compute_patch_iou_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int = 6,
    ignore_index: int = 255,
) -> Dict[str, float]:
    """Tính nhanh IoU từng lớp và mIoU 5 lớp chính ISPRS (chỉ tính trung bình trên các lớp có mặt trong GT/Pred)."""
    valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
    p = pred[valid].astype(np.int64)
    g = gt[valid].astype(np.int64)

    cm = np.bincount(num_classes * g + p, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn

    iou = np.where(denom > 0, tp / np.maximum(denom, 1e-12), np.nan)
    valid_fg = ~np.isnan(iou[:5])
    miou5 = float(np.nanmean(iou[:5]) * 100.0) if np.any(valid_fg) else 0.0
    bld_iou = float(iou[1] * 100.0) if not np.isnan(iou[1]) else 0.0
    tree_iou = float(iou[3] * 100.0) if not np.isnan(iou[3]) else 0.0
    lowveg_iou = float(iou[2] * 100.0) if not np.isnan(iou[2]) else 0.0
    oa = float(tp.sum() / max(cm.sum(), 1) * 100.0)

    return {
        "miou5": round(miou5, 2),
        "bld_iou": round(bld_iou, 2),
        "tree_iou": round(tree_iou, 2),
        "lowveg_iou": round(lowveg_iou, 2),
        "oa": round(oa, 2),
    }


def _binary_erode_square_replicate(mask_bool: np.ndarray, radius: int = 5) -> np.ndarray:
    """
    Phép co hình thái học (square kernel (2r+1)x(2r+1)) với đệm lặp biên 'edge'
    để khử biên giả 4 cạnh mảnh cắt 512x512, khớp hoàn toàn với src/inference_mask_rgb.py.
    """
    pad = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="edge")
    # Tách 2 bước 1D (dọc rồi ngang) để chạy cực nhanh bằng NumPy thuần, độ phức tạp O(r) thay vì O(r^2)
    h, w = mask_bool.shape
    k = 2 * radius + 1
    vert = np.ones((h, w + 2 * radius), dtype=bool)
    for dy in range(k):
        vert &= pad[dy : dy + h, :]
    eroded = np.ones((h, w), dtype=bool)
    for dx in range(k):
        eroded &= vert[:, dx : dx + w]
    return eroded


def compute_class_biou(
    pred: np.ndarray,
    gt: np.ndarray,
    class_id: int = 1,
    radius: int = 5,
    ignore_index: int = 255,
) -> float:
    """Tính Boundary IoU (d = 5 px = 25 cm) cho 1 lớp cụ thể (mặc định Building = 1)."""
    valid = gt != ignore_index
    gt_c = (gt == class_id) & valid
    pr_c = (pred == class_id) & valid

    if not np.any(gt_c) and not np.any(pr_c):
        return 0.0

    gt_b = gt_c & (~_binary_erode_square_replicate(gt_c, radius=radius)) & valid
    pr_b = pr_c & (~_binary_erode_square_replicate(pr_c, radius=radius)) & valid

    union = int(np.sum(gt_b | pr_b))
    if union == 0:
        return 0.0
    inter = int(np.sum(gt_b & pr_b))
    return round((inter / union) * 100.0, 2)


def compute_targeted_error_fixes(
    pred_base: np.ndarray,
    pred_target: np.ndarray,
    gt: np.ndarray,
    ignore_index: int = 255,
) -> Dict[str, int]:
    """Đếm số pixel sửa đúng các cặp nhầm lẫn trọng tâm từ baseline sang target."""
    valid = gt != ignore_index
    target_correct = (pred_target == gt) & valid

    # 1. Sửa nhầm giữa Tree (3) <-> Low vegetation (2)
    base_tree_lowveg_err = (
        valid
        & np.isin(gt, [2, 3])
        & np.isin(pred_base, [2, 3])
        & (pred_base != gt)
    )
    fix_tree_lowveg = int(np.sum(base_tree_lowveg_err & target_correct))

    # 2. Sửa nhầm liên quan đến Building (1) với Impervious (0) hoặc Tree (3)
    base_bld_err = (
        valid
        & (
            ((gt == 1) & np.isin(pred_base, [0, 3]))
            | ((pred_base == 1) & np.isin(gt, [0, 3]))
        )
    )
    fix_bld_imp_tree = int(np.sum(base_bld_err & target_correct))

    return {
        "fix_tree_lowveg_px": fix_tree_lowveg,
        "fix_bld_imp_tree_px": fix_bld_imp_tree,
    }


def select_top_k_diverse(
    rows: List[dict],
    key_fn,
    top_k: int,
    max_per_tile: int = 2,
) -> List[dict]:
    """Chọn Top-K mảnh theo tiêu chí key_fn (giảm dần), giới hạn tối đa max_per_tile mảnh/bình đồ."""
    ordered = sorted(rows, key=key_fn, reverse=True)
    selected: List[dict] = []
    tile_counts: Dict[str, int] = {}
    for r in ordered:
        tid = r["tile_id"]
        if max_per_tile > 0 and tile_counts.get(tid, 0) >= max_per_tile:
            continue
        selected.append(r)
        tile_counts[tid] = tile_counts.get(tid, 0) + 1
        if len(selected) >= top_k:
            break
    return selected


def build_crop_offsets(tile_size: int, crop_size: int, stride: int) -> List[int]:
    """Tạo danh sách tọa độ cắt phủ kín bình đồ tile_size x tile_size mà không vượt biên."""
    if crop_size >= tile_size:
        return [0]
    step = max(1, stride)
    offsets = list(range(0, tile_size - crop_size, step))
    last = tile_size - crop_size
    if not offsets or offsets[-1] != last:
        offsets.append(last)
    return offsets


def assemble_tile_gt_mask(
    data_root: Path,
    tile_id: str,
    grid_offsets: List[int],
    cache_patch_size: int,
    tile_size: int = 6000,
) -> Optional[np.ndarray]:
    """Ghép mặt nạ nhãn GT 6000x6000 từ các mảnh cache 512x512 trong data_root/test/masks."""
    mask_dir = data_root / "test" / "masks"
    full_gt = np.full((tile_size, tile_size), 255, dtype=np.uint8)
    found_any = False
    for r_idx, py in enumerate(grid_offsets):
        for c_idx, px in enumerate(grid_offsets):
            stem = f"potsdam_{tile_id}_r{r_idx:02d}_c{c_idx:02d}_y{py:04d}_x{px:04d}"
            p = mask_dir / f"{stem}.png"
            if not p.exists():
                continue
            patch = np.array(Image.open(p).convert("L"), dtype=np.uint8)
            full_gt[py : py + cache_patch_size, px : px + cache_patch_size] = patch
            found_any = True
    return full_gt if found_any else None


def crop_from_cached_patches(
    patch_dir: Path,
    tile_id: str,
    y0: int,
    x0: int,
    crop_size: int,
    grid_offsets: List[int],
    cache_patch_size: int,
    kind: str,
) -> Optional[np.ndarray]:
    """
    Trích xuất vùng (crop_size x crop_size) tại (y0, x0) bằng cách chỉ nạp các mảnh cache 512x512 giao nhau.
    kind: 'rgb' (.jpg/.png), 'mask' (.png), 'npy' (.npy float32).
    """
    if kind == "rgb":
        canvas = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    elif kind == "mask":
        canvas = np.full((crop_size, crop_size), 255, dtype=np.uint8)
    elif kind == "npy":
        canvas = np.zeros((crop_size, crop_size), dtype=np.float32)
    else:
        raise ValueError(f"kind không hợp lệ: {kind}")

    found_any = False
    y1 = y0 + crop_size
    x1 = x0 + crop_size

    for r_idx, py in enumerate(grid_offsets):
        if py + cache_patch_size <= y0 or py >= y1:
            continue
        for c_idx, px in enumerate(grid_offsets):
            if px + cache_patch_size <= x0 or px >= x1:
                continue

            stem = f"potsdam_{tile_id}_r{r_idx:02d}_c{c_idx:02d}_y{py:04d}_x{px:04d}"
            if kind == "rgb":
                p = patch_dir / f"{stem}.jpg"
                if not p.exists():
                    p = patch_dir / f"{stem}.png"
                if not p.exists():
                    continue
                patch = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
            elif kind == "mask":
                p = patch_dir / f"{stem}.png"
                if not p.exists():
                    continue
                patch = np.array(Image.open(p).convert("L"), dtype=np.uint8)
            else:
                p = patch_dir / f"{stem}.npy"
                if not p.exists():
                    continue
                patch = np.load(p).astype(np.float32)

            iy0 = max(y0, py)
            ix0 = max(x0, px)
            iy1 = min(y1, py + cache_patch_size)
            ix1 = min(x1, px + cache_patch_size)
            canvas[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = patch[
                iy0 - py : iy1 - py, ix0 - px : ix1 - px
            ]
            found_any = True

    return canvas if found_any else None


def render_comparison_figure(
    row: dict,
    data_root: Path,
    branch_names: List[str],
    branch_tile_masks: Dict[str, Dict[str, np.ndarray]],
    gt_tile_masks: Dict[str, np.ndarray],
    grid_offsets: List[int],
    cache_patch_size: int,
    crop_size: int,
    max_cols: int,
    show_height: str,
    save_path: Path,
    rank_label: str,
):
    """Vẽ ảnh ghép tự chia hàng (tối đa max_cols ô/hàng) kèm legend 6 lớp và không đè chữ."""
    if plt is None:
        return
    stem = row["stem"]
    tile_id = row["tile_id"]
    y0, x0 = row["y0"], row["x0"]

    rgb_img = crop_from_cached_patches(
        patch_dir=data_root / "test" / "images",
        tile_id=tile_id,
        y0=y0,
        x0=x0,
        crop_size=crop_size,
        grid_offsets=grid_offsets,
        cache_patch_size=cache_patch_size,
        kind="rgb",
    )
    if rgb_img is None:
        raise FileNotFoundError(f"Không tìm thấy mảnh RGB cho {stem} trong {data_root / 'test' / 'images'}")

    gt_id = gt_tile_masks[tile_id][y0 : y0 + crop_size, x0 : x0 + crop_size]
    gt_color = mask_id_to_rgb(gt_id)

    height_arr = None
    height_title = ""
    height_cmap = "turbo"
    if show_height != "none":
        ndsm_dir = data_root / "test" / "ndsm"
        dsm_dir = data_root / "test" / "dsm"
        if show_height in ("auto", "ndsm") and ndsm_dir.exists():
            h = crop_from_cached_patches(
                patch_dir=ndsm_dir,
                tile_id=tile_id,
                y0=y0,
                x0=x0,
                crop_size=crop_size,
                grid_offsets=grid_offsets,
                cache_patch_size=cache_patch_size,
                kind="npy",
            )
            if h is not None:
                height_arr = np.clip(np.maximum(np.nan_to_num(h, nan=0.0), 0.0), 0.0, 25.0)
                height_title = "nDSM Chiều cao (m)"
                height_cmap = "turbo"
        if height_arr is None and show_height in ("auto", "dsm") and dsm_dir.exists():
            d = crop_from_cached_patches(
                patch_dir=dsm_dir,
                tile_id=tile_id,
                y0=y0,
                x0=x0,
                crop_size=crop_size,
                grid_offsets=grid_offsets,
                cache_patch_size=cache_patch_size,
                kind="npy",
            )
            if d is not None:
                d = np.nan_to_num(d, nan=0.0)
                p2 = float(np.percentile(d, 2.0))
                height_arr = np.clip(d - p2, 0.0, 25.0)
                height_title = "DSM Độ cao tương đối (m)"
                height_cmap = "terrain"

    # Xây dựng danh sách ô cần vẽ
    panels: List[dict] = [
        {"kind": "rgb", "img": rgb_img, "title": f"Ảnh trực giao RGB ({crop_size}x{crop_size})\n{stem}"},
    ]
    if height_arr is not None:
        panels.append(
            {"kind": "height", "img": height_arr, "title": height_title, "cmap": height_cmap}
        )
    panels.append(
        {
            "kind": "mask",
            "img": gt_color,
            "title": (
                f"Ground Truth\nBld={row['gt_bld_pct']:.1f}% | "
                f"Tree={row['gt_tree_pct']:.1f}% | LowV={row['gt_lowveg_pct']:.1f}%"
            ),
        }
    )
    for b_name in branch_names:
        pred_patch = branch_tile_masks[b_name][tile_id][y0 : y0 + crop_size, x0 : x0 + crop_size]
        pred_color = mask_id_to_rgb(pred_patch)
        m = row["metrics"][b_name]
        panels.append(
            {
                "kind": "mask",
                "img": pred_color,
                "title": (
                    f"{b_name}\nmIoU5={m['miou5']:.1f}% | "
                    f"Bld={m['bld_iou']:.1f}% (BIoU={m['bld_biou']:.1f}%)"
                ),
            }
        )

    # Tự động chia hàng cân đối với tối đa max_cols cột/hàng (mặc định 4)
    n_panels = len(panels)
    eff_max_cols = max(1, int(max_cols))
    n_rows = math.ceil(n_panels / eff_max_cols)
    n_cols = math.ceil(n_panels / n_rows)

    fig_w = 4.6 * n_cols
    fig_h = 4.8 * n_rows + 1.35
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    axes_flat = axes.ravel()

    for idx, panel in enumerate(panels):
        ax = axes_flat[idx]
        if panel["kind"] == "height":
            im_h = ax.imshow(panel["img"], cmap=panel["cmap"], vmin=0.0, vmax=25.0)
            fig.colorbar(im_h, ax=ax, fraction=0.044, pad=0.025)
        else:
            ax.imshow(panel["img"])
        ax.set_title(panel["title"], fontsize=10.0, fontweight="bold", pad=8)
        ax.axis("off")

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    # Chú thích màu 6 lớp ISPRS ở đáy hình
    legend_handles = [
        mpatches.Patch(
            facecolor=tuple(c / 255.0 for c in cls["rgb"]),
            edgecolor="black",
            linewidth=0.6,
            label=f"{cls['id']}: {cls['name']}",
        )
        for cls in POTSDAM_CLASSES
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=6,
        fontsize=9.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(
        f"[{rank_label}] {stem} | ΔmIoU5={row['delta_miou5']:+.2f}% | "
        f"ΔBldIoU={row['delta_bld_iou']:+.2f}% | ΔBldBIoU={row['delta_bld_biou']:+.2f}% | "
        f"Fix(Tree↔LowV)={row['fix_tree_lowveg_px']:,} px",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
    )

    # Căn lề tường minh theo số hàng để không bao giờ bị đè tiêu đề lên hàng trên
    top_margin = 0.86 if n_rows == 1 else (0.90 if n_rows == 2 else 0.92)
    bottom_margin = 0.11 if n_rows == 1 else (0.075 if n_rows == 2 else 0.055)
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=top_margin,
        bottom=bottom_margin,
        wspace=0.10,
        hspace=0.24,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def parse_branch_arg(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(
            f"Tham số --branch phải có dạng 'TênNhánh=ĐườngDẫn', nhận được: '{spec}'"
        )
    name, path_str = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Tên nhánh không được rỗng trong: '{spec}'")
    return name, resolve_stitch_dir(path_str.strip())


def main():
    parser = argparse.ArgumentParser(
        description="Tự động lọc các mảnh Test khó (2.016 mảnh) và xuất ảnh ghép so sánh giữa các nhánh mô hình (CPU-only)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_PROJECT_ROOT / "configs" / "potsdam_38tiles_split.json"),
        help="File cấu hình chia tập 38 bình đồ (mặc định: configs/potsdam_38tiles_split.json)",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(_PROJECT_ROOT / "data" / "potsdam_512"),
        help="Thư mục đệm chứa test/{images,masks,dsm,ndsm}",
    )
    parser.add_argument(
        "--branch",
        action="append",
        required=True,
        help="Khai báo từng nhánh dạng 'Tên=ĐườngDẫn' (lặp lại nhiều lần, tối thiểu 2 nhánh)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Tên nhánh cơ sở để tính mức cải thiện (mặc định: nhánh --branch đầu tiên)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Tên nhánh mục tiêu cần đánh giá mức cải thiện (mặc định: nhánh --branch cuối cùng)",
    )
    parser.add_argument(
        "--dsm_branch",
        type=str,
        default=None,
        help="Tên nhánh RGB+DSM (tùy chọn) để lọc thêm nhóm mảnh target vượt trội hơn DSM",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(_PROJECT_ROOT / "experiments" / "hard_patches_comparison"),
        help="Thư mục xuất ảnh so sánh, file CSV và JSON tổng hợp",
    )
    parser.add_argument(
        "--crop_size",
        type=int,
        default=1024,
        help="Kích thước mảnh cắt so sánh (mặc định: 1024x1024; truyền 512 để dùng mảnh 512x512)",
    )
    parser.add_argument(
        "--crop_stride",
        type=int,
        default=None,
        help="Bước trượt cắt mảnh (mặc định: 1000 cho crop_size=1024, hoặc 500 cho 512)",
    )
    parser.add_argument(
        "--max_cols",
        type=int,
        default=4,
        help="Số ô tối đa trên mỗi hàng khi vẽ hình so sánh (mặc định: 4)",
    )
    parser.add_argument(
        "--tiles",
        nargs="+",
        default=None,
        help="Chỉ lọc trên các bình đồ cụ thể (ví dụ: --tiles 5_15 6_15; mặc định quét cả 14 bình đồ Test)",
    )
    parser.add_argument("--top_k", type=int, default=5, help="Số mảnh xuất ra cho mỗi nhóm tiêu chí (mặc định: 5)")
    parser.add_argument("--min_bld_pct", type=float, default=10.0, help="Tỷ lệ tối thiểu lớp Building (%%)")
    parser.add_argument("--min_tree_pct", type=float, default=8.0, help="Tỷ lệ tối thiểu lớp Tree (%%)")
    parser.add_argument("--min_lowveg_pct", type=float, default=5.0, help="Tỷ lệ tối thiểu lớp Low vegetation (%%)")
    parser.add_argument("--min_classes", type=int, default=4, help="Số lớp tối thiểu xuất hiện (>=1%% diện tích)")
    parser.add_argument(
        "--max_per_tile",
        type=int,
        default=2,
        help="Tối đa số mảnh lấy từ cùng 1 bình đồ trong mỗi nhóm Top-K (0 = không giới hạn)",
    )
    parser.add_argument(
        "--show_height",
        type=str,
        choices=["auto", "ndsm", "dsm", "none"],
        default="auto",
        help="Hiển thị thêm cột độ cao nDSM/DSM trong ảnh so sánh (mặc định: auto)",
    )
    args = parser.parse_args()

    if len(args.branch) < 2:
        raise ValueError("Cần truyền ít nhất 2 nhánh --branch để so sánh (ví dụ RGB và RGB+nDSM).")

    branches: List[Tuple[str, Path]] = [parse_branch_arg(spec) for spec in args.branch]
    branch_names = [b[0] for b in branches]

    base_name = args.baseline if args.baseline else branch_names[0]
    target_name = args.target if args.target else branch_names[-1]
    if base_name not in branch_names:
        raise ValueError(f"--baseline '{base_name}' không nằm trong danh sách nhánh: {branch_names}")
    if target_name not in branch_names:
        raise ValueError(f"--target '{target_name}' không nằm trong danh sách nhánh: {branch_names}")
    if args.dsm_branch and args.dsm_branch not in branch_names:
        raise ValueError(f"--dsm_branch '{args.dsm_branch}' không nằm trong danh sách nhánh: {branch_names}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    all_test_tiles: List[str] = cfg["splits"]["test"]
    if args.tiles:
        invalid_tiles = [t for t in args.tiles if t not in all_test_tiles]
        if invalid_tiles:
            raise ValueError(f"Mã bình đồ không nằm trong tập Test: {invalid_tiles} (hợp lệ: {all_test_tiles})")
        test_tiles = list(args.tiles)
    else:
        test_tiles = all_test_tiles

    grid_offsets: List[int] = cfg["grid_offsets"]
    cache_patch_size: int = int(cfg["patch_size"])
    tile_size: int = int(cfg.get("tile_size", 6000))
    crop_size: int = int(args.crop_size)
    if args.crop_stride is not None:
        crop_stride = int(args.crop_stride)
    elif crop_size == cache_patch_size:
        crop_stride = 500
    else:
        crop_stride = max(1, crop_size - 24)
    crop_offsets = (
        grid_offsets
        if (crop_size == cache_patch_size and args.crop_stride is None)
        else build_crop_offsets(tile_size, crop_size, crop_stride)
    )

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print(f"LỌC TỰ ĐỘNG MẢNH TEST KHÓ ({crop_size}x{crop_size}) & XUẤT HÌNH SO SÁNH ĐA NHÁNH (CPU-ONLY)")
    print("=" * 88)
    for b_name, b_dir in branches:
        print(f"- Nhánh [{b_name:<20}] -> {b_dir}")
    print(f"- So sánh chính : '{target_name}' vs '{base_name}'")
    if args.dsm_branch:
        print(f"- So sánh thêm  : '{target_name}' vs '{args.dsm_branch}'")
    print(
        f"- Lưới cắt mảnh : {crop_size}x{crop_size} (stride={crop_stride}, {len(crop_offsets)}x{len(crop_offsets)}="
        f"{len(crop_offsets)**2} mảnh/tấm) | {len(test_tiles)} bình đồ | Bố cục tối đa {args.max_cols} ô/hàng"
    )
    print(
        f"- Lọc Tầng 1    : Building >= {args.min_bld_pct}%, Tree >= {args.min_tree_pct}%, "
        f"LowVeg >= {args.min_lowveg_pct}%, >= {args.min_classes} lớp"
    )
    print("=" * 88)

    # Nạp sẵn bình đồ dự đoán 6000x6000 theo từng nhánh và ghép GT 6000x6000 từ cache 512x512
    branch_tile_masks: Dict[str, Dict[str, np.ndarray]] = {b_name: {} for b_name in branch_names}
    for b_name, b_dir in branches:
        for tid in test_tiles:
            mask_p = find_tile_id_mask(b_dir, tid)
            branch_tile_masks[b_name][tid] = np.array(Image.open(mask_p).convert("L"), dtype=np.uint8)

    gt_tile_masks: Dict[str, np.ndarray] = {}
    for tid in test_tiles:
        gt_full = assemble_tile_gt_mask(
            data_root=data_root,
            tile_id=tid,
            grid_offsets=grid_offsets,
            cache_patch_size=cache_patch_size,
            tile_size=tile_size,
        )
        if gt_full is not None:
            gt_tile_masks[tid] = gt_full

    candidate_rows: List[dict] = []
    total_scanned = 0

    for tid in test_tiles:
        if tid not in gt_tile_masks:
            continue
        gt_full = gt_tile_masks[tid]
        for r_idx, y0 in enumerate(crop_offsets):
            for c_idx, x0 in enumerate(crop_offsets):
                stem = f"potsdam_{tid}_r{r_idx:02d}_c{c_idx:02d}_y{y0:04d}_x{x0:04d}_{crop_size}px"
                total_scanned += 1

                gt = gt_full[y0 : y0 + crop_size, x0 : x0 + crop_size]
                valid = (gt >= 0) & (gt < 6)
                n_valid = int(np.sum(valid))
                if n_valid == 0:
                    continue

                counts = np.bincount(gt[valid], minlength=6)
                pcts = (counts / n_valid) * 100.0

                # Tầng 1: Lọc nội dung mảnh đủ đa dạng & có các đối tượng trọng tâm
                num_present = int(np.sum(pcts >= 1.0))
                if (
                    pcts[1] < args.min_bld_pct
                    or pcts[3] < args.min_tree_pct
                    or pcts[2] < args.min_lowveg_pct
                    or num_present < args.min_classes
                ):
                    continue

                # Tầng 2: Tính IoU, Building BIoU và lỗi mục tiêu cho từng nhánh
                metrics_per_branch: Dict[str, Dict[str, float]] = {}
                for b_name in branch_names:
                    pred_p = branch_tile_masks[b_name][tid][y0 : y0 + crop_size, x0 : x0 + crop_size]
                    m = compute_patch_iou_metrics(pred_p, gt)
                    m["bld_biou"] = compute_class_biou(pred_p, gt, class_id=1, radius=5)
                    metrics_per_branch[b_name] = m

                pred_base = branch_tile_masks[base_name][tid][y0 : y0 + crop_size, x0 : x0 + crop_size]
                pred_target = branch_tile_masks[target_name][tid][y0 : y0 + crop_size, x0 : x0 + crop_size]
                fixes = compute_targeted_error_fixes(pred_base, pred_target, gt)

                m_base = metrics_per_branch[base_name]
                m_target = metrics_per_branch[target_name]
                delta_miou5 = round(m_target["miou5"] - m_base["miou5"], 2)
                delta_bld_iou = round(m_target["bld_iou"] - m_base["bld_iou"], 2)
                delta_bld_biou = round(m_target["bld_biou"] - m_base["bld_biou"], 2)
                delta_vs_dsm = (
                    round(m_target["miou5"] - metrics_per_branch[args.dsm_branch]["miou5"], 2)
                    if args.dsm_branch
                    else 0.0
                )

                candidate_rows.append(
                    {
                        "stem": stem,
                        "tile_id": tid,
                        "y0": y0,
                        "x0": x0,
                        "gt_bld_pct": round(float(pcts[1]), 2),
                        "gt_tree_pct": round(float(pcts[3]), 2),
                        "gt_lowveg_pct": round(float(pcts[2]), 2),
                        "gt_car_pct": round(float(pcts[4]), 2),
                        "num_classes": num_present,
                        "delta_miou5": delta_miou5,
                        "delta_bld_iou": delta_bld_iou,
                        "delta_bld_biou": delta_bld_biou,
                        "delta_vs_dsm_miou5": delta_vs_dsm,
                        "fix_tree_lowveg_px": fixes["fix_tree_lowveg_px"],
                        "fix_bld_imp_tree_px": fixes["fix_bld_imp_tree_px"],
                        "metrics": metrics_per_branch,
                    }
                )

    print(f"[SCAN] Đã quét {total_scanned} mảnh Test -> {len(candidate_rows)} mảnh đạt tiêu chí Tầng 1.")
    if not candidate_rows:
        print("[WARN] Không có mảnh nào đạt ngưỡng lọc Tầng 1. Hãy giảm --min_bld_pct / --min_tree_pct.")
        return

    # 1. Xuất toàn bộ danh sách ứng viên ra CSV để dễ soi bằng Excel
    csv_path = out_dir / "all_candidate_patches.csv"
    fieldnames = [
        "stem",
        "tile_id",
        "gt_bld_pct",
        "gt_tree_pct",
        "gt_lowveg_pct",
        "gt_car_pct",
        "delta_miou5",
        "delta_bld_iou",
        "delta_bld_biou",
        "delta_vs_dsm_miou5",
        "fix_tree_lowveg_px",
        "fix_bld_imp_tree_px",
    ]
    for b_name in branch_names:
        fieldnames.extend([f"{b_name}_miou5", f"{b_name}_bld_iou", f"{b_name}_bld_biou"])

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(candidate_rows, key=lambda x: x["delta_miou5"], reverse=True):
            flat = {k: r[k] for k in fieldnames[:12]}
            for b_name in branch_names:
                flat[f"{b_name}_miou5"] = r["metrics"][b_name]["miou5"]
                flat[f"{b_name}_bld_iou"] = r["metrics"][b_name]["bld_iou"]
                flat[f"{b_name}_bld_biou"] = r["metrics"][b_name]["bld_biou"]
            writer.writerow(flat)

    # 2. Chọn Top-K cho từng nhóm tiêu chí & vẽ hình so sánh
    categories = [
        ("top_overall_gain", "Top ΔmIoU5", lambda r: r["delta_miou5"]),
        (
            "top_building_gain",
            "Top Building IoU+BIoU",
            lambda r: r["delta_bld_iou"] + 0.5 * r["delta_bld_biou"],
        ),
        ("top_tree_lowveg_fix", "Top Fix Tree↔LowVeg", lambda r: r["fix_tree_lowveg_px"]),
    ]
    if args.dsm_branch:
        categories.append(
            ("top_ndsm_vs_dsm", f"Top {target_name} vs {args.dsm_branch}", lambda r: r["delta_vs_dsm_miou5"])
        )

    summary_json: Dict[str, List[dict]] = {}
    for folder_name, label, key_fn in categories:
        top_rows = select_top_k_diverse(
            candidate_rows,
            key_fn=key_fn,
            top_k=args.top_k,
            max_per_tile=args.max_per_tile,
        )
        summary_json[folder_name] = top_rows
        cat_dir = out_dir / folder_name
        print(f"\n>>> [{label}] (Top {len(top_rows)} mảnh -> {cat_dir}):")
        for rank, row in enumerate(top_rows, 1):
            img_out = cat_dir / f"rank{rank:02d}_{row['stem']}.png"
            render_comparison_figure(
                row=row,
                data_root=data_root,
                branch_names=branch_names,
                branch_tile_masks=branch_tile_masks,
                gt_tile_masks=gt_tile_masks,
                grid_offsets=grid_offsets,
                cache_patch_size=cache_patch_size,
                crop_size=crop_size,
                max_cols=args.max_cols,
                show_height=args.show_height,
                save_path=img_out,
                rank_label=f"{label} #{rank}",
            )
            print(
                f"  #{rank:02d} {row['stem']} | ΔmIoU5={row['delta_miou5']:+.2f}% | "
                f"ΔBldIoU={row['delta_bld_iou']:+.2f}% (ΔBIoU={row['delta_bld_biou']:+.2f}%) | "
                f"Fix(Tree↔LowV)={row['fix_tree_lowveg_px']:,} px"
            )

    summary_path = out_dir / "selected_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print(f"[DONE] Đã xuất bảng CSV tại : {csv_path}")
    print(f"[DONE] Đã xuất JSON tại     : {summary_path}")
    print(f"[DONE] Thư mục hình so sánh : {out_dir}")
    print("=" * 88)


if __name__ == "__main__":
    main()
