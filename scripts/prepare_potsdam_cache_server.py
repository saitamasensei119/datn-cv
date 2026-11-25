"""
Script cắt sẵn 5.472 mảnh 512x512 (2.592 Train / 864 Val / 2.016 Test) từ toàn bộ 38 bình đồ
ISPRS Potsdam (6000x6000) ra thư mục đệm trên Server GPU (~/datct/data/potsdam_512).

Tuân thủ 100% quy chuẩn tại Mục 1 của MOC_THUC_NGHIEM_BASELINE_RGB.md (Nâng cấp Full Benchmark 38 bình đồ):
- Cấu hình chia tập mặc định: configs/potsdam_38tiles_split.json (18 Train / 6 Val / 14 Test)
- Hỗ trợ tự động đồng bộ danh sách 18/6/14 với thư mục rasters/{train,val,test} của mô hình DSM2DTM trên Server (nếu có)
- Lưới tọa độ 12x12 = 144 mảnh/bình đồ:
  grid_offsets = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]
- Mã hóa nhãn màu RGB sang chỉ số lớp 1 kênh (0..5) bằng phép dịch bit 3-bit (>128) + LUT (giải mã sạch 100% cả tấm 4_12)
- Tự động dọn sạch mảnh cũ khi chuyển từ cấu hình 12 tấm lên 38 tấm để tránh lẫn bình đồ giữa Train và Test
- Lưu ảnh RGB dạng .jpg (quality=96, subsampling=0) và mặt nạ dạng .png 1 kênh (mode="L")
"""

import argparse
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

# Cho phép đọc bình đồ gốc kích thước lớn (6000x6000 = 36MP)
Image.MAX_IMAGE_PIXELS = None


def rgb_to_mask_id(rgb_arr: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi mảng nhãn màu RGB (H, W, 3) của ISPRS Potsdam
    sang mặt nạ chỉ số lớp 1 kênh uint8 (H, W) có giá trị từ 0 đến 5.

    Quy ước màu ISPRS Potsdam (Mục 1.3 - MOC_THUC_NGHIEM_BASELINE_RGB.md):
      0: Impervious surfaces -> (255, 255, 255) -> bit (1, 1, 1) = 7
      1: Building            -> (  0,   0, 255) -> bit (0, 0, 1) = 1
      2: Low vegetation      -> (  0, 255, 255) -> bit (0, 1, 1) = 3
      3: Tree                -> (  0, 255,   0) -> bit (0, 1, 0) = 2
      4: Car                 -> (255, 255,   0) -> bit (1, 1, 0) = 6
      5: Clutter/background  -> (255,   0,   0) -> bit (1, 0, 0) = 4
    """
    r_bit = (rgb_arr[:, :, 0] > 128).astype(np.uint8)
    g_bit = (rgb_arr[:, :, 1] > 128).astype(np.uint8)
    b_bit = (rgb_arr[:, :, 2] > 128).astype(np.uint8)
    bit_code = (r_bit << 2) | (g_bit << 1) | b_bit

    lut = np.full(8, 255, dtype=np.uint8)
    lut[7] = 0  # (255, 255, 255) - Impervious surfaces
    lut[1] = 1  # (  0,   0, 255) - Building
    lut[3] = 2  # (  0, 255, 255) - Low vegetation
    lut[2] = 3  # (  0, 255,   0) - Tree
    lut[6] = 4  # (255, 255,   0) - Car
    lut[4] = 5  # (255,   0,   0) - Clutter/background
    lut[0] = 5  # (  0,   0,   0) - Điểm ảnh đen viền -> gán vào Clutter/background

    return lut[bit_code]


def maybe_sync_splits_from_server_rasters(cfg: Dict, project_root: Path) -> Dict:
    """
    Nếu trên Server (/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/{train,val,test})
    đã có sẵn cấu trúc chia tập 18 Train / 6 Val / 14 Test của mô hình DSM2DTM,
    tự động đồng bộ danh sách tile_id 1-1 để tránh rò rỉ dữ liệu giữa 2 giai đoạn.
    """
    candidate_rasters = [
        project_root / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
        Path("/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters"),
        Path.home() / "datct" / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
        Path.home() / "hailm" / "dsm2dtm" / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
    ]
    pattern = re.compile(r"potsdam_0?(\d+)_0?(\d+)")

    for r_root in candidate_rasters:
        if not r_root.exists():
            continue
        discovered: Dict[str, List[str]] = {}
        for sp in ["train", "val", "test"]:
            sp_dir = r_root / sp / "dsm"
            if not sp_dir.exists():
                sp_dir = r_root / sp / "ndsm"
            if not sp_dir.exists():
                break
            tids = []
            for tif_p in sorted(sp_dir.glob("*.tif")):
                m = pattern.search(tif_p.stem)
                if m:
                    tid = f"{int(m.group(1))}_{int(m.group(2))}"
                    if tid not in tids:
                        tids.append(tid)
            discovered[sp] = tids

        if (
            len(discovered.get("train", [])) == 18
            and len(discovered.get("val", [])) == 6
            and len(discovered.get("test", [])) == 14
        ):
            if discovered != cfg["splits"]:
                print(f"[AUTO-SYNC] Đồng bộ danh sách 18/6/14 bình đồ trực tiếp từ: {r_root}")
                cfg["splits"] = discovered
            break
    return cfg


def process_single_tile(
    tile_id: str,
    split_name: str,
    raw_dir: Path,
    out_dir: Path,
    grid_offsets: list[int],
    patch_size: int = 512,
    num_threads: int = 8,
) -> dict:
    """Đọc 1 cặp bình đồ 6000x6000 (.tif), cắt thành 144 mảnh 512x512 và lưu vào thư mục đệm."""
    img_path = raw_dir / "Images" / f"top_potsdam_{tile_id}_RGB.tif"
    lbl_path = raw_dir / "Labels" / f"top_potsdam_{tile_id}_label.tif"

    if not img_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh RGB: {img_path}")
    if not lbl_path.exists():
        raise FileNotFoundError(f"Không tìm thấy nhãn Label: {lbl_path}")

    img_out_dir = out_dir / split_name / "images"
    msk_out_dir = out_dir / split_name / "masks"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    msk_out_dir.mkdir(parents=True, exist_ok=True)

    img_full = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    lbl_rgb_full = np.array(Image.open(lbl_path).convert("RGB"), dtype=np.uint8)

    mask_full = rgb_to_mask_id(lbl_rgb_full)
    class_counts = np.bincount(mask_full.ravel(), minlength=6)[:6].tolist()

    tasks = []
    for row_idx, y0 in enumerate(grid_offsets):
        for col_idx, x0 in enumerate(grid_offsets):
            y1 = y0 + patch_size
            x1 = x0 + patch_size

            patch_name = f"potsdam_{tile_id}_r{row_idx:02d}_c{col_idx:02d}_y{y0:04d}_x{x0:04d}"
            img_patch = img_full[y0:y1, x0:x1, :]
            msk_patch = mask_full[y0:y1, x0:x1]

            img_save_path = img_out_dir / f"{patch_name}.jpg"
            msk_save_path = msk_out_dir / f"{patch_name}.png"
            tasks.append((img_patch, msk_patch, img_save_path, msk_save_path))

    def _save_pair(item):
        ip, mp, ipath, mpath = item
        Image.fromarray(ip, mode="RGB").save(ipath, format="JPEG", quality=96, subsampling=0)
        Image.fromarray(mp, mode="L").save(mpath, format="PNG", compress_level=3)

    with ThreadPoolExecutor(max_workers=num_threads) as ex:
        list(ex.map(_save_pair, tasks))

    return {
        "tile_id": tile_id,
        "split": split_name,
        "num_patches": len(tasks),
        "class_pixel_counts": class_counts,
    }


def resolve_raw_potsdam_dir(project_root: Path, user_raw_dir: Optional[str]) -> Path:
    """Tự động dò tìm thư mục chứa Images/ và Labels/ trên Server (~/datct/datasets/Potsdam) hoặc Local."""
    if user_raw_dir:
        p = Path(user_raw_dir)
        if p.exists():
            return p
    candidates = [
        project_root / "datasets" / "Potsdam",
        project_root / "Potsdam",
        Path("/home/work2/datct/datasets/Potsdam"),
        Path.home() / "datct" / "datasets" / "Potsdam",
    ]
    for c in candidates:
        if (c / "Images").exists() and (c / "Labels").exists():
            return c
    raise FileNotFoundError(
        "Không tìm thấy thư mục Potsdam chứa Images/ và Labels/. "
        "Hãy truyền --raw_dir ~/datct/datasets/Potsdam"
    )


def prepare_cache(
    config_path: Path,
    raw_dir: Path,
    out_dir: Path,
    num_threads: int = 8,
    force: bool = False,
) -> Path:
    """Hàm cắt 5.472 mảnh (38 bình đồ: 18 Train / 6 Val / 14 Test) ra thư mục đệm out_dir."""
    project_root = config_path.resolve().parent.parent
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg = maybe_sync_splits_from_server_rasters(cfg, project_root)
    grid_offsets = cfg["grid_offsets"]
    patch_size = cfg["patch_size"]
    splits = cfg["splits"]
    patches_per_tile = len(grid_offsets) ** 2

    exp_train = len(splits["train"]) * patches_per_tile
    exp_val = len(splits["val"]) * patches_per_tile
    exp_test = len(splits["test"]) * patches_per_tile
    exp_total = exp_train + exp_val + exp_test

    summary_path = out_dir / "dataset_summary.json"
    if not force and summary_path.exists():
        n_train = len(list((out_dir / "train" / "images").glob("*.jpg"))) if (out_dir / "train" / "images").exists() else 0
        n_val = len(list((out_dir / "val" / "images").glob("*.jpg"))) if (out_dir / "val" / "images").exists() else 0
        n_test = len(list((out_dir / "test" / "images").glob("*.jpg"))) if (out_dir / "test" / "images").exists() else 0
        if n_train == exp_train and n_val == exp_val and n_test == exp_test:
            print(
                f"[CACHE READY] Đã có sẵn đủ {exp_total} mảnh "
                f"({exp_train} Train / {exp_val} Val / {exp_test} Test) tại: {out_dir}"
            )
            return out_dir

    # Dọn sạch thư mục images/ và masks/ cũ khi nâng cấp quy mô (ví dụ từ 12 tấm lên 38 tấm)
    for sp in ["train", "val", "test"]:
        for sub in ["images", "masks"]:
            target_sub = out_dir / sp / sub
            if target_sub.exists():
                shutil.rmtree(target_sub)
            target_sub.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=" * 78)
    print(f"CHUẨN BỊ BỘ ĐỆM {exp_total} MẢNH ISPRS POTSDAM (512x512) TRÊN SERVER GPU")
    print("=" * 78)
    print(f"- File cấu hình split : {config_path}")
    print(f"- Quy mô chia tập     : {len(splits['train'])} Train ({exp_train}) / {len(splits['val'])} Val ({exp_val}) / {len(splits['test'])} Test ({exp_test})")
    print(f"- Thư mục gốc Potsdam : {raw_dir}")
    print(f"- Thư mục đệm xuất ra : {out_dir}")
    print("-" * 78)

    summary = {
        "config": cfg,
        "splits_summary": {},
        "tiles_detail": [],
    }

    total_patches = 0
    for split_name in ["train", "val", "test"]:
        tile_list = splits[split_name]
        split_patches = 0
        split_class_pixels = np.zeros(6, dtype=np.int64)

        print(f"\n>>> Đang cắt tập [{split_name.upper()}] ({len(tile_list)} bình đồ: {', '.join(tile_list)})...")
        for idx, tile_id in enumerate(tile_list, 1):
            t_tile = time.time()
            res = process_single_tile(
                tile_id=tile_id,
                split_name=split_name,
                raw_dir=raw_dir,
                out_dir=out_dir,
                grid_offsets=grid_offsets,
                patch_size=patch_size,
                num_threads=num_threads,
            )
            dt = time.time() - t_tile
            split_patches += res["num_patches"]
            split_class_pixels += np.array(res["class_pixel_counts"], dtype=np.int64)
            summary["tiles_detail"].append(res)
            print(
                f"  [{idx:02d}/{len(tile_list):02d}] top_potsdam_{tile_id} -> "
                f"{res['num_patches']} mảnh 512x512 ({dt:.1f}s)"
            )

        total_patches += split_patches
        pcts = (split_class_pixels / split_class_pixels.sum() * 100.0).round(2).tolist()
        summary["splits_summary"][split_name] = {
            "num_tiles": len(tile_list),
            "num_patches": split_patches,
            "class_pixel_counts": split_class_pixels.tolist(),
            "class_percentages": pcts,
        }
        print(
            f"  => Hoàn tất [{split_name.upper()}]: {split_patches} mảnh | "
            f"Phân bố 6 lớp: Imp={pcts[0]}%, Bld={pcts[1]}%, LowV={pcts[2]}%, "
            f"Tree={pcts[3]}%, Car={pcts[4]}%, Clut={pcts[5]}%"
        )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print(f"HOÀN TẤT CẮT BỘ ĐỆM: {total_patches} cặp ảnh-nhãn tại {out_dir} ({time.time() - t0:.1f}s)")
    print("=" * 78)
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Cắt sẵn 5.472 mảnh 512x512 (38 bình đồ ISPRS Potsdam) ra thư mục đệm")
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--config",
        type=str,
        default=str(project_root / "configs" / "potsdam_38tiles_split.json"),
        help="Đường dẫn tới file potsdam_38tiles_split.json",
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Thư mục chứa Images/ và Labels/ (mặc định tự tìm trong datasets/Potsdam)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(project_root / "data" / "potsdam_512"),
        help="Thư mục đệm lưu 5.472 mảnh 512x512",
    )
    parser.add_argument("--threads", type=int, default=8, help="Số luồng ghi file song song")
    parser.add_argument("--force", action="store_true", help="Cắt đè lại kể cả khi bộ đệm đã tồn tại")
    args = parser.parse_args()

    raw_dir = resolve_raw_potsdam_dir(project_root, args.raw_dir)
    prepare_cache(
        config_path=Path(args.config),
        raw_dir=raw_dir,
        out_dir=Path(args.out_dir),
        num_threads=args.threads,
        force=args.force,
    )


if __name__ == "__main__":
    main()
