"""
Module nạp dữ liệu đa phương thức (Ảnh trực giao 3 kênh RGB + Bản đồ bề mặt số DSM)
và mặt nạ phân đoạn 6 lớp của bộ dữ liệu ISPRS Potsdam (512x512).

Tuân thủ 100% Mục 1 và Mục 4 của MOC_THUC_NGHIEM_BASELINE_RGB.md & PLAN_UNET_R34_RGB_DSM.md:
- Nhánh RGB: Chuẩn hóa Z-Score theo thống kê ImageNet-1K.
- Nhánh DSM: Chuẩn hóa cục bộ bất biến địa hình (Local Terrain-Invariant 3-Channel Representation):
    1. Kênh 0 (Local Relative Height): Độ cao tương đối so với nền đất cục bộ (phân vị P2).
    2. Kênh 1 (Local Patch Z-Score)  : Tương phản cấu trúc độ cao nội bộ mảnh.
    3. Kênh 2 (Gradient Magnitude)   : Độ lớn độ dốc bề mặt ||∇D||_2 (bất biến dấu khi lật/xoay).
- Tăng cường dữ liệu đồng bộ (Synchronized Nadir Augmentation):
    + Lật ngang (p=0.5), Lật dọc (p=0.5), Xoay góc vuông k*90° áp dụng đồng thời lên (RGB, DSM, Mask).
    + Photometric Color Jitter (p=0.5, [0.85, 1.15]) chỉ áp dụng lên nhánh RGB.
"""

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, POTSDAM_CLASSES, POTSDAM_PALETTE, mask_id_to_rgb


def compute_dsm_1ch_rel_height(dsm_np: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi mảnh độ cao DSM thô (H, W) kiểu float32 (đơn vị: mét)
    sang biểu diễn 1 kênh độ cao tương đối cục bộ bất biến địa hình (1, H, W) kiểu float32:
      - Khử độ lệch cao độ nền địa hình tuyệt đối giữa các bình đồ bằng phân vị P2 cục bộ.
      - Cắt ngưỡng vật lý [0, 30]m và đưa về thang [-1.0, +2.0] đồng thang đo với RGB ImageNet Z-Score.
    Dùng cho kiến trúc Early Fusion 4 kênh (SegFormer MiT-B2 RGB + DSM) và làm Kênh 0 của bản 3 kênh.
    """
    dsm = np.nan_to_num(dsm_np.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p2 = float(np.percentile(dsm, 2.0))
    rel_height = np.clip(dsm - p2, 0.0, 30.0)
    ch0_rel = (rel_height / 10.0) - 1.0  # Dải giá trị xấp xỉ [-1.0, +2.0]
    return ch0_rel[np.newaxis, :, :].astype(np.float32)


def compute_dsm_3ch_features(dsm_np: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi mảnh độ cao DSM thô (H, W) kiểu float32 (đơn vị: mét)
    sang biểu diễn hình học 3 kênh bất biến địa hình (3, H, W) kiểu float32:
      - Kênh 0: Độ cao tương đối cục bộ ước lượng (D - P2), khử độ lệch địa hình tuyệt đối giữa các bình đồ.
      - Kênh 1: Chuẩn hóa Z-Score cục bộ trong mảnh (D - mean) / max(std, 0.5m).
      - Kênh 2: Độ lớn Gradient bề mặt ||∇D||_2 = sqrt((dx)^2 + (dy)^2), làm nổi bật biên tường tòa nhà,
                tán cây, xe hơi và hoàn toàn bất biến dấu khi xoay/lật ảnh.
    """
    dsm = np.nan_to_num(dsm_np.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # 1. Kênh 0: Độ cao tương đối so với nền mặt đất cục bộ (phân vị 2%)
    ch0_rel = compute_dsm_1ch_rel_height(dsm)[0]

    # 2. Kênh 1: Chuẩn hóa Z-Score cục bộ trên mảnh
    mean_d = float(np.mean(dsm))
    std_d = max(float(np.std(dsm)), 0.5)
    ch1_z = np.clip((dsm - mean_d) / std_d, -3.0, 3.0) / 1.5  # Dải giá trị [-2.0, +2.0]

    # 3. Kênh 2: Độ lớn Gradient hình học bề mặt ||∇D||_2
    dy, dx = np.gradient(dsm)
    grad_mag = np.sqrt(dx * dx + dy * dy)
    ch2_grad = np.clip(grad_mag, 0.0, 3.0) - 0.5  # Dải giá trị [-0.5, +2.5]

    features_3ch = np.stack([ch0_rel, ch1_z, ch2_grad], axis=0).astype(np.float32)
    return features_3ch


class PotsdamRGBDSMDataset(Dataset):
    """
    Dataset đa phương thức cho Nhánh RGB + DSM (Dual-Encoder U-Net ResNet-34):
    - Đầu vào:
        + Ảnh trực giao RGB (512x512x3) từ data/potsdam_512/<split>/images/*.jpg
        + Mảnh độ cao DSM (512x512) từ data/potsdam_512/<split>/dsm/*.npy
        + Mặt nạ nhãn 6 lớp (512x512) từ data/potsdam_512/<split>/masks/*.png
    - Đầu ra:
        + 'pixel_values': Tensor (3, 512, 512) float32 đã chuẩn hóa ImageNet.
        + 'dsm_values'  : Tensor (3, 512, 512) float32 biểu diễn hình học DSM cục bộ.
        + 'labels'      : Tensor (512, 512) int64 chứa chỉ số lớp {0..5, 255}.
        + 'name'        : Tên định danh mảnh cắt.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        is_train: bool = True,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
        dsm_channels: int = 3,
    ):
        super().__init__()
        if dsm_channels not in (1, 3):
            raise ValueError(f"dsm_channels chỉ hỗ trợ 1 hoặc 3, nhận được: {dsm_channels}")
        self.root_dir = Path(root_dir)
        self.split = split
        self.is_train = is_train
        self.mean = mean
        self.std = std
        self.dsm_channels = dsm_channels

        self.img_dir = self.root_dir / split / "images"
        self.dsm_dir = self.root_dir / split / "dsm"
        self.msk_dir = self.root_dir / split / "masks"

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh RGB: {self.img_dir}")
        if not self.dsm_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục độ cao DSM: {self.dsm_dir}")
        if not self.msk_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục nhãn Mask: {self.msk_dir}")

        self.img_paths = sorted(
            list(self.img_dir.glob("*.jpg"))
            + list(self.img_dir.glob("*.png"))
            + list(self.img_dir.glob("*.tif"))
        )

        self.samples = []
        for img_p in self.img_paths:
            stem = img_p.stem
            msk_p = self.msk_dir / f"{stem}.png"
            if not msk_p.exists():
                msk_p = self.msk_dir / f"{stem}.tif"

            dsm_p = self.dsm_dir / f"{stem}.npy"
            if not dsm_p.exists():
                dsm_p = self.dsm_dir / f"{stem}.tif"

            if msk_p.exists() and dsm_p.exists():
                self.samples.append((img_p, dsm_p, msk_p, stem))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"Không tìm thấy bộ ba (RGB, DSM, Mask) nào trong {self.root_dir / split}. "
                f"Hãy chạy scripts/prepare_potsdam_dsm_cache.py trước."
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_dsm_patch(dsm_path: Path) -> np.ndarray:
        if dsm_path.suffix.lower() == ".npy":
            return np.load(dsm_path).astype(np.float32)
        return np.array(Image.open(dsm_path), dtype=np.float32)

    def _apply_synchronized_nadir_augmentations(
        self,
        rgb_np: np.ndarray,
        dsm_np: np.ndarray,
        msk_np: np.ndarray,
    ) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
        """
        Tăng cường dữ liệu đồng bộ cho ảnh trực giao nhìn từ đỉnh (Mục 4.2):
        1. Lật ngang ngẫu nhiên (p = 0.5) đồng thời trên (RGB, DSM, Mask).
        2. Lật dọc ngẫu nhiên (p = 0.5) đồng thời trên (RGB, DSM, Mask).
        3. Xoay góc vuông ngẫu nhiên k * 90° (k in {0, 1, 2, 3}) đồng thời trên (RGB, DSM, Mask).
        4. Photometric Color Jitter (p = 0.5, [0.85, 1.15]) CHỈ áp dụng trên ảnh RGB.
        """
        # 1. Random Horizontal Flip (lật theo trục ngang - cột)
        if random.random() < 0.5:
            rgb_np = np.fliplr(rgb_np)
            dsm_np = np.fliplr(dsm_np)
            msk_np = np.fliplr(msk_np)

        # 2. Random Vertical Flip (lật theo trục dọc - hàng)
        if random.random() < 0.5:
            rgb_np = np.flipud(rgb_np)
            dsm_np = np.flipud(dsm_np)
            msk_np = np.flipud(msk_np)

        # 3. Random 90-Degree Rotation (k in {0, 1, 2, 3})
        k = random.randint(0, 3)
        if k > 0:
            rgb_np = np.rot90(rgb_np, k=k, axes=(0, 1))
            dsm_np = np.rot90(dsm_np, k=k, axes=(0, 1))
            msk_np = np.rot90(msk_np, k=k, axes=(0, 1))

        rgb_pil = Image.fromarray(np.ascontiguousarray(rgb_np), mode="RGB")

        # 4. Photometric Color Jitter (chỉ tác động lên RGB, giữ nguyên độ cao DSM và nhãn Mask)
        if random.random() < 0.5:
            b_factor = random.uniform(0.85, 1.15)
            c_factor = random.uniform(0.85, 1.15)
            s_factor = random.uniform(0.85, 1.15)
            rgb_pil = TF.adjust_brightness(rgb_pil, b_factor)
            rgb_pil = TF.adjust_contrast(rgb_pil, c_factor)
            rgb_pil = TF.adjust_saturation(rgb_pil, s_factor)

        return rgb_pil, np.ascontiguousarray(dsm_np), np.ascontiguousarray(msk_np)

    def __getitem__(self, idx: int) -> dict:
        img_path, dsm_path, msk_path, stem = self.samples[idx]

        rgb_pil = Image.open(img_path).convert("RGB")
        dsm_np = self._load_dsm_patch(dsm_path)
        msk_np = np.array(Image.open(msk_path).convert("L"), dtype=np.uint8)

        if self.is_train:
            rgb_np = np.array(rgb_pil, dtype=np.uint8)
            rgb_pil, dsm_np, msk_np = self._apply_synchronized_nadir_augmentations(rgb_np, dsm_np, msk_np)

        # Chuẩn hóa nhánh RGB theo thống kê ImageNet-1K
        img_tensor = TF.to_tensor(rgb_pil)
        img_tensor = TF.normalize(img_tensor, mean=self.mean, std=self.std)

        # Tính biểu diễn hình học bất biến địa hình cho nhánh DSM (1 kênh cho Early Fusion hoặc 3 kênh cho Dual-Encoder)
        if self.dsm_channels == 1:
            dsm_feat = compute_dsm_1ch_rel_height(dsm_np)
        else:
            dsm_feat = compute_dsm_3ch_features(dsm_np)
        dsm_tensor = torch.from_numpy(dsm_feat)

        # Mặt nạ nhãn int64 (H, W)
        msk_tensor = torch.from_numpy(msk_np.astype(np.int64))

        return {
            "pixel_values": img_tensor,
            "dsm_values": dsm_tensor,
            "labels": msk_tensor,
            "name": stem,
        }


def build_rgb_dsm_dataloaders(
    data_root: str | Path,
    batch_size: int = 8,
    num_workers: int = 4,
    dsm_channels: int = 3,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Khởi tạo bộ 3 DataLoader đa phương thức RGB + DSM (hỗ trợ dsm_channels=1 hoặc 3)."""
    train_ds = PotsdamRGBDSMDataset(data_root, split="train", is_train=True, dsm_channels=dsm_channels)
    val_ds = PotsdamRGBDSMDataset(data_root, split="val", is_train=False, dsm_channels=dsm_channels)
    test_ds = PotsdamRGBDSMDataset(data_root, split="test", is_train=False, dsm_channels=dsm_channels)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
