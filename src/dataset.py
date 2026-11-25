"""
Module nạp dữ liệu ảnh trực giao 3 kênh (R, G, B) ở không gian điểm ảnh
và mặt nạ phân đoạn 6 lớp của bộ dữ liệu ISPRS Potsdam (512x512).
"""

import os
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
import random


# Hằng số chuẩn hóa không gian điểm ảnh RGB theo khung xương SegFormer MiT-B2 (ImageNet-1K)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Định nghĩa 6 lớp chuẩn ISPRS Potsdam
POTSDAM_CLASSES = [
    {"id": 0, "name": "Impervious surfaces", "name_vi": "Đường/Bề mặt không thấm", "rgb": (255, 255, 255)},
    {"id": 1, "name": "Building", "name_vi": "Tòa nhà", "rgb": (0, 0, 255)},
    {"id": 2, "name": "Low vegetation", "name_vi": "Thảm thực vật thấp", "rgb": (0, 255, 255)},
    {"id": 3, "name": "Tree", "name_vi": "Cây cao", "rgb": (0, 255, 0)},
    {"id": 4, "name": "Car", "name_vi": "Xe hơi", "rgb": (255, 255, 0)},
    {"id": 5, "name": "Clutter/background", "name_vi": "Nền/Vật thể khác", "rgb": (255, 0, 0)},
]

# Bảng tra cứu màu (Palette) để chuyển mặt nạ chỉ số lớp (0..5) sang ảnh màu RGB
POTSDAM_PALETTE = np.array([c["rgb"] for c in POTSDAM_CLASSES], dtype=np.uint8)


def mask_id_to_rgb(mask_id: np.ndarray) -> np.ndarray:
    """
    Chuyển mặt nạ dự đoán hoặc nhãn Ground Truth (H, W) chứa giá trị {0..5}
    sang ảnh màu trực quan RGB (H, W, 3) kiểu uint8.
    """
    h, w = mask_id.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (mask_id >= 0) & (mask_id < len(POTSDAM_PALETTE))
    rgb[valid] = POTSDAM_PALETTE[mask_id[valid]]
    return rgb


class PotsdamRGBDataset(Dataset):
    """
    Dataset cho Nhánh cơ sở (Baseline - Chỉ RGB):
    - Đầu vào: Ảnh trực giao 3 kênh ("R", "G", "B") kích thước 512x512 ở không gian điểm ảnh.
    - Đầu ra : Tensor X_RGB (3, 512, 512) đã chuẩn hóa và Mặt nạ nhãn Y (512, 512) kiểu int64.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        is_train: bool = True,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
    ):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split = split
        self.is_train = is_train
        self.mean = mean
        self.std = std

        self.img_dir = self.root_dir / split / "images"
        self.msk_dir = self.root_dir / split / "masks"

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {self.img_dir}")

        self.img_paths = sorted(list(self.img_dir.glob("*.jpg")) + list(self.img_dir.glob("*.png")) + list(self.img_dir.glob("*.tif")))
        self.samples = []
        for img_p in self.img_paths:
            stem = img_p.stem
            msk_p = self.msk_dir / f"{stem}.png"
            if not msk_p.exists():
                msk_p = self.msk_dir / f"{stem}.tif"
            if msk_p.exists():
                self.samples.append((img_p, msk_p, stem))

        if len(self.samples) == 0:
            raise RuntimeError(f"Không tìm thấy cặp ảnh-nhãn nào trong {self.root_dir / split}")

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_nadir_augmentations(
        self, img: Image.Image, msk: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Tăng cường dữ liệu chuyên biệt cho ảnh trực giao nhìn từ đỉnh (Nadir Orthophoto):
        - Lật ngang / dọc ngẫu nhiên (không làm sai lệch hình học mái nhà, đường xá).
        - Xoay ngẫu nhiên góc bội số 90 độ (0, 90, 180, 270).
        - Biến đổi quang học nhẹ trên 3 kênh RGB (Brightness, Contrast, Saturation).
        """
        if random.random() < 0.5:
            img = TF.hflip(img)
            msk = TF.hflip(msk)

        if random.random() < 0.5:
            img = TF.vflip(img)
            msk = TF.vflip(msk)

        k = random.randint(0, 3)
        if k > 0:
            angle = k * 90
            img = TF.rotate(img, angle)
            msk = TF.rotate(msk, angle)

        # Biến đổi màu sắc chỉ áp dụng trên ảnh RGB, giữ nguyên mặt nạ nhãn
        if random.random() < 0.5:
            b_factor = random.uniform(0.85, 1.15)
            c_factor = random.uniform(0.85, 1.15)
            s_factor = random.uniform(0.85, 1.15)
            img = TF.adjust_brightness(img, b_factor)
            img = TF.adjust_contrast(img, c_factor)
            img = TF.adjust_saturation(img, s_factor)

        return img, msk

    def __getitem__(self, idx: int) -> dict:
        img_path, msk_path, stem = self.samples[idx]

        # Đảm bảo đọc đúng 3 kênh không gian điểm ảnh ("R", "G", "B")
        img = Image.open(img_path).convert("RGB")
        msk = Image.open(msk_path).convert("L")

        if self.is_train:
            img, msk = self._apply_nadir_augmentations(img, msk)

        # Chuyển ảnh RGB về float tensor [0, 1] kích thước (3, H, W) rồi chuẩn hóa ImageNet
        img_tensor = TF.to_tensor(img)
        img_tensor = TF.normalize(img_tensor, mean=self.mean, std=self.std)

        # Chuyển mặt nạ về tensor số nguyên int64 kích thước (H, W)
        msk_tensor = torch.from_numpy(np.array(msk, dtype=np.int64))

        return {
            "pixel_values": img_tensor,
            "labels": msk_tensor,
            "name": stem,
        }


def build_dataloaders(
    data_root: str | Path,
    batch_size: int = 16,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Khởi tạo bộ 3 DataLoader (Train, Val, Test) tối ưu cho GPU T4."""
    train_ds = PotsdamRGBDataset(data_root, split="train", is_train=True)
    val_ds = PotsdamRGBDataset(data_root, split="val", is_train=False)
    test_ds = PotsdamRGBDataset(data_root, split="test", is_train=False)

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

