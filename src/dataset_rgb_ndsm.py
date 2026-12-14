"""
Module nạp dữ liệu đa phương thức (Ảnh trực giao 3 kênh RGB + Chiều cao vật thể chuẩn hóa nDSM)
và mặt nạ phân đoạn 6 lớp của bộ dữ liệu ISPRS Potsdam (512x512).

Tuân thủ 100% Mục 1 và Mục 4 của PLAN_UNET_R34_RGB_NDSM.md:
- Nhánh RGB : Chuẩn hóa Z-Score theo thống kê ImageNet-1K.
- Nhánh nDSM: Chuẩn hóa Chiều cao Vật lý Toàn cục Đa thang đo (Physical Multi-Scale Height Normalization):
    1. Kênh 0 (Linear Physical Height) : clip(H, 0.0, 35.0) / 11.67 - 1.0            in [-1.0, +2.0]
    2. Kênh 1 (Log-Compressed Height)  : ln(1 + clip(H, 0.0, 35.0)) / ln(36) * 2 - 1 in [-1.0, +1.0]
    3. Kênh 2 (Edge / Step Magnitude)  : clip(||∇H||_2, 0.0, 3.0) - 0.5              in [-0.5, +2.5]
- Tăng cường dữ liệu đồng bộ (Synchronized Nadir Augmentation — chỉ áp dụng tập Train):
    + Lật ngang (p=0.5), Lật dọc (p=0.5), Xoay góc vuông k*90° áp dụng đồng thời lên (RGB, nDSM, Mask)
      trước khi trích xuất 3 kênh đặc trưng nDSM.
    + Photometric Color Jitter (p=0.5, [0.85, 1.15]) CHỈ áp dụng lên ảnh RGB.
"""

import math
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, POTSDAM_CLASSES, POTSDAM_PALETTE, mask_id_to_rgb

NDSM_MAX_HEIGHT_M = 35.0
NDSM_LINEAR_SCALE_M = 11.67
_LOG1P_MAX_H = math.log1p(NDSM_MAX_HEIGHT_M)


def compute_ndsm_1ch_height(ndsm_np: np.ndarray, mode: str = "linear") -> np.ndarray:
    """
    Chuyển đổi mảnh chiều cao vật thể nDSM (H, W) kiểu float32 (đơn vị: mét)
    sang biểu diễn 1 kênh chiều cao vật lý toàn cục (1, H, W) kiểu float32
    phục vụ kiến trúc Early Fusion 4 kênh (SegFormer MiT-B2 RGB + nDSM):
      - mode='linear' (mặc định): clip(max(H, 0), 0, 35) / 11.67 - 1.0 in [-1.0, +2.0]
        (trùng Kênh 0 của bản 3 kênh, đồng thang đo với DSM D_rel và RGB ImageNet Z-Score).
      - mode='log'              : ln(1 + clip(max(H, 0), 0, 35)) / ln(36) * 2 - 1 in [-1.0, +1.0]
        (trùng Kênh 1 của bản 3 kênh, phóng đại độ nhạy dải chiều cao thấp 0..3 m).
    """
    if mode not in ("linear", "log"):
        raise ValueError(f"ndsm_1ch_mode chỉ hỗ trợ 'linear' hoặc 'log', nhận được: {mode}")

    h = np.nan_to_num(ndsm_np.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    h_clip = np.clip(np.maximum(h, 0.0), 0.0, NDSM_MAX_HEIGHT_M)

    if mode == "linear":
        ch = (h_clip / NDSM_LINEAR_SCALE_M) - 1.0
    else:
        ch = (np.log1p(h_clip) / _LOG1P_MAX_H) * 2.0 - 1.0
    return ch[np.newaxis, :, :].astype(np.float32)


def compute_ndsm_3ch_features(ndsm_np: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi mảnh chiều cao vật thể nDSM (H, W) kiểu float32 (đơn vị: mét)
    sang biểu diễn 3 kênh chiều cao vật lý toàn cục cố định thang đo (3, H, W) kiểu float32:
      - Kênh 0 (Linear Physical Height): Bảo toàn thang đo mét tuyệt đối từ mặt đất 0.0 m tới 35.0 m.
      - Kênh 1 (Log-Compressed Height) : Phóng đại độ nhạy ở dải chiều cao thấp (0 -> 3 m)
                                         để tách sắc nét Impervious/LowVeg vs Car vs Tree/Building.
      - Kênh 2 (Edge Gradient ||∇H||_2): Bật xung sắc nét tại mép tường tòa nhà, thành xe, ranh giới tán cây
                                         và bất biến dấu 100% khi xoay/lật ảnh.
    """
    h = np.nan_to_num(ndsm_np.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    h_nonneg = np.maximum(h, 0.0)

    # 1. Kênh 0: Chiều cao vật lý tuyến tính H_lin in [-1.0, +2.0]
    ch0_lin = compute_ndsm_1ch_height(h_nonneg, mode="linear")[0]

    # 2. Kênh 1: Chiều cao nén Logarit H_log in [-1.0, +1.0]
    ch1_log = compute_ndsm_1ch_height(h_nonneg, mode="log")[0]

    # 3. Kênh 2: Độ lớn Gradient bước nhảy chiều cao ||∇H||_2 in [-0.5, +2.5]
    dy, dx = np.gradient(h_nonneg)
    grad_mag = np.sqrt(dx * dx + dy * dy)
    ch2_grad = np.clip(grad_mag, 0.0, 3.0) - 0.5

    features_3ch = np.stack([ch0_lin, ch1_log, ch2_grad], axis=0).astype(np.float32)
    return features_3ch


class PotsdamRGBNDSMDataset(Dataset):
    """
    Dataset đa phương thức cho Nhánh RGB + nDSM (Dual-Encoder U-Net ResNet-34):
    - Đầu vào:
        + Ảnh trực giao RGB (512x512x3) từ data/potsdam_512/<split>/images/*.jpg
        + Mảnh chiều cao nDSM (512x512) từ data/potsdam_512/<split>/ndsm/*.npy
        + Mặt nạ nhãn 6 lớp (512x512) từ data/potsdam_512/<split>/masks/*.png
    - Đầu ra:
        + 'pixel_values': Tensor (3, 512, 512) float32 đã chuẩn hóa ImageNet.
        + 'ndsm_values' : Tensor (3, 512, 512) float32 biểu diễn chiều cao vật lý đa thang đo nDSM.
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
        ndsm_channels: int = 3,
        ndsm_1ch_mode: str = "linear",
    ):
        super().__init__()
        if ndsm_channels not in (1, 3):
            raise ValueError(f"ndsm_channels chỉ hỗ trợ 1 hoặc 3, nhận được: {ndsm_channels}")
        if ndsm_1ch_mode not in ("linear", "log"):
            raise ValueError(f"ndsm_1ch_mode chỉ hỗ trợ 'linear' hoặc 'log', nhận được: {ndsm_1ch_mode}")
        self.root_dir = Path(root_dir)
        self.split = split
        self.is_train = is_train
        self.mean = mean
        self.std = std
        self.ndsm_channels = ndsm_channels
        self.ndsm_1ch_mode = ndsm_1ch_mode

        self.img_dir = self.root_dir / split / "images"
        self.ndsm_dir = self.root_dir / split / "ndsm"
        self.msk_dir = self.root_dir / split / "masks"

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh RGB: {self.img_dir}")
        if not self.ndsm_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục chiều cao nDSM: {self.ndsm_dir}")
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

            ndsm_p = self.ndsm_dir / f"{stem}.npy"
            if not ndsm_p.exists():
                ndsm_p = self.ndsm_dir / f"{stem}.tif"

            if msk_p.exists() and ndsm_p.exists():
                self.samples.append((img_p, ndsm_p, msk_p, stem))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"Không tìm thấy bộ ba (RGB, nDSM, Mask) nào trong {self.root_dir / split}. "
                f"Hãy chạy scripts/prepare_potsdam_ndsm_cache.py trước."
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_ndsm_patch(ndsm_path: Path) -> np.ndarray:
        if ndsm_path.suffix.lower() == ".npy":
            return np.load(ndsm_path).astype(np.float32)
        return np.array(Image.open(ndsm_path), dtype=np.float32)

    def _apply_synchronized_nadir_augmentations(
        self,
        rgb_np: np.ndarray,
        ndsm_np: np.ndarray,
        msk_np: np.ndarray,
    ) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
        """
        Tăng cường dữ liệu đồng bộ cho ảnh trực giao nhìn từ đỉnh (Mục 4.2):
        1. Lật ngang ngẫu nhiên (p = 0.5) đồng thời trên (RGB, nDSM, Mask).
        2. Lật dọc ngẫu nhiên (p = 0.5) đồng thời trên (RGB, nDSM, Mask).
        3. Xoay góc vuông ngẫu nhiên k * 90° (k in {0, 1, 2, 3}) đồng thời trên (RGB, nDSM, Mask).
        4. Photometric Color Jitter (p = 0.5, [0.85, 1.15]) CHỈ áp dụng trên ảnh RGB.
        """
        # 1. Random Horizontal Flip
        if random.random() < 0.5:
            rgb_np = np.fliplr(rgb_np)
            ndsm_np = np.fliplr(ndsm_np)
            msk_np = np.fliplr(msk_np)

        # 2. Random Vertical Flip
        if random.random() < 0.5:
            rgb_np = np.flipud(rgb_np)
            ndsm_np = np.flipud(ndsm_np)
            msk_np = np.flipud(msk_np)

        # 3. Random 90-Degree Rotation (k in {0, 1, 2, 3})
        k = random.randint(0, 3)
        if k > 0:
            rgb_np = np.rot90(rgb_np, k=k, axes=(0, 1))
            ndsm_np = np.rot90(ndsm_np, k=k, axes=(0, 1))
            msk_np = np.rot90(msk_np, k=k, axes=(0, 1))

        rgb_pil = Image.fromarray(np.ascontiguousarray(rgb_np), mode="RGB")

        # 4. Photometric Color Jitter (CHỈ tác động lên RGB, giữ nguyên chiều cao vật lý nDSM và nhãn Mask)
        if random.random() < 0.5:
            b_factor = random.uniform(0.85, 1.15)
            c_factor = random.uniform(0.85, 1.15)
            s_factor = random.uniform(0.85, 1.15)
            rgb_pil = TF.adjust_brightness(rgb_pil, b_factor)
            rgb_pil = TF.adjust_contrast(rgb_pil, c_factor)
            rgb_pil = TF.adjust_saturation(rgb_pil, s_factor)

        return rgb_pil, np.ascontiguousarray(ndsm_np), np.ascontiguousarray(msk_np)

    def __getitem__(self, idx: int) -> dict:
        img_path, ndsm_path, msk_path, stem = self.samples[idx]

        rgb_pil = Image.open(img_path).convert("RGB")
        ndsm_np = self._load_ndsm_patch(ndsm_path)
        msk_np = np.array(Image.open(msk_path).convert("L"), dtype=np.uint8)

        if self.is_train:
            rgb_np = np.array(rgb_pil, dtype=np.uint8)
            rgb_pil, ndsm_np, msk_np = self._apply_synchronized_nadir_augmentations(rgb_np, ndsm_np, msk_np)

        # Chuẩn hóa nhánh RGB theo thống kê ImageNet-1K
        img_tensor = TF.to_tensor(rgb_pil)
        img_tensor = TF.normalize(img_tensor, mean=self.mean, std=self.std)

        # Trích xuất đặc trưng chiều cao vật lý cho nhánh nDSM (1 kênh cho Early Fusion hoặc 3 kênh cho Dual-Encoder)
        if self.ndsm_channels == 1:
            ndsm_feat = compute_ndsm_1ch_height(ndsm_np, mode=self.ndsm_1ch_mode)
        else:
            ndsm_feat = compute_ndsm_3ch_features(ndsm_np)
        ndsm_tensor = torch.from_numpy(ndsm_feat)

        # Mặt nạ nhãn int64 (H, W)
        msk_tensor = torch.from_numpy(msk_np.astype(np.int64))

        return {
            "pixel_values": img_tensor,
            "ndsm_values": ndsm_tensor,
            "labels": msk_tensor,
            "name": stem,
        }


def build_rgb_ndsm_dataloaders(
    data_root: str | Path,
    batch_size: int = 8,
    num_workers: int = 4,
    ndsm_channels: int = 3,
    ndsm_1ch_mode: str = "linear",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Khởi tạo bộ 3 DataLoader đa phương thức RGB + nDSM (2.592 Train / 864 Val / 2.016 Test)."""
    train_ds = PotsdamRGBNDSMDataset(
        data_root,
        split="train",
        is_train=True,
        ndsm_channels=ndsm_channels,
        ndsm_1ch_mode=ndsm_1ch_mode,
    )
    val_ds = PotsdamRGBNDSMDataset(
        data_root,
        split="val",
        is_train=False,
        ndsm_channels=ndsm_channels,
        ndsm_1ch_mode=ndsm_1ch_mode,
    )
    test_ds = PotsdamRGBNDSMDataset(
        data_root,
        split="test",
        is_train=False,
        ndsm_channels=ndsm_channels,
        ndsm_1ch_mode=ndsm_1ch_mode,
    )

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
