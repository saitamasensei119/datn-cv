"""
Module nạp dữ liệu tách riêng cho bộ đệm FLAIR-HUB (`data/flair_hub_512/`),
hỗ trợ đầy đủ cả 3 nhánh thực nghiệm:
  - modality = "rgb"      : 3 kênh RGB (ImageNet-1K Z-Score)
  - modality = "rgb_dsm"  : 3 kênh RGB + DSM cục bộ 1 hoặc 3 kênh [D - P2, Patch Z-Score, ||∇D||_2]
  - modality = "rgb_ndsm" : 3 kênh RGB + nDSM vật lý 1 hoặc 3 kênh [H_lin, H_log, ||∇H||_2]

Thiết kế hoàn toàn độc lập với bộ Potsdam (không chỉnh sửa bất kỳ file src/dataset*.py cũ nào),
nhưng tái sử dụng trực tiếp công thức chuẩn hóa DSM / nDSM để đảm bảo đối sánh khoa học 100% công bằng:
- Tăng cường hình học D4 đồng bộ (HFlip p=0.5, VFlip p=0.5, Rotate k*90°) lên đồng thời (RGB, Elev, Mask)
  trước khi trích xuất đặc trưng độ cao 1ch/3ch.
- Tăng cường quang học chống Domain Shift đa tỉnh Pháp (2019-2021) chỉ áp dụng lên nhánh RGB:
  Brightness/Contrast/Saturation trong [1 - jitter, 1 + jitter] (mặc định [0.80, 1.20]) + Hue nhẹ (±0.03).
- Hỗ trợ Modality Dropout tùy chọn trên nhánh độ cao (--modality_dropout, mặc định 0.0) theo paper FLAIR-HUB.
- Hỗ trợ thay thế thư mục nDSM bằng Predicted nDSM từ DSM2DTM qua tham số override_ndsm_dir.
"""

import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.dataset_rgb_dsm import compute_dsm_1ch_rel_height, compute_dsm_3ch_features
from src.dataset_rgb_ndsm import compute_ndsm_1ch_height, compute_ndsm_3ch_features


class FlairHubDataset(Dataset):
    """
    Dataset đọc trực tiếp từ bộ đệm phẳng `data/flair_hub_512/{train,val,test}/`:
      - images/<patch_id>.jpg
      - masks/<patch_id>.png   (12 lớp chuẩn FLAIR {0..11} + 255 ignore_index)
      - dsm/<patch_id>.npy     (float32, 512x512)
      - ndsm/<patch_id>.npy    (float32, 512x512, max(DSM - DTM, 0.0))
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        modality: str = "rgb_dsm",
        is_train: bool = True,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
        elev_channels: int = 3,
        ndsm_1ch_mode: str = "linear",
        jitter_strength: float = 0.20,
        hue_jitter: float = 0.03,
        modality_dropout: float = 0.0,
        override_ndsm_dir: Optional[str | Path] = None,
    ):
        super().__init__()
        if modality not in ("rgb", "rgb_dsm", "rgb_ndsm"):
            raise ValueError(f"modality phải thuộc ('rgb', 'rgb_dsm', 'rgb_ndsm'), nhận: {modality}")
        if elev_channels not in (1, 3):
            raise ValueError(f"elev_channels chỉ hỗ trợ 1 hoặc 3, nhận: {elev_channels}")
        if not (0.0 <= modality_dropout < 1.0):
            raise ValueError(f"modality_dropout phải nằm trong [0.0, 1.0), nhận: {modality_dropout}")

        self.root_dir = Path(root_dir)
        self.split = split
        self.modality = modality
        self.is_train = is_train
        self.mean = mean
        self.std = std
        self.elev_channels = elev_channels
        self.ndsm_1ch_mode = ndsm_1ch_mode
        self.jitter_strength = jitter_strength
        self.hue_jitter = hue_jitter
        self.modality_dropout = modality_dropout

        self.img_dir = self.root_dir / split / "images"
        self.msk_dir = self.root_dir / split / "masks"
        if not self.img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh RGB: {self.img_dir}")
        if not self.msk_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục nhãn Mask: {self.msk_dir}")

        self.elev_dir: Optional[Path] = None
        if modality == "rgb_dsm":
            self.elev_dir = self.root_dir / split / "dsm"
        elif modality == "rgb_ndsm":
            if override_ndsm_dir is not None:
                cand = Path(override_ndsm_dir)
                self.elev_dir = (cand / split / "ndsm") if (cand / split / "ndsm").exists() else cand
            else:
                self.elev_dir = self.root_dir / split / "ndsm"

        if self.elev_dir is not None and not self.elev_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục độ cao ({modality}): {self.elev_dir}")

        img_paths = sorted(
            list(self.img_dir.glob("*.jpg"))
            + list(self.img_dir.glob("*.png"))
            + list(self.img_dir.glob("*.tif"))
        )

        self.samples = []
        for img_p in img_paths:
            stem = img_p.stem
            msk_p = self.msk_dir / f"{stem}.png"
            if not msk_p.is_file():
                continue
            elev_p = None
            if self.elev_dir is not None:
                elev_p = self.elev_dir / f"{stem}.npy"
                if not elev_p.is_file():
                    continue
            domain = stem.split("_")[0]
            self.samples.append((img_p, msk_p, elev_p, stem, domain))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"Không tìm thấy mẫu hợp lệ nào trong {self.root_dir / split} cho modality='{modality}'."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_synchronized_augmentations(
        self,
        img: Image.Image,
        msk: Image.Image,
        elev_np: Optional[np.ndarray],
    ) -> Tuple[Image.Image, Image.Image, Optional[np.ndarray]]:
        """
        Tăng cường đồng bộ hình học D4 cho (RGB, Mask, Elev) + Color Jitter trên RGB
        chống domain shift giữa các tỉnh Pháp (2019-2021).
        """
        if random.random() < 0.5:
            img = TF.hflip(img)
            msk = TF.hflip(msk)
            if elev_np is not None:
                elev_np = np.fliplr(elev_np)

        if random.random() < 0.5:
            img = TF.vflip(img)
            msk = TF.vflip(msk)
            if elev_np is not None:
                elev_np = np.flipud(elev_np)

        k = random.randint(0, 3)
        if k > 0:
            angle = k * 90
            img = TF.rotate(img, angle)
            msk = TF.rotate(msk, angle)
            if elev_np is not None:
                elev_np = np.rot90(elev_np, k=k)

        if elev_np is not None:
            elev_np = np.ascontiguousarray(elev_np, dtype=np.float32)

        # Photometric Color Jitter CHỈ áp dụng lên ảnh quang học RGB
        if random.random() < 0.5:
            lo = max(0.1, 1.0 - self.jitter_strength)
            hi = 1.0 + self.jitter_strength
            img = TF.adjust_brightness(img, random.uniform(lo, hi))
            img = TF.adjust_contrast(img, random.uniform(lo, hi))
            img = TF.adjust_saturation(img, random.uniform(lo, hi))
            if self.hue_jitter > 0.0:
                img = TF.adjust_hue(img, random.uniform(-self.hue_jitter, self.hue_jitter))

        return img, msk, elev_np

    def _encode_elevation(self, elev_np: np.ndarray) -> np.ndarray:
        if self.modality == "rgb_dsm":
            if self.elev_channels == 1:
                return compute_dsm_1ch_rel_height(elev_np)
            return compute_dsm_3ch_features(elev_np)
        else:
            if self.elev_channels == 1:
                return compute_ndsm_1ch_height(elev_np, mode=self.ndsm_1ch_mode)
            return compute_ndsm_3ch_features(elev_np)

    def __getitem__(self, idx: int) -> dict:
        img_p, msk_p, elev_p, stem, domain = self.samples[idx]

        img = Image.open(img_p).convert("RGB")
        msk = Image.open(msk_p)
        elev_np = np.load(elev_p).astype(np.float32) if elev_p is not None else None

        if self.is_train:
            img, msk, elev_np = self._apply_synchronized_augmentations(img, msk, elev_np)

        img_tensor = TF.normalize(TF.to_tensor(img), mean=self.mean, std=self.std)
        msk_tensor = torch.from_numpy(np.array(msk, dtype=np.int64))

        sample = {
            "pixel_values": img_tensor,
            "labels": msk_tensor,
            "name": stem,
            "domain": domain,
        }

        if elev_np is not None:
            elev_feat = self._encode_elevation(elev_np)
            elev_tensor = torch.from_numpy(elev_feat)

            # Modality Dropout tùy chọn (theo paper FLAIR-HUB) chỉ bật khi train
            if self.is_train and self.modality_dropout > 0.0 and random.random() < self.modality_dropout:
                elev_tensor = torch.zeros_like(elev_tensor)

            if self.modality == "rgb_dsm":
                sample["dsm_values"] = elev_tensor
            else:
                sample["ndsm_values"] = elev_tensor
                sample["dsm_values"] = elev_tensor  # alias tiện dùng chung với dual-encoder models

        return sample


def build_flair_dataloaders(
    data_root: str | Path,
    modality: str = "rgb_dsm",
    batch_size: int = 8,
    num_workers: int = 4,
    elev_channels: int = 3,
    ndsm_1ch_mode: str = "linear",
    jitter_strength: float = 0.20,
    hue_jitter: float = 0.03,
    modality_dropout: float = 0.0,
    override_ndsm_dir: Optional[str | Path] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Khởi tạo bộ 3 DataLoaders (Train / Val / Test) cho FLAIR-HUB."""
    train_ds = FlairHubDataset(
        root_dir=data_root,
        split="train",
        modality=modality,
        is_train=True,
        elev_channels=elev_channels,
        ndsm_1ch_mode=ndsm_1ch_mode,
        jitter_strength=jitter_strength,
        hue_jitter=hue_jitter,
        modality_dropout=modality_dropout,
        override_ndsm_dir=override_ndsm_dir,
    )
    val_ds = FlairHubDataset(
        root_dir=data_root,
        split="val",
        modality=modality,
        is_train=False,
        elev_channels=elev_channels,
        ndsm_1ch_mode=ndsm_1ch_mode,
        override_ndsm_dir=override_ndsm_dir,
    )
    test_ds = FlairHubDataset(
        root_dir=data_root,
        split="test",
        modality=modality,
        is_train=False,
        elev_channels=elev_channels,
        ndsm_1ch_mode=ndsm_1ch_mode,
        override_ndsm_dir=override_ndsm_dir,
    )

    pin_mem = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
        persistent_workers=persistent,
    )
    return train_loader, val_loader, test_loader
