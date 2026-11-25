"""
Script tạo file Google Colab Notebook: colab/Baseline_RGB_SegFormer_MiT_B2.ipynb
"""

import json
from pathlib import Path


def md_cell(source_text: str) -> dict:
    lines = [line + "\n" for line in source_text.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(source_text: str) -> dict:
    lines = [line + "\n" for line in source_text.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


cells = [
    md_cell(
        """# ĐỒ ÁN TỐT NGHIỆP: NHÁNH CƠ SỞ (BASELINE - CHỈ RGB) VỚI SEGFORMER MiT-B2
---
### Mô tả Kiến trúc:
- **Nhánh cơ sở (Baseline — Chỉ RGB)**: Sử dụng kiến trúc phân đoạn ngữ nghĩa đơn nhánh với khung xương **SegFormer MiT-B2 (`nvidia/mit-b2`)**.
- **Đầu vào**: Nhận trực tiếp ở không gian điểm ảnh là ảnh trực giao 3 kênh $(\\text{"R"}, \\text{"G"}, \\text{"B"})$ kích thước $512 \\times 512 \\times 3$.
- **Trích xuất đặc trưng & Giải mã**:
  - Khung xương **MiT-B2** trích xuất 4 tầng đặc trưng đa tỷ lệ: $F_1 (\\frac{1}{4}), F_2 (\\frac{1}{8}), F_3 (\\frac{1}{16}), F_4 (\\frac{1}{32})$.
  - Đầu giải mã **All-MLP Decoder** hợp nhất đặc trưng đa tỷ lệ tại độ phân giải $\\frac{H}{4} \\times \\frac{W}{4}$, sau đó nội suy song tuyến tính ($\\times 4$) về đúng kích thước điểm ảnh gốc để xuất mặt nạ $\\text{Mask}_{\\text{RGB}}$.
- **Bộ dữ liệu**: 12 bình đồ chuẩn **ISPRS Potsdam** đã cắt thành **1.728 mảnh $512 \\times 512$** (`1.152 Train` / `288 Val` / `288 Test`) gồm 6 lớp đô thị.

### Hướng dẫn chạy trên Google Colab (GPU T4):
1. Upload file `potsdam_rgb_12tiles_512.zip` (~216 MB) lên Google Drive (tại thư mục gốc `MyDrive` hoặc `MyDrive/DATN_SegFormer/`).
2. Trên thanh menu Colab, chọn **Runtime $\\rightarrow$ Change runtime type $\\rightarrow$ T4 GPU**.
3. Chọn **Runtime $\\rightarrow$ Run all** để chạy tuần tự từ Cell 1 đến Cell 7."""
    ),
    md_cell("""## 1. Kiểm tra GPU Tesla T4 & Cài đặt Thư viện"""),
    code_cell(
        """!pip install -q transformers accelerate matplotlib tqdm

import os
import json
import time
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from transformers import SegformerForSemanticSegmentation

# Cố định seed để tái lập kết quả khoa học & chống phân mảnh bộ nhớ CUDA trên T4
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

seed_everything(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 65)
print(f"Thiết bị sử dụng : {device}")
if torch.cuda.is_available():
    print(f"Tên GPU          : {torch.cuda.get_device_name(0)}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Dung lượng VRAM  : {vram_gb:.2f} GB")
print("=" * 65)"""
    ),
    md_cell(
        """## 2. Kết nối Google Drive & Giải nén Dữ liệu vào Ổ cứng SSD Nội bộ Colab
> Giải nén trực tiếp vào `/content/potsdam_512` trên máy ảo Colab giúp tốc độ nạp ảnh trong lúc train nhanh gấp 10 lần so với đọc từng ảnh qua Google Drive."""
    ),
    code_cell(
        """from google.colab import drive
drive.mount('/content/drive')

# Tự động tìm file potsdam_rgb_38tiles_512.zip (hoặc potsdam_rgb_12tiles_512.zip) trong Google Drive của bạn
CANDIDATE_ZIP_PATHS = [
    "/content/drive/MyDrive/DATN_SegFormer/potsdam_rgb_38tiles_512.zip",
    "/content/drive/MyDrive/potsdam_rgb_38tiles_512.zip",
    "/content/potsdam_rgb_38tiles_512.zip",
    "/content/drive/MyDrive/DATN_SegFormer/potsdam_rgb_12tiles_512.zip",
    "/content/drive/MyDrive/potsdam_rgb_12tiles_512.zip",
    "/content/potsdam_rgb_12tiles_512.zip",
]

ZIP_PATH = None
for p in CANDIDATE_ZIP_PATHS:
    if os.path.exists(p):
        ZIP_PATH = p
        break

if ZIP_PATH is None:
    # Tìm kiếm tự động trong toàn bộ MyDrive nếu bạn để trong thư mục con khác
    found = list(Path("/content/drive/MyDrive").rglob("potsdam_rgb_12tiles_512.zip"))
    if found:
        ZIP_PATH = str(found[0])
    else:
        raise FileNotFoundError(
            "Không tìm thấy file 'potsdam_rgb_12tiles_512.zip' trên Google Drive! "
            "Bạn hãy upload file này lên Google Drive (MyDrive) rồi chạy lại Cell này."
        )

DATA_ROOT = Path("/content/potsdam_512")
DRIVE_WORK_DIR = Path("/content/drive/MyDrive/DATN_SegFormer_Baseline_RGB")
CHECKPOINT_DIR = DRIVE_WORK_DIR / "checkpoints"
OUTPUT_MASK_DIR = DRIVE_WORK_DIR / "Mask_RGB_Outputs"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

if not (DATA_ROOT / "train" / "images").exists():
    print(f"Đang giải nén {ZIP_PATH} vào {DATA_ROOT} ...")
    t0 = time.time()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_ROOT)
    print(f"Giải nén hoàn tất trong {time.time() - t0:.1f}s!")
else:
    print(f"Dữ liệu đã sẵn sàng tại {DATA_ROOT}!")

for split in ["train", "val", "test"]:
    n_imgs = len(list((DATA_ROOT / split / "images").glob("*.jpg")))
    n_msks = len(list((DATA_ROOT / split / "masks").glob("*.png")))
    print(f"  - Tập [{split.upper():5s}]: {n_imgs} ảnh trực giao RGB (512x512) | {n_msks} mặt nạ nhãn")"""
    ),
    md_cell(
        """## 3. Pipeline Không gian Điểm ảnh $(\\text{"R"}, \\text{"G"}, \\text{"B"})$ & Tăng cường Dữ liệu Ảnh Trực Giao"""
    ),
    code_cell(
        """IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

POTSDAM_CLASSES = [
    {"id": 0, "name": "Impervious surfaces", "name_vi": "Đường/Bề mặt không thấm", "rgb": (255, 255, 255)},
    {"id": 1, "name": "Building",            "name_vi": "Tòa nhà",                 "rgb": (  0,   0, 255)},
    {"id": 2, "name": "Low vegetation",      "name_vi": "Thảm thực vật thấp",      "rgb": (  0, 255, 255)},
    {"id": 3, "name": "Tree",                "name_vi": "Cây cao",                 "rgb": (  0, 255,   0)},
    {"id": 4, "name": "Car",                 "name_vi": "Xe hơi",                  "rgb": (255, 255,   0)},
    {"id": 5, "name": "Clutter/background",  "name_vi": "Nền/Vật thể khác",        "rgb": (255,   0,   0)},
]
POTSDAM_PALETTE = np.array([c["rgb"] for c in POTSDAM_CLASSES], dtype=np.uint8)


def mask_id_to_rgb(mask_id: np.ndarray) -> np.ndarray:
    h, w = mask_id.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (mask_id >= 0) & (mask_id < len(POTSDAM_PALETTE))
    rgb[valid] = POTSDAM_PALETTE[mask_id[valid]]
    return rgb


def denormalize_rgb(tensor_chw: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor_chw.detach().cpu() * std + mean
    img = torch.clamp(img * 255.0, 0, 255).byte().permute(1, 2, 0).numpy()
    return img


class PotsdamRGBDataset(Dataset):
    \"\"\"
    Dataset nạp trực tiếp ảnh trực giao 3 kênh ("R", "G", "B") ở không gian điểm ảnh 512x512.
    \"\"\"
    def __init__(self, root_dir: Path, split: str = "train", is_train: bool = True):
        self.root_dir = Path(root_dir)
        self.split = split
        self.is_train = is_train

        img_dir = self.root_dir / split / "images"
        msk_dir = self.root_dir / split / "masks"
        self.samples = []
        for img_p in sorted(img_dir.glob("*.jpg")):
            msk_p = msk_dir / f"{img_p.stem}.png"
            if msk_p.exists():
                self.samples.append((img_p, msk_p, img_p.stem))

    def __len__(self):
        return len(self.samples)

    def _augment(self, img: Image.Image, msk: Image.Image):
        if random.random() < 0.5:
            img, msk = TF.hflip(img), TF.hflip(msk)
        if random.random() < 0.5:
            img, msk = TF.vflip(img), TF.vflip(msk)
        k = random.randint(0, 3)
        if k > 0:
            img, msk = TF.rotate(img, k * 90), TF.rotate(msk, k * 90)
        if random.random() < 0.5:
            img = TF.adjust_brightness(img, random.uniform(0.85, 1.15))
            img = TF.adjust_contrast(img, random.uniform(0.85, 1.15))
            img = TF.adjust_saturation(img, random.uniform(0.85, 1.15))
        return img, msk

    def __getitem__(self, idx: int):
        img_p, msk_p, stem = self.samples[idx]
        img = Image.open(img_p).convert("RGB")
        msk = Image.open(msk_p).convert("L")

        if self.is_train:
            img, msk = self._augment(img, msk)

        img_tensor = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        msk_tensor = torch.from_numpy(np.array(msk, dtype=np.int64))
        return {"pixel_values": img_tensor, "labels": msk_tensor, "name": stem}


BATCH_SIZE = 8   # Batch vật lý = 8 (kết hợp tích lũy đạo hàm GRAD_ACCUM_STEPS = 2 -> Batch hiệu dụng = 16)
train_ds = PotsdamRGBDataset(DATA_ROOT, split="train", is_train=True)
val_ds   = PotsdamRGBDataset(DATA_ROOT, split="val",   is_train=False)
test_ds  = PotsdamRGBDataset(DATA_ROOT, split="test",  is_train=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# Trực quan hóa kiểm tra 2 mẫu đầu tiên
sample_batch = next(iter(val_loader))
fig, axes = plt.subplots(2, 2, figsize=(10, 9))
for i in range(2):
    rgb_vis = denormalize_rgb(sample_batch["pixel_values"][i])
    msk_vis = mask_id_to_rgb(sample_batch["labels"][i].numpy())
    axes[i, 0].imshow(rgb_vis)
    axes[i, 0].set_title(f"Ảnh trực giao 3 kênh (R,G,B): {sample_batch['name'][i]}")
    axes[i, 0].axis("off")
    axes[i, 1].imshow(msk_vis)
    axes[i, 1].set_title("Mặt nạ nhãn Ground Truth (6 lớp)")
    axes[i, 1].axis("off")
plt.tight_layout()
plt.show()
del sample_batch
torch.cuda.empty_cache()"""
    ),
    md_cell(
        """## 4. Kiến trúc Đơn nhánh SegFormer MiT-B2 (`nvidia/mit-b2`) & Hàm Mất Mát Kết Hợp
- **Khung xương**: `nvidia/mit-b2` ($\\approx 27.4\\text{M}$ tham số).
- **Luồng suy luận**: $X_{\\text{RGB}} \\in \\mathbb{R}^{B \\times 3 \\times 512 \\times 512} \\rightarrow \\text{MiT-B2 Encoder} \\rightarrow \\text{All-MLP Decoder } (128 \\times 128) \\rightarrow \\text{Bilinear Upsample } (\\times 4) \\rightarrow \\text{Mask}_{\\text{RGB}} (512 \\times 512)$."""
    ),
    code_cell(
        """class SegFormerRGBBaseline(nn.Module):
    def __init__(self, pretrained_name: str = "nvidia/mit-b2", num_classes: int = 6):
        super().__init__()
        self.num_classes = num_classes
        id2label = {c["id"]: c["name"] for c in POTSDAM_CLASSES}
        label2id = {c["name"]: c["id"] for c in POTSDAM_CLASSES}
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_name,
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )

    def forward(self, pixel_values: torch.Tensor, return_features: bool = False):
        _, _, h, w = pixel_values.shape
        outputs = self.model(
            pixel_values=pixel_values,
            output_hidden_states=return_features,
            return_dict=True,
        )
        # Nội suy từ H/4 x W/4 (128x128) về đúng không gian điểm ảnh H x W (512x512)
        logits = F.interpolate(
            outputs.logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        with torch.no_grad():
            mask_rgb = torch.argmax(logits, dim=1)

        res = {"logits": logits, "mask_rgb": mask_rgb}
        if not self.training:
            res["probs"] = torch.softmax(logits, dim=1)
        if return_features:
            res["hidden_states"] = outputs.hidden_states
        return res


class CombinedCELossAndDiceLoss(nn.Module):
    def __init__(self, num_classes: int = 6, ignore_index: int = 255, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits, targets)

        valid_mask = (targets != self.ignore_index)
        probs = torch.softmax(logits, dim=1)
        targets_safe = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(targets_safe, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_4d = valid_mask.unsqueeze(1).float()
        probs = probs * valid_4d
        one_hot = one_hot * valid_4d

        dims = (0, 2, 3)
        inter = torch.sum(probs * one_hot, dim=dims)
        card = torch.sum(probs + one_hot, dim=dims)
        dice = (2.0 * inter + 1.0) / (card + 1.0)
        loss_dice = 1.0 - dice.mean()

        return self.ce_weight * loss_ce + self.dice_weight * loss_dice


model = SegFormerRGBBaseline(pretrained_name="nvidia/mit-b2", num_classes=6).to(device)
criterion = CombinedCELossAndDiceLoss(num_classes=6).to(device)

total_params = sum(p.numel() for p in model.parameters()) / 1e6
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
print(f"Khởi tạo thành công SegFormer MiT-B2! Tổng tham số: {total_params:.2f}M (Trainable: {trainable_params:.2f}M)")"""
    ),
    md_cell(
        """## 5. Huấn luyện Nhánh Cơ Sở (Mixed Precision FP16 trên GPU T4 & Tự động Lưu Checkpoint về Google Drive)
- **Tối ưu hóa**: `AdamW` với Differential Learning Rate ($6 \\times 10^{-5}$ cho khung xương `MiT-B2`, $6 \\times 10^{-4}$ cho đầu giải mã `All-MLP Decoder`).
- **Tự động Resume**: Nếu Colab bị ngắt kết nối, khi chạy lại Cell này sẽ tự động nạp `last_checkpoint.pt` từ Google Drive để train tiếp."""
    ),
    code_cell(
        """class MetricsTracker:
    def __init__(self, num_classes: int = 6):
        self.num_classes = num_classes
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.cm.fill(0)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        p = preds.detach().cpu().numpy().ravel()
        t = targets.detach().cpu().numpy().ravel()
        valid = (t >= 0) & (t < self.num_classes)
        idx = self.num_classes * t[valid] + p[valid]
        self.cm += np.bincount(idx, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)

    def compute(self):
        cm = self.cm.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1e-12)
        f1 = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-12)
        oa = tp.sum() / np.maximum(cm.sum(), 1e-12)
        return {
            "mIoU": float(np.mean(iou) * 100),
            "mIoU_5cls": float(np.mean(iou[:5]) * 100),
            "mF1": float(np.mean(f1) * 100),
            "OA": float(oa * 100),
            "iou_per_class": (iou * 100).round(2).tolist(),
            "f1_per_class": (f1 * 100).round(2).tolist(),
        }


EPOCHS = 30
GRAD_ACCUM_STEPS = 2  # Tích lũy đạo hàm 2 bước (Batch vật lý 8 x 2 = Batch hiệu dụng 16, tiết kiệm 50% VRAM)
BACKBONE_LR = 6e-5
DECODER_LR = 6e-4
WEIGHT_DECAY = 0.01

# Phân tách nhóm tham số Backbone MiT-B2 và All-MLP Decode Head
backbone_params = [p for n, p in model.named_parameters() if "decode_head" not in n and p.requires_grad]
decoder_params  = [p for n, p in model.named_parameters() if "decode_head" in n and p.requires_grad]

optimizer = torch.optim.AdamW(
    [
        {"params": backbone_params, "lr": BACKBONE_LR},
        {"params": decoder_params,  "lr": DECODER_LR},
    ],
    weight_decay=WEIGHT_DECAY,
)

steps_per_epoch = len(train_loader) // GRAD_ACCUM_STEPS
total_steps = EPOCHS * steps_per_epoch
warmup_steps = 2 * steps_per_epoch

def lr_lambda(current_step: int):
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, (1.0 - progress) ** 1.0)

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

BEST_CKPT_PATH = CHECKPOINT_DIR / "best_segformer_mit_b2_rgb.pt"
LAST_CKPT_PATH = CHECKPOINT_DIR / "last_checkpoint.pt"

start_epoch = 1
best_val_miou = 0.0
history = {"train_loss": [], "val_loss": [], "val_mIoU": [], "val_mF1": [], "val_OA": []}

if LAST_CKPT_PATH.exists():
    print(f"Phát hiện checkpoint trước đó tại {LAST_CKPT_PATH}, đang nạp để huấn luyện tiếp...")
    ckpt = torch.load(LAST_CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = ckpt["epoch"] + 1
    best_val_miou = ckpt["best_val_miou"]
    history = ckpt["history"]
    print(f"=> Tiếp tục từ Epoch {start_epoch}/{EPOCHS} (Best Val mIoU hiện tại: {best_val_miou:.2f}%)")

val_tracker = MetricsTracker(num_classes=6)
import gc
gc.collect()
torch.cuda.empty_cache()

for epoch in range(start_epoch, EPOCHS + 1):
    t_ep = time.time()
    model.train()
    running_train_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"Epoch {epoch:02d}/{EPOCHS:02d} [TRAIN]", leave=False)
    for step_idx, batch in pbar:
        imgs = batch["pixel_values"].to(device, non_blocking=True)
        lbls = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
            out = model(imgs)
            raw_loss = criterion(out["logits"], lbls)
            loss = raw_loss / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if step_idx % GRAD_ACCUM_STEPS == 0 or step_idx == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        running_train_loss += raw_loss.item()
        pbar.set_postfix({"loss": f"{raw_loss.item():.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

    avg_train_loss = running_train_loss / len(train_loader)

    # Validation
    model.eval()
    running_val_loss = 0.0
    val_tracker.reset()

    with torch.no_grad():
        for batch in val_loader:
            imgs = batch["pixel_values"].to(device, non_blocking=True)
            lbls = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                out = model(imgs)
                loss = criterion(out["logits"], lbls)
            running_val_loss += loss.item()
            val_tracker.update(out["mask_rgb"], lbls)

    avg_val_loss = running_val_loss / len(val_loader)
    metrics = val_tracker.compute()

    history["train_loss"].append(avg_train_loss)
    history["val_loss"].append(avg_val_loss)
    history["val_mIoU"].append(metrics["mIoU"])
    history["val_mF1"].append(metrics["mF1"])
    history["val_OA"].append(metrics["OA"])

    is_best = metrics["mIoU"] > best_val_miou
    if is_best:
        best_val_miou = metrics["mIoU"]
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_val_miou": best_val_miou,
                "metrics": metrics,
            },
            BEST_CKPT_PATH,
        )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_miou": best_val_miou,
            "history": history,
        },
        LAST_CKPT_PATH,
    )

    dt = time.time() - t_ep
    star = " ★ [NEW BEST]" if is_best else ""
    print(
        f"Epoch {epoch:02d}/{EPOCHS:02d} ({dt:.1f}s) | "
        f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
        f"Val mIoU: {metrics['mIoU']:.2f}% (5-cls: {metrics['mIoU_5cls']:.2f}%) | "
        f"Val mF1: {metrics['mF1']:.2f}% | OA: {metrics['OA']:.2f}%{star}"
    )

# Vẽ và lưu biểu đồ lịch sử huấn luyện
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(history["train_loss"], label="Train Loss", marker="o")
ax[0].plot(history["val_loss"], label="Val Loss", marker="s")
ax[0].set_title("Biểu đồ Hàm mất mát (CE + Dice Loss)")
ax[0].set_xlabel("Epoch")
ax[0].legend()
ax[0].grid(True, alpha=0.3)

ax[1].plot(history["val_mIoU"], label="Val mIoU (%)", marker="o")
ax[1].plot(history["val_mF1"], label="Val mF1 (%)", marker="s")
ax[1].plot(history["val_OA"], label="Val OA (%)", marker="^")
ax[1].set_title("Biểu đồ Độ chính xác trên tập Validation")
ax[1].set_xlabel("Epoch")
ax[1].legend()
ax[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(DRIVE_WORK_DIR / "training_curves_rgb_baseline.png", dpi=200)
plt.show()"""
    ),
    md_cell(
        """## 6. Đánh giá Định lượng Toàn diện trên Tập Test (288 mảnh — Bình đồ `3_14` & `5_14`)
Tính toán đầy đủ các chỉ số chuẩn cho Báo cáo Đồ án Tốt nghiệp: **IoU từng lớp**, **F1-Score từng lớp**, **mIoU**, **Overall Accuracy (OA)** và lưu báo cáo JSON."""
    ),
    code_cell(
        """# Nạp trọng số tốt nhất đã lưu trên Google Drive
best_ckpt = torch.load(BEST_CKPT_PATH, map_location=device, weights_only=False)
model.load_state_dict(best_ckpt["model_state_dict"])
model.eval()
print(f"Đã nạp model tốt nhất từ Epoch {best_ckpt['epoch']} (Best Val mIoU = {best_ckpt['best_val_miou']:.2f}%)")

test_tracker = MetricsTracker(num_classes=6)
with torch.no_grad():
    for batch in tqdm(test_loader, desc="Đánh giá trên tập TEST"):
        imgs = batch["pixel_values"].to(device, non_blocking=True)
        lbls = batch["labels"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
            out = model(imgs)
        test_tracker.update(out["mask_rgb"], lbls)

test_res = test_tracker.compute()

print("\\n" + "=" * 78)
print("KẾT QUẢ ĐÁNH GIÁ NHÁNH CƠ SỞ (BASELINE - CHỈ RGB) TRÊN TẬP TEST (ISPRS POTSDAM)")
print("=" * 78)
print(f"{'ID':<4} | {'Tên lớp (ISPRS)':<22} | {'Tên tiếng Việt':<26} | {'IoU (%)':>9} | {'F1 / Dice (%)':>13}")
print("-" * 78)
for c_idx, c_info in enumerate(POTSDAM_CLASSES):
    iou_v = test_res["iou_per_class"][c_idx]
    f1_v  = test_res["f1_per_class"][c_idx]
    print(f"{c_idx:<4} | {c_info['name']:<22} | {c_info['name_vi']:<26} | {iou_v:>8.2f}% | {f1_v:>12.2f}%")
print("-" * 78)
print(f"Mean IoU (Tất cả 6 lớp)               : {test_res['mIoU']:.2f}%")
print(f"Mean IoU (5 lớp chính - chuẩn ISPRS)  : {test_res['mIoU_5cls']:.2f}%")
print(f"Mean F1-Score (Dice)                  : {test_res['mF1']:.2f}%")
print(f"Overall Pixel Accuracy (OA)           : {test_res['OA']:.2f}%")
print("=" * 78)

with open(DRIVE_WORK_DIR / "test_metrics_baseline_rgb.json", "w", encoding="utf-8") as f:
    json.dump(test_res, f, indent=2, ensure_ascii=False)"""
    ),
    md_cell(
        """## 7. Xuất Mặt Nạ $\\text{Mask}_{\\text{RGB}}$ & Khôi Phục Bình Đồ Lớn $6000 \\times 6000$
Xuất kết quả $\\text{Mask}_{\\text{RGB}}$ ra Google Drive (`MyDrive/DATN_SegFormer_Baseline_RGB/Mask_RGB_Outputs/`):
1. `class_id_masks/`: Mặt nạ chỉ số lớp `0..5` (`.png` 1 kênh).
2. `color_rgb_masks/`: Mặt nạ gán bảng màu chuẩn ISPRS (`.png` 3 kênh RGB).
3. `visual_comparisons/`: Ảnh trực quan 3 cột `[Ảnh trực giao RGB | Ground Truth | Mặt nạ dự đoán Mask_RGB]` để chèn vào báo cáo Đồ án.
4. `stitched_6000x6000/`: Ghép 144 mảnh dự đoán $512 \\times 512$ thành bình đồ $\\text{Mask}_{\\text{RGB}}$ kích thước gốc $6000 \\times 6000$."""
    ),
    code_cell(
        """ID_MASK_DIR   = OUTPUT_MASK_DIR / "class_id_masks"
COLOR_MASK_DIR = OUTPUT_MASK_DIR / "color_rgb_masks"
COMP_DIR      = OUTPUT_MASK_DIR / "visual_comparisons"
STITCH_DIR    = OUTPUT_MASK_DIR / "stitched_6000x6000"

for d in [ID_MASK_DIR, COLOR_MASK_DIR, COMP_DIR, STITCH_DIR]:
    d.mkdir(parents=True, exist_ok=True)

model.eval()
saved_comparisons = 0

# Bộ đệm Streaming Stitch: Tự động ghép cuốn chiếu mọi bình đồ Test (14 bình đồ hoặc 2 bình đồ) và giải phóng RAM ngay khi đủ 144 mảnh
GRID_OFFSETS = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]
PATCHES_PER_TILE = len(GRID_OFFSETS) ** 2
stitch_buffers = {}
stitched_count = 0

def flush_colab_tile(tile_id, buf):
    avg_prob = buf["prob"] / np.maximum(buf["count"], 1.0)
    full_mask_id = np.argmax(avg_prob, axis=0).astype(np.uint8)
    full_mask_color = mask_id_to_rgb(full_mask_id)
    Image.fromarray(full_mask_id, mode="L").save(
        STITCH_DIR / f"top_potsdam_{tile_id}_Mask_RGB_id_6000x6000.png",
        format="PNG", optimize=True, compress_level=6
    )
    Image.fromarray(full_mask_color, mode="RGB").save(
        STITCH_DIR / f"top_potsdam_{tile_id}_Mask_RGB_color_6000x6000.png",
        format="PNG", optimize=True, compress_level=6
    )
    print(f"Đã ghép & nén hoàn chỉnh bình đồ Mask_RGB 6000x6000 cho tile {tile_id}!")

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Đang xuất & ghép cuốn chiếu mặt nạ Mask_RGB"):
        imgs = batch["pixel_values"].to(device, non_blocking=True)
        lbls = batch["labels"].numpy()
        names = batch["name"]

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
            out = model(imgs)
            preds = out["mask_rgb"].cpu().numpy().astype(np.uint8)
            probs = out["probs"].float().cpu().numpy()

        for i in range(len(names)):
            stem = names[i]
            pred_id = preds[i]
            pred_color = mask_id_to_rgb(pred_id)

            # Tích lũy xác suất vào bình đồ lớn 6000x6000 (trung bình hóa vùng chồng lấn 12px)
            parts = stem.split("_")
            tile_id = f"{parts[1]}_{parts[2]}"
            y0 = int(parts[5][1:])
            x0 = int(parts[6][1:])
            if tile_id not in stitch_buffers:
                stitch_buffers[tile_id] = {
                    "prob": np.zeros((6, 6000, 6000), dtype=np.float32),
                    "count": np.zeros((1, 6000, 6000), dtype=np.float32),
                    "seen": 0,
                }
            buf = stitch_buffers[tile_id]
            buf["prob"][:, y0:y0+512, x0:x0+512] += probs[i]
            buf["count"][:, y0:y0+512, x0:x0+512] += 1.0
            buf["seen"] += 1

            # Lưu ảnh so sánh trực quan 3 cột cho báo cáo đồ án
            if saved_comparisons < 28 and buf["seen"] in {1, 72}:
                rgb_orig = denormalize_rgb(batch["pixel_values"][i])
                gt_color = mask_id_to_rgb(lbls[i])

                fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
                axes[0].imshow(rgb_orig)
                axes[0].set_title(f"Ảnh trực giao (R,G,B)\\n{stem}")
                axes[0].axis("off")

                axes[1].imshow(gt_color)
                axes[1].set_title("Nhãn Ground Truth")
                axes[1].axis("off")

                axes[2].imshow(pred_color)
                axes[2].set_title("Mặt nạ dự đoán Mask_RGB\\n(SegFormer MiT-B2)")
                axes[2].axis("off")

                plt.tight_layout()
                plt.savefig(COMP_DIR / f"compare_{stem}.png", dpi=160)
                if saved_comparisons < 3:
                    plt.show()
                plt.close(fig)
                saved_comparisons += 1

            if buf["seen"] == PATCHES_PER_TILE:
                flush_colab_tile(tile_id, buf)
                del stitch_buffers[tile_id]
                stitched_count += 1

for tile_id, buf in list(stitch_buffers.items()):
    flush_colab_tile(tile_id, buf)
    del stitch_buffers[tile_id]
    stitched_count += 1

# Đóng gói nén toàn bộ kết quả đánh giá thành 1 file .zip duy nhất
eval_zip_path = DRIVE_WORK_DIR / "segformer_mit_b2_rgb_eval_results.zip"
with zipfile.ZipFile(eval_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for item in [
        DRIVE_WORK_DIR / "test_metrics_baseline_rgb.json",
        DRIVE_WORK_DIR / "training_curves_rgb_baseline.png",
        COMP_DIR,
        STITCH_DIR,
    ]:
        if item.is_file():
            zf.write(item, arcname=item.relative_to(DRIVE_WORK_DIR))
        elif item.is_dir():
            for sf in sorted(item.rglob("*.png")):
                zf.write(sf, arcname=sf.relative_to(DRIVE_WORK_DIR))

print(f"\\nHoàn tất! Đã ghép {stitched_count} bình đồ 6000x6000 và đóng gói file ZIP tại: {eval_zip_path}")"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
        "accelerator": "GPU",
    },
    "cells": cells,
}

out_nb_path = Path(r"d:\datn cv\colab\Baseline_RGB_SegFormer_MiT_B2.ipynb")
out_nb_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_nb_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f"Đã tạo thành công Notebook tại: {out_nb_path}")

