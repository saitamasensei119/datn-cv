"""
Module đánh giá định lượng và hàm mất mát tách riêng cho bộ dữ liệu FLAIR-HUB (12 lớp chuẩn IGN).

Thiết kế hoàn toàn độc lập với ISPRS Potsdam (không chỉnh sửa src/inference_mask_rgb.py):
- Bảng 12 lớp chuẩn FLAIR (0..11) + ignore_index = 255 (7 lớp siêu hiếm/không xác định).
- Tích lũy chính xác:
    + Region-based  : IoU, F1, Precision, Recall từng lớp, mIoU-12, mF1-12, OA, Building IoU.
    + Group-based   : mIoU nhóm nhạy độ cao (Building, Deciduous, Coniferous, Brushwood)
                      và nhóm bề mặt nền (Impervious, Pervious, Bare soil, Water, Herbaceous).
    + Boundary-based: Boundary IoU (Cheng et al., CVPR 2021) với replicate padding và
                      boundary_dilation mặc định = 2 px (= 40 cm ở độ phân giải 20 cm/px).
- Hàm mất mát PresentClassCombinedCELossAndDiceLoss:
    + 0.5 * CrossEntropy(ignore_index=255) + 0.5 * Present-Class Macro Soft Dice.
    + Chỉ lấy trung bình Dice trên các lớp thực sự có mặt trong batch (gt_sum > 0) để tránh
      phạt oan các lớp hiếm (vineyard 0.20%, plowed 0.30%, water 0.8-1.7%) khi vắng mặt ở batch 8 ảnh.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 12 lớp chuẩn FLAIR (IGN, NeurIPS) với bảng màu trực quan phân biệt rõ ràng
FLAIR_CLASSES: List[Dict] = [
    {"id": 0,  "orig_cosia_id": 0,  "name": "Building",           "name_vi": "Tòa nhà",             "rgb": (219,  14, 154)},
    {"id": 1,  "orig_cosia_id": 3,  "name": "Impervious surface", "name_vi": "Bề mặt không thấm",   "rgb": (248,  12,   0)},
    {"id": 2,  "orig_cosia_id": 4,  "name": "Pervious surface",   "name_vi": "Bề mặt thấm/sỏi",     "rgb": (147, 142, 123)},
    {"id": 3,  "orig_cosia_id": 5,  "name": "Bare soil",          "name_vi": "Đất trống",           "rgb": (169, 113,   1)},
    {"id": 4,  "orig_cosia_id": 6,  "name": "Water",              "name_vi": "Mặt nước",            "rgb": ( 21,  83, 174)},
    {"id": 5,  "orig_cosia_id": 8,  "name": "Herbaceous",         "name_vi": "Thảm cỏ/thực vật thấp","rgb": ( 85, 255,   0)},
    {"id": 6,  "orig_cosia_id": 9,  "name": "Agricultural land",  "name_vi": "Đất nông nghiệp",     "rgb": (255, 243,  13)},
    {"id": 7,  "orig_cosia_id": 10, "name": "Plowed land",        "name_vi": "Đất cày",             "rgb": (228, 223, 124)},
    {"id": 8,  "orig_cosia_id": 11, "name": "Vineyard",           "name_vi": "Vườn nho",            "rgb": (102,   0, 130)},
    {"id": 9,  "orig_cosia_id": 12, "name": "Deciduous",          "name_vi": "Cây lá rộng",         "rgb": ( 70, 228, 131)},
    {"id": 10, "orig_cosia_id": 13, "name": "Coniferous",         "name_vi": "Cây lá kim",          "rgb": ( 25,  74,  38)},
    {"id": 11, "orig_cosia_id": 14, "name": "Brushwood",          "name_vi": "Cây bụi",             "rgb": (243, 166,  13)},
]

# Nhóm lớp nhạy độ cao (chịu tác động mạnh nhất của DSM vs nDSM) và nhóm bề mặt nền (~0 m)
HEIGHT_SENSITIVE_CLASS_IDS: List[int] = [0, 9, 10, 11]        # Building, Deciduous, Coniferous, Brushwood
GROUND_SURFACE_CLASS_IDS: List[int] = [1, 2, 3, 4, 5]         # Impervious, Pervious, Bare soil, Water, Herbaceous

FLAIR_PALETTE = np.array([c["rgb"] for c in FLAIR_CLASSES], dtype=np.uint8)
FLAIR_IGNORE_RGB = np.array([40, 40, 40], dtype=np.uint8)


def flair_mask_id_to_rgb(mask_id: np.ndarray) -> np.ndarray:
    """
    Chuyển mặt nạ nhãn (H, W) chứa {0..11, 255} sang ảnh màu trực quan RGB (H, W, 3) kiểu uint8.
    Điểm ảnh ignore (255) được tô xám đậm (40, 40, 40).
    """
    h, w = mask_id.shape
    rgb = np.broadcast_to(FLAIR_IGNORE_RGB, (h, w, 3)).copy()
    valid = (mask_id >= 0) & (mask_id < len(FLAIR_PALETTE))
    rgb[valid] = FLAIR_PALETTE[mask_id[valid]]
    return rgb


def save_flair_comparison_figure(
    out_path: Path | str,
    rgb_img: np.ndarray,
    gt_mask_id: np.ndarray,
    pred_mask_id: np.ndarray,
    stem: str,
    pred_title: str,
    elev_img: Optional[np.ndarray] = None,
    elev_title: Optional[str] = None,
    elev_cmap: str = "terrain",
    elev_vmin: Optional[float] = None,
    elev_vmax: Optional[float] = None,
    dpi: int = 180,
) -> None:
    """
    Xuất ảnh đối chiếu trực quan chuẩn báo cáo cho FLAIR-HUB (3 cột cho RGB hoặc 4 cột cho RGB + DSM/nDSM)
    kèm bảng chú giải màu đầy đủ 12 lớp FLAIR + Ignore/Other ở phía dưới, bảo đảm không bị cắt chiều dọc.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return

    gt_color = flair_mask_id_to_rgb(gt_mask_id)
    pred_color = flair_mask_id_to_rgb(pred_mask_id)

    has_elev = elev_img is not None
    ncols = 4 if has_elev else 3
    figsize = (19.6, 6.4) if has_elev else (15.2, 6.4)

    fig, axes = plt.subplots(1, ncols, figsize=figsize)

    axes[0].imshow(rgb_img)
    axes[0].set_title(f"RGB (FLAIR-HUB 20cm)\n{stem}", fontsize=10.5, fontweight="bold", pad=8)
    axes[0].axis("off")

    col = 1
    if has_elev:
        im_e = axes[col].imshow(elev_img, cmap=elev_cmap, vmin=elev_vmin, vmax=elev_vmax)
        axes[col].set_title(elev_title or "Độ cao (m)", fontsize=10.5, fontweight="bold", pad=8)
        axes[col].axis("off")
        cbar = fig.colorbar(im_e, ax=axes[col], fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8.5)
        col += 1

    axes[col].imshow(gt_color)
    axes[col].set_title("Ground Truth\n(12 lớp chuẩn FLAIR)", fontsize=10.5, fontweight="bold", pad=8)
    axes[col].axis("off")

    axes[col + 1].imshow(pred_color)
    axes[col + 1].set_title(pred_title, fontsize=10.5, fontweight="bold", pad=8)
    axes[col + 1].axis("off")

    # Bảng chú giải màu 12 lớp FLAIR + Ignore/Other xếp gọn 2 hàng ở đáy ảnh
    legend_handles = [
        Patch(
            facecolor=tuple(c / 255.0 for c in cls["rgb"]),
            edgecolor="#333333",
            linewidth=0.6,
            label=f"{cls['id']}: {cls['name']}",
        )
        for cls in FLAIR_CLASSES
    ]
    legend_handles.append(
        Patch(
            facecolor=tuple(c / 255.0 for c in FLAIR_IGNORE_RGB.tolist()),
            edgecolor="#333333",
            linewidth=0.6,
            label="255: Ignore/Other",
        )
    )

    fig.subplots_adjust(left=0.015, right=0.985, top=0.87, bottom=0.17, wspace=0.12)
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=7,
        fontsize=9.0,
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#cccccc",
        handlelength=1.4,
        handleheight=1.1,
        columnspacing=1.1,
    )

    plt.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


class PresentClassCombinedCELossAndDiceLoss(nn.Module):
    """
    Hàm mất mát kết hợp tối ưu cho phân đoạn 12 lớp mất cân bằng FLAIR-HUB:
        L_total = ce_weight * L_CE(ignore_index=255) + dice_weight * L_PresentMacroSoftDice

    Khác biệt quan trọng so với bản 6 lớp Potsdam:
    - Trong batch 8 ảnh, các lớp hiếm (vineyard 0.20%, plowed 0.30%, water 0.8-1.7%) thường vắng mặt (gt_sum == 0).
    - Nếu tính trung bình Soft Dice trên cả 12 lớp, lớp vắng mặt sẽ chịu phạt oan gần 1.0 dù dự đoán rất nhỏ,
      dễ đẩy logit lớp hiếm về âm vô cùng.
    - Do đó, Soft Dice chỉ lấy trung bình trên các lớp thực sự xuất hiện trong batch (gt_sum > 0),
      trong khi CrossEntropy vẫn chịu trách nhiệm phạt False Positive trên mọi pixel hợp lệ.
    """

    def __init__(
        self,
        num_classes: int = 12,
        ignore_index: int = 255,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid_mask = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        if not valid_mask.any():
            return logits.sum() * 0.0

        loss_ce = self.ce_loss(logits, targets)

        probs = torch.softmax(logits, dim=1)
        targets_clamped = torch.where(valid_mask, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(targets_clamped, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        valid_mask_4d = valid_mask.unsqueeze(1).float()

        probs = probs * valid_mask_4d
        one_hot = one_hot * valid_mask_4d

        dims = (0, 2, 3)
        gt_sum = torch.sum(one_hot, dim=dims)
        intersection = torch.sum(probs * one_hot, dim=dims)
        cardinality = torch.sum(probs + one_hot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        present = gt_sum > 0.5
        if present.any():
            loss_dice = 1.0 - dice_per_class[present].mean()
        else:
            loss_dice = 1.0 - dice_per_class.mean()

        return self.ce_weight * loss_ce + self.dice_weight * loss_dice


class FLAIRSegmentationMetricsAccumulator:
    """
    Bộ tích lũy ma trận nhầm lẫn và Boundary IoU cho 12 lớp chuẩn FLAIR-HUB.
    - boundary_dilation mặc định = 2 px (= 40 cm ở độ phân giải 20 cm/px của FLAIR-HUB,
      tương đương ý nghĩa vật lý với 5 px = 25 cm ở độ phân giải 5 cm/px của Potsdam).
    """

    def __init__(self, num_classes: int = 12, ignore_index: int = 255, boundary_dilation: int = 2):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.boundary_dilation = boundary_dilation
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.boundary_inter = np.zeros(num_classes, dtype=np.int64)
        self.boundary_union = np.zeros(num_classes, dtype=np.int64)

    def reset(self):
        self.confusion_matrix.fill(0)
        self.boundary_inter.fill(0)
        self.boundary_union.fill(0)

    def _update_boundary_iou(self, preds_t: torch.Tensor, targets_t: torch.Tensor):
        if preds_t.ndim == 2:
            preds_t = preds_t.unsqueeze(0)
            targets_t = targets_t.unsqueeze(0)

        valid_mask = (targets_t != self.ignore_index) & (targets_t >= 0) & (targets_t < self.num_classes)
        if not valid_mask.any():
            return

        safe_targets = torch.where(valid_mask, targets_t, torch.zeros_like(targets_t))
        safe_preds = torch.where(
            (preds_t >= 0) & (preds_t < self.num_classes),
            preds_t,
            torch.zeros_like(preds_t),
        )

        gt_oh = F.one_hot(safe_targets.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        pred_oh = F.one_hot(safe_preds.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_f = valid_mask.unsqueeze(1).float()
        gt_oh = gt_oh * valid_f
        pred_oh = pred_oh * valid_f

        d = self.boundary_dilation
        kernel_size = 2 * d + 1

        gt_pad = F.pad(gt_oh, (d, d, d, d), mode="replicate")
        pred_pad = F.pad(pred_oh, (d, d, d, d), mode="replicate")

        gt_eroded = -F.max_pool2d(-gt_pad, kernel_size=kernel_size, stride=1)
        pred_eroded = -F.max_pool2d(-pred_pad, kernel_size=kernel_size, stride=1)

        gt_boundary = ((gt_oh - gt_eroded) > 0.5) & valid_mask.unsqueeze(1)
        pred_boundary = ((pred_oh - pred_eroded) > 0.5) & valid_mask.unsqueeze(1)

        inter_c = (gt_boundary & pred_boundary).sum(dim=(0, 2, 3)).detach().cpu().numpy().astype(np.int64)
        union_c = (gt_boundary | pred_boundary).sum(dim=(0, 2, 3)).detach().cpu().numpy().astype(np.int64)

        self.boundary_inter += inter_c
        self.boundary_union += union_c

    def update(self, preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray):
        preds_t = torch.from_numpy(preds) if isinstance(preds, np.ndarray) else preds.detach()
        targets_t = torch.from_numpy(targets) if isinstance(targets, np.ndarray) else targets.detach()

        if preds_t.device != targets_t.device:
            targets_t = targets_t.to(preds_t.device)

        self._update_boundary_iou(preds_t, targets_t)

        preds_np = preds_t.cpu().numpy().ravel()
        targets_np = targets_t.cpu().numpy().ravel()

        valid = (targets_np != self.ignore_index) & (targets_np >= 0) & (targets_np < self.num_classes)
        if not np.any(valid):
            return

        preds_np = preds_np[valid]
        targets_np = targets_np[valid]

        indices = self.num_classes * targets_np + preds_np
        counts = np.bincount(indices, minlength=self.num_classes ** 2)
        self.confusion_matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict:
        cm = self.confusion_matrix.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        union = tp + fp + fn

        iou_per_class = np.where(union > 0, tp / np.maximum(union, 1e-12), 0.0)
        f1_per_class = np.where((2.0 * tp + fp + fn) > 0, (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-12), 0.0)
        precision_per_class = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1e-12), 0.0)
        recall_per_class = np.where((tp + fn) > 0, tp / np.maximum(tp + fn, 1e-12), 0.0)
        biou_per_class = np.where(
            self.boundary_union > 0,
            self.boundary_inter.astype(np.float64) / np.maximum(self.boundary_union.astype(np.float64), 1e-12),
            0.0,
        )

        active_classes = union > 0
        overall_acc = tp.sum() / np.maximum(cm.sum(), 1e-12)
        mean_iou = float(np.mean(iou_per_class[active_classes])) if np.any(active_classes) else 0.0
        mean_f1 = float(np.mean(f1_per_class[active_classes])) if np.any(active_classes) else 0.0

        active_biou = self.boundary_union > 0
        mean_biou = float(np.mean(biou_per_class[active_biou])) if np.any(active_biou) else 0.0

        # Trung bình cho nhóm lớp nhạy độ cao & nhóm bề mặt nền
        height_ids = [i for i in HEIGHT_SENSITIVE_CLASS_IDS if i < self.num_classes and union[i] > 0]
        ground_ids = [i for i in GROUND_SURFACE_CLASS_IDS if i < self.num_classes and union[i] > 0]
        miou_height = float(np.mean(iou_per_class[height_ids])) if height_ids else 0.0
        miou_ground = float(np.mean(iou_per_class[ground_ids])) if ground_ids else 0.0

        per_class_report = []
        for idx, cls_info in enumerate(FLAIR_CLASSES[: self.num_classes]):
            gt_pixels = int(cm[idx, :].sum())
            per_class_report.append(
                {
                    "class_id": idx,
                    "orig_cosia_id": cls_info["orig_cosia_id"],
                    "name": cls_info["name"],
                    "name_vi": cls_info["name_vi"],
                    "gt_pixels": gt_pixels,
                    "iou": round(float(iou_per_class[idx]) * 100.0, 2),
                    "biou": round(float(biou_per_class[idx]) * 100.0, 2),
                    "f1": round(float(f1_per_class[idx]) * 100.0, 2),
                    "precision": round(float(precision_per_class[idx]) * 100.0, 2),
                    "recall": round(float(recall_per_class[idx]) * 100.0, 2),
                }
            )

        building_iou = per_class_report[0]["iou"] if len(per_class_report) > 0 else 0.0
        building_biou = per_class_report[0]["biou"] if len(per_class_report) > 0 else 0.0

        return {
            "mIoU_12_classes": round(mean_iou * 100.0, 2),
            "mBIoU_12_classes": round(mean_biou * 100.0, 2),
            "mF1_12_classes": round(mean_f1 * 100.0, 2),
            "mIoU_height_classes": round(miou_height * 100.0, 2),
            "mIoU_ground_classes": round(miou_ground * 100.0, 2),
            "building_iou": building_iou,
            "building_biou": building_biou,
            "overall_accuracy": round(float(overall_acc) * 100.0, 2),
            "num_active_classes": int(np.sum(active_classes)),
            "boundary_dilation_px": self.boundary_dilation,
            "per_class": per_class_report,
            "confusion_matrix": self.confusion_matrix.tolist(),
        }
