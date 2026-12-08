"""
Module đánh giá định lượng (mIoU, F1, OA, Per-class Metrics, Confusion Matrix)
và xuất mặt nạ dự đoán Mask_RGB (cả mảnh 512x512 lẫn ghép bình đồ 6000x6000).
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, POTSDAM_CLASSES, mask_id_to_rgb


class SegmentationMetricsAccumulator:
    """
    Tính toán chính xác ma trận nhầm lẫn tích lũy và các chỉ số:
    - Region-based: IoU, F1, Precision, Recall, mIoU (5 lớp ISPRS & 6 lớp), OA
    - Boundary-based (Cheng et al., CVPR 2021): Boundary IoU (BIoU) từng lớp, Building BIoU, mBIoU (5 lớp ISPRS & 6 lớp)
      với đệm lặp biên (replicate padding) để triệt tiêu biên giả tại 4 cạnh mảnh cắt 512x512.
    """

    def __init__(self, num_classes: int = 6, ignore_index: int = 255, boundary_dilation: int = 5):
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
        """
        Tính giao và hợp của dải biên nội bộ độ dày d = self.boundary_dilation (mặc định 5 px = 25 cm)
        cho tất cả các lớp song song bằng phép co hình thái học (Morphological Erosion qua MaxPool2d)
        kết hợp đệm lặp biên (mode='replicate') để khử biên cắt khung ảnh.
        """
        if preds_t.ndim == 2:
            preds_t = preds_t.unsqueeze(0)
            targets_t = targets_t.unsqueeze(0)

        valid_mask = (targets_t != self.ignore_index) & (targets_t >= 0) & (targets_t < self.num_classes)
        safe_targets = torch.where(valid_mask, targets_t, torch.zeros_like(targets_t))
        safe_preds = torch.where(
            (preds_t >= 0) & (preds_t < self.num_classes),
            preds_t,
            torch.zeros_like(preds_t),
        )

        # One-hot: (B, H, W, C) -> (B, C, H, W) kiểu float32
        gt_oh = F.one_hot(safe_targets.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        pred_oh = F.one_hot(safe_preds.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_f = valid_mask.unsqueeze(1).float()
        gt_oh = gt_oh * valid_f
        pred_oh = pred_oh * valid_f

        d = self.boundary_dilation
        kernel_size = 2 * d + 1

        # Replicate padding ở 4 cạnh mảnh cắt để tòa nhà/vật thể bị cắt ngang ở rìa mảnh không sinh biên giả
        gt_pad = F.pad(gt_oh, (d, d, d, d), mode="replicate")
        pred_pad = F.pad(pred_oh, (d, d, d, d), mode="replicate")

        gt_eroded = -F.max_pool2d(-gt_pad, kernel_size=kernel_size, stride=1)
        pred_eroded = -F.max_pool2d(-pred_pad, kernel_size=kernel_size, stride=1)

        # Dải biên nội bộ B_d(M) = (M - Erode_d(M)) & valid_mask
        gt_boundary = ((gt_oh - gt_eroded) > 0.5) & valid_mask.unsqueeze(1)
        pred_boundary = ((pred_oh - pred_eroded) > 0.5) & valid_mask.unsqueeze(1)

        inter_c = (gt_boundary & pred_boundary).sum(dim=(0, 2, 3)).detach().cpu().numpy().astype(np.int64)
        union_c = (gt_boundary | pred_boundary).sum(dim=(0, 2, 3)).detach().cpu().numpy().astype(np.int64)

        self.boundary_inter += inter_c
        self.boundary_union += union_c

    def update(self, preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray):
        if isinstance(preds, np.ndarray):
            preds_t = torch.from_numpy(preds)
        else:
            preds_t = preds.detach()

        if isinstance(targets, np.ndarray):
            targets_t = torch.from_numpy(targets)
        else:
            targets_t = targets.detach()

        if preds_t.device != targets_t.device:
            targets_t = targets_t.to(preds_t.device)

        self._update_boundary_iou(preds_t, targets_t)

        preds_np = preds_t.cpu().numpy().ravel()
        targets_np = targets_t.cpu().numpy().ravel()

        valid = (targets_np != self.ignore_index) & (targets_np >= 0) & (targets_np < self.num_classes)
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

        iou_per_class = tp / np.maximum(tp + fp + fn, 1e-12)
        f1_per_class = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-12)
        precision_per_class = tp / np.maximum(tp + fp, 1e-12)
        recall_per_class = tp / np.maximum(tp + fn, 1e-12)
        biou_per_class = self.boundary_inter.astype(np.float64) / np.maximum(
            self.boundary_union.astype(np.float64), 1e-12
        )

        overall_acc = tp.sum() / np.maximum(cm.sum(), 1e-12)
        mean_iou = float(np.mean(iou_per_class))
        mean_f1 = float(np.mean(f1_per_class))
        mean_biou = float(np.mean(biou_per_class))

        # mIoU, mF1 và mBIoU không tính lớp Clutter/Background (theo thông lệ bài báo ISPRS Potsdam)
        mean_iou_no_clutter = float(np.mean(iou_per_class[:5]))
        mean_f1_no_clutter = float(np.mean(f1_per_class[:5]))
        mean_biou_no_clutter = float(np.mean(biou_per_class[:5]))

        per_class_report = []
        for idx, cls_info in enumerate(POTSDAM_CLASSES):
            per_class_report.append({
                "class_id": idx,
                "name": cls_info["name"],
                "name_vi": cls_info["name_vi"],
                "iou": round(float(iou_per_class[idx]) * 100, 2),
                "biou": round(float(biou_per_class[idx]) * 100, 2),
                "f1": round(float(f1_per_class[idx]) * 100, 2),
                "precision": round(float(precision_per_class[idx]) * 100, 2),
                "recall": round(float(recall_per_class[idx]) * 100, 2),
            })

        building_iou = per_class_report[1]["iou"] if len(per_class_report) > 1 else 0.0
        building_biou = per_class_report[1]["biou"] if len(per_class_report) > 1 else 0.0

        return {
            "mIoU_all_6_classes": round(mean_iou * 100, 2),
            "mIoU_5_foreground_classes": round(mean_iou_no_clutter * 100, 2),
            "mBIoU_all_6_classes": round(mean_biou * 100, 2),
            "mBIoU_5_foreground_classes": round(mean_biou_no_clutter * 100, 2),
            "building_iou": building_iou,
            "building_biou": building_biou,
            "mF1_all_6_classes": round(mean_f1 * 100, 2),
            "mF1_5_foreground_classes": round(mean_f1_no_clutter * 100, 2),
            "overall_accuracy": round(float(overall_acc) * 100, 2),
            "boundary_dilation_px": self.boundary_dilation,
            "per_class": per_class_report,
            "confusion_matrix": self.confusion_matrix.tolist(),
        }


@torch.no_grad()
def reconstruct_full_6000x6000_mask(
    model: torch.nn.Module,
    full_rgb_image: np.ndarray,
    grid_offsets: List[int],
    patch_size: int = 512,
    device: str = "cuda",
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """
    Suy luận cửa sổ trượt trên toàn bộ bình đồ trực giao 6000x6000 (hoặc ảnh lớn bất kỳ),
    tích lũy xác suất ở các vùng chồng lấn (overlap) và xuất ra mặt nạ Mask_RGB hoàn chỉnh.
    """
    model.eval()
    h, w, _ = full_rgb_image.shape
    num_classes = model.num_classes

    prob_accumulator = np.zeros((num_classes, h, w), dtype=np.float32)
    count_accumulator = np.zeros((1, h, w), dtype=np.float32)

    coords = [(y0, x0) for y0 in grid_offsets for x0 in grid_offsets]
    for start_idx in range(0, len(coords), batch_size):
        batch_coords = coords[start_idx : start_idx + batch_size]
        batch_tensors = []
        for y0, x0 in batch_coords:
            patch_np = full_rgb_image[y0 : y0 + patch_size, x0 : x0 + patch_size, :]
            patch_pil = Image.fromarray(patch_np, mode="RGB")
            t = TF.normalize(TF.to_tensor(patch_pil), mean=IMAGENET_MEAN, std=IMAGENET_STD)
            batch_tensors.append(t)

        batch_input = torch.stack(batch_tensors, dim=0).to(device)
        with torch.amp.autocast("cuda", enabled=(device != "cpu")):
            out = model(batch_input)
            probs = out["probs"].float().cpu().numpy()

        for idx, (y0, x0) in enumerate(batch_coords):
            prob_accumulator[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += probs[idx]
            count_accumulator[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += 1.0

    avg_probs = prob_accumulator / np.maximum(count_accumulator, 1.0)
    mask_rgb_id = np.argmax(avg_probs, axis=0).astype(np.uint8)
    mask_rgb_color = mask_id_to_rgb(mask_rgb_id)

    return {
        "mask_id": mask_rgb_id,
        "mask_color": mask_rgb_color,
        "probs": avg_probs,
    }

