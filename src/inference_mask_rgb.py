"""
Module đánh giá định lượng (mIoU, F1, OA, Per-class Metrics, Confusion Matrix)
và xuất mặt nạ dự đoán Mask_RGB (cả mảnh 512x512 lẫn ghép bình đồ 6000x6000).
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from src.dataset import IMAGENET_MEAN, IMAGENET_STD, POTSDAM_CLASSES, mask_id_to_rgb


class SegmentationMetricsAccumulator:
    """Tính toán chính xác ma trận nhầm lẫn tích lũy và các chỉ số mIoU, F1, OA trên toàn tập."""

    def __init__(self, num_classes: int = 6, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self):
        self.confusion_matrix.fill(0)

    def update(self, preds: torch.Tensor | np.ndarray, targets: torch.Tensor | np.ndarray):
        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        preds = preds.ravel()
        targets = targets.ravel()

        valid = (targets != self.ignore_index) & (targets >= 0) & (targets < self.num_classes)
        preds = preds[valid]
        targets = targets[valid]

        indices = self.num_classes * targets + preds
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

        overall_acc = tp.sum() / np.maximum(cm.sum(), 1e-12)
        mean_iou = float(np.mean(iou_per_class))
        mean_f1 = float(np.mean(f1_per_class))

        # mIoU và mF1 không tính lớp Clutter/Background (theo thông lệ bài báo ISPRS Potsdam)
        mean_iou_no_clutter = float(np.mean(iou_per_class[:5]))
        mean_f1_no_clutter = float(np.mean(f1_per_class[:5]))

        per_class_report = []
        for idx, cls_info in enumerate(POTSDAM_CLASSES):
            per_class_report.append({
                "class_id": idx,
                "name": cls_info["name"],
                "name_vi": cls_info["name_vi"],
                "iou": round(float(iou_per_class[idx]) * 100, 2),
                "f1": round(float(f1_per_class[idx]) * 100, 2),
                "precision": round(float(precision_per_class[idx]) * 100, 2),
                "recall": round(float(recall_per_class[idx]) * 100, 2),
            })

        return {
            "mIoU_all_6_classes": round(mean_iou * 100, 2),
            "mIoU_5_foreground_classes": round(mean_iou_no_clutter * 100, 2),
            "mF1_all_6_classes": round(mean_f1 * 100, 2),
            "mF1_5_foreground_classes": round(mean_f1_no_clutter * 100, 2),
            "overall_accuracy": round(float(overall_acc) * 100, 2),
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

