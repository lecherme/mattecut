"""评测指标。pred、gt 都是 float32、0~1、同尺寸。"""
import cv2
import numpy as np


def edge_band(gt: np.ndarray) -> np.ndarray:
    """边缘带：GT 轮廓两侧各约 1% 对角线宽度，加上 GT 里所有半透明像素。"""
    h, w = gt.shape
    r = max(3, round(0.01 * (h * h + w * w) ** 0.5))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    fg = (gt > 0.5).astype(np.uint8)
    band = cv2.dilate(fg, k) != cv2.erode(fg, k)
    return band | ((gt > 0.01) & (gt < 0.99))


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    diff = np.abs(pred - gt)
    p, g = pred > 0.5, gt > 0.5
    union = (p | g).sum()
    band = edge_band(gt)
    return {
        'mae': float(diff.mean()),
        'mse': float((diff ** 2).mean()),
        'sad': float(diff.sum() / 1000),  # AIM 论文的口径：总和 / 1000
        'iou': float((p & g).sum() / union) if union else 1.0,
        'edge_mae': float(diff[band].mean()) if band.any() else 0.0,
    }
