"""主体裁剪二次推理：全图推一次，取主体外接框加边距裁出来再推一次，贴回原位。

主体在画面里越小，第二次相当于用越高的分辨率看主体；裁剪块包含完整主体，模型不缺上下文。
两次推理用同一个模型、先后执行，峰值内存不变；触发裁剪时耗时约翻倍。
"""
import numpy as np
from PIL import Image

from .models import Segmenter


def crop_twice(seg: Segmenter, img: Image.Image, max_area: float = 0.8,
               margin: float = 0.1) -> tuple[np.ndarray, float]:
    """返回 (原图尺寸的 alpha float32 0~1, 裁剪框占原图面积比；0 = 没裁)。

    max_area：裁剪框面积达到原图这个比例就不做第二次（收益太小）；
    margin：外接框四周各扩出 长边×margin + 16 像素。
    """
    alpha = seg(img)
    ys, xs = np.nonzero(alpha > 0.05)
    if not len(xs):
        return alpha, 0.0
    W, H = img.size
    m = margin * max(xs.max() - xs.min(), ys.max() - ys.min()) + 16
    x0, x1 = int(max(0, xs.min() - m)), int(min(W, xs.max() + 1 + m))
    y0, y1 = int(max(0, ys.min() - m)), int(min(H, ys.max() + 1 + m))
    area = (x1 - x0) * (y1 - y0) / (W * H)
    if area >= max_area:
        return alpha, 0.0
    alpha = alpha.copy()
    alpha[y0:y1, x0:x1] = seg(img.crop((x0, y0, x1, y1)))
    return alpha, area
