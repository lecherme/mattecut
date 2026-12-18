"""读取评测集（HF parquet 格式）。数据不进仓库，默认在 ~/.cache/cutout-bench/data。

- aim500：AIM-500，500 张，人工标注的软 alpha，MIT
- dis-te1：DIS5K 的 TE1，500 张，二值标注；仅限非商业研究，禁止再分发
"""
import io
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

DATA_DIR = Path(os.environ.get('MATTECUT_DATA', Path.home() / '.cache/cutout-bench/data'))

DATASETS = {
    'aim500': ('AIM-500.parquet', 'mask'),
    'dis-te1': ('DIS_TE1.parquet', 'label'),
}


def load(name: str, limit: int = 0, every: int = 1):
    """逐张产出 (图片名, RGB 图, gt alpha float32 0~1)。every=K 时每 K 张取 1 张（DIS 按类别排序，均匀抽样用）。"""
    file, gt_col = DATASETS[name]
    table = pq.ParquetFile(DATA_DIR / file)
    n = i = 0
    for batch in table.iter_batches(batch_size=8, columns=['image_name', 'image', gt_col]):
        for row in batch.to_pylist():
            i += 1
            if (i - 1) % every:
                continue
            img = Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB')
            # AIM-500 的 alpha 存在颜色通道里，转 L 即可
            gt = Image.open(io.BytesIO(row[gt_col]['bytes'])).convert('L')
            if gt.size != img.size:
                gt = gt.resize(img.size, Image.Resampling.BILINEAR)
            yield row['image_name'], img, np.asarray(gt, np.float32) / 255
            n += 1
            if limit and n >= limit:
                return
