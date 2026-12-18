"""跑一个模型 × 一个评测集，写 results/<数据集>/<模型>.jsonl（逐张）和 .json（汇总）。

用法：python -m bench.run isnet aim500 [--threads 8] [--limit 50] [--save-alpha] [--tag t2] [--every 5]

每次只跑一个组合，峰值内存才干净。精度可以多线程跑；速度另用 --threads 2 跑少量图测。
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mattecut import Segmenter
from bench import datasets
from bench.metrics import score

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('dataset')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--save-alpha', action='store_true', help='保存预测 alpha，供后续肉眼对比')
    ap.add_argument('--every', type=int, default=1, help='每 K 张取 1 张，均匀抽样')
    ap.add_argument('--tag', default='', help='结果文件名后缀，避免覆盖其他配置的结果')
    a = ap.parse_args()

    out = ROOT / 'results' / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    stem = f'{a.model}.{a.tag}' if a.tag else a.model
    alpha_dir = out / 'alpha' / stem
    if a.save_alpha:
        alpha_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    seg = Segmenter(a.model, a.threads)
    load_s = time.perf_counter() - t0

    rows = []
    with open(out / f'{stem}.jsonl', 'w') as f:
        for name, img, gt in datasets.load(a.dataset, a.limit, a.every):
            t1 = time.perf_counter()
            x = seg.preprocess(img)
            t2 = time.perf_counter()
            raw = seg.infer(x)
            t3 = time.perf_counter()
            pred = seg.postprocess(raw, img.size)
            t4 = time.perf_counter()
            r = {'image': name, 'w': img.width, 'h': img.height, **score(pred, gt),
                 'infer_ms': (t3 - t2) * 1000, 'total_ms': (t4 - t1) * 1000}
            rows.append(r)
            f.write(json.dumps(r) + '\n')
            if a.save_alpha:
                Image.fromarray((pred * 255).round().astype(np.uint8)).save(alpha_dir / f'{Path(name).stem}.png')
            print(f'{len(rows):4d} {name} mae={r["mae"]:.4f} edge={r["edge_mae"]:.4f} {r["infer_ms"]:.0f}ms', flush=True)

    keys = ['mae', 'mse', 'sad', 'iou', 'edge_mae', 'infer_ms', 'total_ms']
    summary = {
        'model': a.model, 'tag': a.tag, 'dataset': a.dataset, 'n': len(rows), 'every': a.every, 'threads': a.threads,
        'license': seg.spec.license, 'commercial': seg.spec.commercial,
        'load_s': load_s,
        'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        **{k: float(np.mean([r[k] for r in rows])) for k in keys},
        'infer_ms_median': float(np.median([r['infer_ms'] for r in rows])),
    }
    (out / f'{stem}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
