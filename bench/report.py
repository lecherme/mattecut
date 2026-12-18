"""汇总 results/*/*.json 成 Markdown 表。用法：python -m bench.report"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for ds in sorted((ROOT / 'results').iterdir()):
    rows = [json.loads(p.read_text()) for p in sorted(ds.glob('*.json'))]
    if not rows:
        continue
    rows.sort(key=lambda r: r['mae'])
    print(f'\n### {ds.name}\n')
    print('| 模型 | tag | 张数 | MAE↓ | 边缘 MAE↓ | SAD↓ | IoU↑ | 推理 ms（线程） | 峰值内存 MB | 可商用 |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['model']} | {r.get('tag') or '—'} | {r['n']} | {r['mae']:.4f} | {r['edge_mae']:.4f} | {r['sad']:.1f} | {r['iou']:.3f} "
              f"| {r['infer_ms_median']:.0f}（{r['threads']}） | {r['peak_rss_mb']:.0f} | {'是' if r['commercial'] else '否'} |")
