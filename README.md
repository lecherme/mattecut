# mattecut

只做抠图：图片 → alpha 遮罩 → 白底/透明图。基于开源分割模型，在 CPU 小服务器上也能用。

## 状态

评测基准阶段：先把现有开源模型在同一套数据和指标下跑分，再逐项尝试改进。

## 评测

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m bench.run isnet aim500 --threads 8      # 精度
.venv/bin/python -m bench.run isnet aim500 --threads 2 --limit 20   # 速度（模拟 2 核）
.venv/bin/python -m bench.report
```

模型放在 `~/.cache/cutout-bench/models`（环境变量 `MATTECUT_MODELS` 可改），数据放在 `~/.cache/cutout-bench/data`（`MATTECUT_DATA`）。两者都不进仓库。

| 评测集 | 内容 | 许可 |
|---|---|---|
| AIM-500 | 500 张，人工标注软 alpha（毛发、半透明） | MIT |
| DIS5K TE1 | 500 张，二值高精度标注 | 仅限非商业研究，禁止再分发；只用于跑分 |

指标：MAE、MSE、SAD（总和/1000，AIM 口径）、IoU（0.5 阈值）、边缘 MAE（GT 轮廓两侧约 1% 对角线宽度 + 半透明像素）。

## 模型

| 名称 | 许可 | 可商用 |
|---|---|---|
| u2netp | Apache-2.0 | 是 |
| isnet（DIS） | Apache-2.0 | 是 |
| birefnet / birefnet-lite | MIT | 是 |
| birefnet-lite-1024/768/512/384 | MIT | 是 |
| ben3 | MIT | 是 |
| rmbg2 | CC BY-NC 4.0 | **否**，仅作效果参照 |

ONNX 权重来自 rembg 的 release；`birefnet-lite-<尺寸>` 由 `tools/export_birefnet.py` 从官方权重自行导出（原生 DeformConv，内存约为 rembg 版的一半，输入越小越省）。前后处理照搬 [rembg](https://github.com/danielgatis/rembg)（MIT）作为基线。
