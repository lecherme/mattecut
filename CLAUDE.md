# mattecut

开源抠图库：只做抠图（图片 → alpha → 白底/透明图）。基于现有开源分割模型，目标是对标最强方案，并能在 2 核 CPU 小服务器上跑。toolbox（微信小程序工具箱，~/workspace/toolbox）的后端以后 git clone 本仓库来用，两个仓库互相独立，不要改 toolbox。

## 规则
- 回复用中文、简洁。
- 每完成一步停下来汇报：做了什么、改了哪些文件、下一步打算，等用户确认再继续。
- 小步提交。加依赖先说理由和体积。
- 判断"改进"一律靠 bench 跑分，不靠肉眼。

## 许可证约束
- 可商用：u2netp、isnet（Apache-2.0），birefnet、ben3、rembg 代码（MIT）。
- rmbg2（BRIA RMBG-2.0）CC BY-NC：只作效果参照，不能进产品。
- DIS5K：仅限非商业研究、禁止再分发 → 只用来跑分，不进仓库，不用于训练要商用的权重。AIM-500 是 MIT。
- 引用别人的代码要保留版权声明。

## 已知结论（2026-12-18，Ubuntu 16 核，onnxruntime 1.32）
- 2 线程、关内存池：u2netp 0.2s；isnet 1.5s，常驻约 460MB，峰值约 1GB；birefnet-lite 约 10s，峰值约 7GB。默认开内存池时 isnet 会到 1.5GB、birefnet-lite 到 12GB，速度几乎不变。
- 并发瓶颈是 CPU，不是内存：服务端应单 worker 排队，不要多实例。
- 用户最初看到的"最清晰"白底图是生成式模型重绘的（gpt-image），纯分割上限是原图清晰度；要接近只能加超分（如 Real-ESRGAN），未测。
- 有了 alpha 后，重心/外接框/轮廓/贴纸白边在 CPU 上约 20ms，可放到小程序本地。
- 自导出 birefnet-lite（原生 DeformConv，tools/export_birefnet.py）：AIM-500 前 100 张、2 线程，512 档 MAE 0.0158 / 1.2s / 1.36GB，768 档 0.0134 / 2.7s / 1.96GB，1024 档 0.0128 / 4.9s / 3.09GB（rembg 版 1024 是 6.9GB）。
- 边缘分块精修（512 粗跑 + 边缘 512 块在 1024 尺度重跑 + 防翻转）已放弃：MAE 只到 0.0145、12s/张，不如直接用 768 档。块看不到全图会把细长部分判成背景，小样本开发集结论不可外推。
- int8 静态量化（onnxruntime QDQ，MinMax 校准）不划算：768 档省 17% 内存、快 10%，但 MAE 0.0134→0.0145；只量化骨干精度回来了但内存不省（内存大头和掉精度都在解码器）。动态量化慢 60%。Percentile 校准在 16 核 31GB 开发机上爆内存。
- 保持宽高比（动态尺寸导出，宽高取 64 倍数）更差：同像素预算 MAE 0.0141（vs 0.0134），动态形状还更占内存更慢。模型是拉伸成正方形训练的。
- 主体裁剪二次推理（mattecut/crop.py，`bench.run --crop`）有效且内存不变：512 档 0.0158→0.0153（56/100 张触发，无一变差），768 档 0.0134→0.0131；触发时耗时约翻倍。
- 训练集污染：BiRefNet general 版训练用过 DIS-TEs（DIS 分数偏高），matting 版用过 AIM-500。干净评测集：thin / coift / davis-s（两边都没用过），AIM-500 对 general 版干净。
- birefnet-lite-matting 在干净集上全面差于 lite（IoU 低 0.1 左右），放弃。
- birefnet-res512（Swin-L、按 512 训练）是目前最优：同约 3GB 下全面好过 lite-1024。AIM-500 MAE：512 档 0.0090（大模型 1024 是 0.0086、8GB）、448 档 0.0100、384 档 0.0113；DAVIS-S 0.0061/0.0070/0.0096（lite-1024 0.0099）。峰值 3.04/2.82/2.45GB（含约 0.9GB 权重）；2 线程同轮测速约为 lite-768 耗时的 1.6/1.3/0.8 倍。裁剪对它同样小幅有效。
- res512 动态 int8 量化（tools/quantize.py，只量化权重，`birefnet-res512-{512,448,384}-q8`）：四个评测集精度与 fp32 持平，AIM-500 前 100 张峰值 2.03/1.68/1.39GB（省约 1.0–1.2GB），关睿频同轮测速 384/448 档快 9%/17%。lite 不适用（内存大头是中间数据）。叠加裁剪后 448-q8 在四个集上全面好过 fp32 lite-768/1024；DAVIS-S MAE 512/448/384-q8+裁剪 0.0060/0.0060/0.0073。峰值随原图尺寸变化，大图可到 +0.2GB。
- rembg 的 `decontaminate_cutout`（pymatting 估前景色）可去毛发外沿的背景色残留，未测。

## 资源位置
- 实体在移动硬盘 /data/sdc/mattecut/（eval/ 评测集、train/ 训练集、models/、weights/、exported/），~/.cache/cutout-bench/ 下同名目录是软链接（data → eval）；硬盘没挂载时跑分会报错。export-venv 和 BiRefNet 源码留在 M.2。
- train/ 只放许可证允许商用的数据（目前只有 AIM-500 是 MIT）；DIS5K、ThinObject-5K、COIFT、DAVIS-S 是非商用，只能放 eval/ 跑分。
- 模型：~/.cache/cutout-bench/models（rembg release 的 ONNX + 自导出的 birefnet-lite-*；`MATTECUT_MODELS` 可改）
- 数据：~/.cache/cutout-bench/data（AIM-500、DIS_TE1、ThinObject-5K-test、COIFT-test、DAVIS-S-test 的 parquet；`MATTECUT_DATA` 可改）
- 结果：results/（不进 git）
- 国内下载 GitHub/HF 很慢（约 300KB/s～1MB/s），走 http_proxy；用 `curl -C -` 断点续传。

## 下一步
1. 跑完基线：6 个模型 × 2 个数据集（大模型可 --limit 抽样），速度另用 --threads 2 跑 20 张。
2. 逐项试改进，每项都跑分：去背景色、边缘带二次精修（快模型 + 只在边缘做 matting）、大图分块、量化、场景预设（证件照/商品/毛绒/打印）。
3. 稳定后整理成可 pip 安装的包 + 简单 HTTP 服务（单 worker 排队）。
