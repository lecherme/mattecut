"""分割模型的统一封装：图片 → alpha（float32，0~1，与原图同尺寸）。

前处理和后处理照搬 rembg（MIT，https://github.com/danielgatis/rembg）的各个 session，
作为对比基线；改进放在别处，不改这里。
"""
from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (1.0, 1.0, 1.0))


@dataclass(frozen=True)
class Spec:
    file: str
    size: int
    norm: tuple
    post: str  # minmax | sigmoid_minmax | clip
    license: str
    commercial: bool


MODELS = {
    'u2netp': Spec('u2netp.onnx', 320, IMAGENET, 'minmax', 'Apache-2.0', True),
    'isnet': Spec('isnet-general-use.onnx', 1024, HALF, 'minmax', 'Apache-2.0', True),
    'birefnet-lite': Spec('BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx', 1024, IMAGENET, 'sigmoid_minmax', 'MIT', True),
    # 同一权重用 tools/export_birefnet.py 自己导出（原生 DeformConv），数字是输入尺寸，越小越省内存
    **{f'birefnet-lite-{s}': Spec(f'birefnet-lite-{s}.onnx', s, IMAGENET, 'sigmoid_minmax', 'MIT', True)
       for s in (1024, 768, 512, 384)},
    # BiRefNet_lite-matting（按软 alpha 训练，训练集含 AIM-500，AIM 分数不可信）
    **{f'birefnet-lite-matting-{s}': Spec(f'birefnet-lite-matting-{s}.onnx', s, IMAGENET, 'sigmoid_minmax', 'MIT', True)
       for s in (1024, 768, 512)},
    # BiRefNet general，Swin-L 骨干、按 512 训练
    **{f'birefnet-res512-{s}': Spec(f'birefnet-res512-{s}.onnx', s, IMAGENET, 'sigmoid_minmax', 'MIT', True)
       for s in (512, 448, 384)},
    # 上面三档用 tools/quantize.py 动态 int8 量化（只量化权重），省约 1.1GB、精度不变
    **{f'birefnet-res512-{s}-q8': Spec(f'birefnet-res512-{s}-q8.onnx', s, IMAGENET, 'sigmoid_minmax', 'MIT', True)
       for s in (512, 448, 384)},
    'birefnet': Spec('BiRefNet-general-epoch_244.onnx', 1024, IMAGENET, 'sigmoid_minmax', 'MIT', True),
    'ben3': Spec('ben3.onnx', 1024, IMAGENET, 'clip', 'MIT', True),
    # 仅作效果参照，许可证不允许商用
    'rmbg2': Spec('bria-rmbg-2.0.onnx', 1024, IMAGENET, 'minmax', 'CC-BY-NC-4.0', False),
}

MODEL_DIR = Path(os.environ.get('MATTECUT_MODELS', Path.home() / '.cache/cutout-bench/models'))


class Segmenter:
    def __init__(self, name: str, threads: int = 2):
        self.name = name
        self.spec = MODELS[name]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False  # 实测：开着会多占 1GB 以上，速度几乎不变
        self.session = ort.InferenceSession(str(MODEL_DIR / self.spec.file), opts,
                                            providers=['CPUExecutionProvider'])
        self.input = self.session.get_inputs()[0].name

    def preprocess(self, img: Image.Image) -> np.ndarray:
        s = self.spec.size
        px = np.asarray(img.convert('RGB').resize((s, s), Image.Resampling.LANCZOS))
        x = px.astype(np.float32) / max(int(px.max()), 1)
        mean, std = self.spec.norm
        x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
        return x.transpose(2, 0, 1)[None]

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input: x})[0][0, 0]

    def postprocess(self, pred: np.ndarray, size: tuple) -> np.ndarray:
        post = self.spec.post
        if post == 'sigmoid_minmax':
            pred = 1 / (1 + np.exp(-pred))
        if post == 'clip':
            pred = np.clip(pred, 0, 1)
        else:
            pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-8)
        # 与 rembg 一致：先量化成 8 位，再用 LANCZOS 放大回原图尺寸
        mask = Image.fromarray((pred * 255).astype(np.uint8), mode='L').resize(size, Image.Resampling.LANCZOS)
        return np.asarray(mask, np.float32) / 255

    def __call__(self, img: Image.Image) -> np.ndarray:
        return self.postprocess(self.infer(self.preprocess(img)), img.size)
