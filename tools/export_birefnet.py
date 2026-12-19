"""从 BiRefNet 官方权重导出 ONNX：可变形卷积导出为原生 DeformConv（opset 19），输入尺寸可选。

为什么要自己导出：rembg 发布的 birefnet ONNX 用 deform_conv2d_onnx_exporter 把可变形卷积拆成
大量 Gather 等基础算子，1024 输入下推理峰值约 6.9GB；原生 DeformConv 版输出与 PyTorch 一致，
峰值约 3.1GB、速度快近一倍。输入尺寸越小内存越省（512 约 1.3GB）。

依赖只用于导出，不进 requirements.txt，建议单独建环境：
  python3 -m venv ~/.cache/cutout-bench/export-venv
  ~/.cache/cutout-bench/export-venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ~/.cache/cutout-bench/export-venv/bin/pip install timm einops kornia "numpy<2" opencv-python-headless \
      scipy scikit-image huggingface-hub onnx onnxscript
  git clone https://github.com/ZhengPeng7/BiRefNet ~/.cache/cutout-bench/BiRefNet
  curl -L -o ~/.cache/cutout-bench/weights/BiRefNet-general-bb_swin_v1_tiny-epoch_232.pth \
      https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-general-bb_swin_v1_tiny-epoch_232.pth

用法：
  export-venv/bin/python tools/export_birefnet.py <BiRefNet 仓库> <权重.pth> <输出.onnx> <尺寸> [--bb swin_v1_t]

注意：会改写 BiRefNet 仓库里 config.py 的骨干选择（与官方 pth2onnx 教程做法相同）。

BiRefNet 代码与权重：MIT License, Copyright (c) 2024 ZhengPeng，https://github.com/ZhengPeng7/BiRefNet
"""
import argparse
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('repo', type=Path)
ap.add_argument('weights')
ap.add_argument('out')
ap.add_argument('size', type=int)
ap.add_argument('--bb', default='swin_v1_t', help='骨干，需与权重一致（lite = swin_v1_t）')
a = ap.parse_args()

# 在 config.py 的骨干列表里选中 --bb
cfg = a.repo / 'config.py'
src = cfg.read_text()
m = re.search(r"self\.bb = \[(.*?)\]\[(\d+)\]", src, re.S)
names = re.findall(r"'([^']+)'", m.group(1))
src = src[:m.start(2)] + str(names.index(a.bb)) + src[m.end(2):]
cfg.write_text(src)
sys.path.insert(0, str(a.repo))

import torch  # noqa: E402
import torchvision  # noqa: E402,F401  注册 torchvision::deform_conv2d
from onnxscript import opset19 as op  # noqa: E402
from utils import check_state_dict  # noqa: E402
from models.birefnet import BiRefNet  # noqa: E402

net = BiRefNet(bb_pretrained=False)
net.load_state_dict(check_state_dict(torch.load(a.weights, map_location='cpu', weights_only=True)))
net.eval()


class Final(torch.nn.Module):
    """推理时 BiRefNet 返回多尺度列表，只导出最后一个（最终结果，logits）。"""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[-1]


def deform_conv2d(input, weight, offset, mask, bias, stride_h, stride_w, pad_h, pad_w,
                  dil_h, dil_w, n_weight_grps, n_offset_grps, use_mask):
    return op.DeformConv(input, weight, offset, bias, mask,
                         strides=[stride_h, stride_w], pads=[pad_h, pad_w, pad_h, pad_w],
                         dilations=[dil_h, dil_w], group=n_weight_grps, offset_group=n_offset_grps)


with torch.no_grad():
    prog = torch.onnx.export(
        Final(net), (torch.randn(1, 3, a.size, a.size),), dynamo=True, opset_version=19,
        input_names=['input_image'], output_names=['output_image'],
        custom_translation_table={torch.ops.torchvision.deform_conv2d.default: deform_conv2d},
    )
prog.save(a.out)
print('saved', a.out)
