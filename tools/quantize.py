"""ONNX 动态 int8 量化：只把 Conv/MatMul/Gemm 权重存成 8 位（逐通道），激活保持 fp32。

对权重占内存大头的模型（birefnet-res512，权重约 0.9GB）省约 1.1GB、精度不变；
对中间数据占大头的模型（birefnet-lite）基本不省还变慢。
需要 onnx 包，在 export-venv 里跑：python tools/quantize.py <fp32.onnx> <out.onnx>
"""
import os
import sys

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

src, out = sys.argv[1:3]
pre = out + '.pre.onnx'
quant_pre_process(src, pre, skip_symbolic_shape=True)
quantize_dynamic(pre, out, weight_type=QuantType.QInt8, op_types_to_quantize=['Conv', 'MatMul', 'Gemm'],
                 per_channel=True)
os.remove(pre)
print('saved', out)
