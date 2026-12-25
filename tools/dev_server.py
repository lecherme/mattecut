"""本机联调用的临时服务：POST 原图字节，返回灰度遮罩 PNG（255=主体）。只用标准库 + mattecut 已有依赖。

用法：python -m tools.dev_server [--model birefnet-res512-448-q8] [--fine-model 名称] [--port 39827]
/cutout 用 --model；指定了 --fine-model 时，/cutout-fine 用它。
默认只监听 127.0.0.1；手机联调用 --host 192.168.31.136（仅局域网）。单线程排队、无鉴权，不能直接上线。
"""
import argparse
import io
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from PIL import Image, ImageOps

from mattecut import Segmenter
from mattecut.crop import crop_twice

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 2048
Image.MAX_IMAGE_PIXELS = 24_000_000  # 超过即解码失败，防解压炸弹


def make_handler(segs, crop):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seg = segs.get(self.path)
            if not seg:
                return self.send_error(404)
            size = int(self.headers.get('Content-Length') or 0)
            if size > MAX_BYTES:
                return self.send_error(413, 'too large')
            body = self.rfile.read(size)
            if not body.startswith((b'\xff\xd8\xff', b'\x89PNG\r\n\x1a\n')):
                return self.send_error(415, 'jpeg or png only')
            try:
                # 手机照片常带 EXIF 旋转，按显示方向处理，遮罩才和小程序里看到的图对齐
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(body))).convert('RGB')
            except Exception:
                return self.send_error(400, 'decode failed')
            scale = min(1, MAX_SIDE / max(img.size))
            if scale < 1:
                img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
            # 裁剪二次推理精度略好，但触发时耗时翻倍
            alpha = crop_twice(seg, img)[0] if crop else seg(img)
            buf = io.BytesIO()
            Image.fromarray((alpha * 255).round().astype(np.uint8), 'L').save(buf, 'PNG')
            data = buf.getvalue()
            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='birefnet-res512-448-q8')
    ap.add_argument('--fine-model', help='精细模型，走 /cutout-fine')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=39827)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--no-crop', action='store_true', help='关闭裁剪二次推理，快一倍')
    a = ap.parse_args()
    segs = {'/cutout': Segmenter(a.model, a.threads)}
    if a.fine_model:
        segs['/cutout-fine'] = Segmenter(a.fine_model, a.threads)
    print(f'{a.model} / {a.fine_model} 已加载，http://{a.host}:{a.port}', flush=True)
    HTTPServer((a.host, a.port), make_handler(segs, not a.no_crop)).serve_forever()


if __name__ == '__main__':
    main()
