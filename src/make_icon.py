# -*- coding: utf-8 -*-
"""
生成「双色球」霓虹科技风图标 icon.ico（多尺寸）与预览 PNG。
设计：深色圆角底 + 红/蓝双球霓虹光晕 + 高光。
"""
import os
import numpy as np
from PIL import Image, ImageDraw

SIZE = 256
ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


def make(size=SIZE):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)

    # ---- 深色圆角底 ----
    base = np.zeros((size, size, 4), dtype=np.float32)
    base[..., 0] = 11   # R
    base[..., 1] = 16   # G
    base[..., 2] = 38   # B  (#0b1026)
    base[..., 3] = 255

    def add_sphere(cx, cy, r, hi, mid, edge, glow):
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        # 霓虹光晕（球体外围柔光，累加）
        gt = np.clip(d / (r * 1.9), 0, 1)
        ga = (1 - gt) ** 3 * 0.55
        for ch in range(3):
            base[..., ch] = np.clip(base[..., ch] + glow[ch] * ga * 255, 0, 255)
        # 球体径向渐变
        t = np.clip(d / r, 0, 1)
        inside = t < 1.0
        for ch in range(3):
            col = hi[ch] * (1 - t) ** 1.3 + mid[ch] * t * (1 - t) + edge[ch] * t
            base[..., ch] = np.where(inside, col, base[..., ch])
        # 球体不透明
        base[..., 3] = np.where(inside, 255, base[..., 3])
        return d, r

    # 红球（左）+ 蓝球（右）
    add_sphere(97, 122, 62, (255, 120, 138), (255, 45, 85), (120, 8, 40), (255, 45, 85))
    add_sphere(159, 134, 62, (122, 227, 255), (0, 194, 255), (8, 60, 120), (0, 194, 255))

    img = Image.fromarray(base.astype(np.uint8), "RGBA")

    # ---- 圆角裁切（四角透明） ----
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=52, fill=255)
    img.putalpha(mask)

    # ---- 霓虹描边 ----
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([3, 3, size - 4, size - 4], radius=50,
                           outline=(0, 200, 255, 200), width=3)

    # ---- 高光点 ----
    def highlight(cx, cy, r):
        d = ImageDraw.Draw(img)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 235))
    highlight(80, 100, 9)
    highlight(142, 112, 9)

    return img


def build():
    os.makedirs(ASSETS, exist_ok=True)
    img = make(SIZE)
    png = os.path.join(ASSETS, "icon_preview.png")
    ico = os.path.join(ASSETS, "icon.ico")
    img.save(png)
    img.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48),
                         (64, 64), (128, 128), (256, 256)])
    print(f"[图标] 预览 -> {png}")
    print(f"[图标] ICO  -> {ico}")


if __name__ == "__main__":
    build()
