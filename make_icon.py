"""アプリのアイコン（build/icon.icns）を作る。build_app.sh から呼ばれる。

左半分はノイズのある画像、右半分はノイズを除去した画像を表す。
"""

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 1024
OUT = Path(__file__).parent / "build"


def draw() -> Image.Image:
    s = SIZE
    y, x = np.mgrid[0:s, 0:s] / s
    # 夕焼けの空と山のような、なめらかなグラデーション
    sky = np.stack([0.98 - 0.35 * y, 0.62 - 0.25 * y, 0.35 + 0.45 * y], -1)
    mountain = y > 0.62 + 0.12 * np.sin(x * 6.0)
    sky[mountain] = np.stack([0.18 + 0.1 * x, 0.25 + 0.1 * x, 0.42 + 0.1 * x], -1)[mountain]
    sun = (x - 0.68) ** 2 + (y - 0.38) ** 2 < 0.012
    sky[sun] = [1.0, 0.93, 0.7]
    img = sky.copy()
    rng = np.random.default_rng(0)
    left = x < 0.5
    img[left] += rng.normal(0, 0.16, img.shape)[left]  # 左半分だけノイズ
    art = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))

    # macOS のアイコンらしい角丸の四角に切り抜く
    margin, radius = 100, 185
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (margin, margin, s - margin, s - margin), radius, fill=255
    )
    shadow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    shadow.putalpha(mask.point(lambda v: v * 0.35).filter(ImageFilter.GaussianBlur(18)))
    icon = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    icon.alpha_composite(shadow, (0, 12))
    icon.paste(art, (0, 0), mask)
    # 境界線（ビフォー/アフターのスライダー）
    d = ImageDraw.Draw(icon)
    d.rectangle((s // 2 - 7, margin, s // 2 + 7, s - margin), fill=(255, 255, 255, 235))
    d.ellipse((s // 2 - 60, s // 2 - 60, s // 2 + 60, s // 2 + 60), fill=(255, 255, 255, 245))
    for sign in (-1, 1):
        cx = s // 2 + sign * 25
        d.polygon([(cx + sign * 22, s // 2), (cx - sign * 8, s // 2 - 26), (cx - sign * 8, s // 2 + 26)],
                  fill=(60, 60, 70, 255))
    return icon


def main():
    iconset = OUT / "icon.iconset"
    iconset.mkdir(parents=True, exist_ok=True)
    icon = draw()
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            px = size * scale
            name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
            icon.resize((px, px), Image.LANCZOS).save(iconset / name)
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(OUT / "icon.icns")], check=True)


if __name__ == "__main__":
    main()
