#!/bin/bash
# Mac アプリ（dist/画像ノイズ除去.app）を作る。AI モデルも中に入れるので、作ったアプリ単体で動く。
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install -q -r requirements.txt "pyinstaller>=6.10"

mkdir -p models
for f in scunet_color_real_psnr scunet_color_real_gan; do
  if [ ! -f "models/$f.pth" ]; then
    echo "AI モデルをダウンロード中: $f"
    curl -fL -o "models/$f.pth" "https://github.com/cszn/KAIR/releases/download/v1.0/$f.pth"
  fi
done
for f in v0.2.1/RealESRGAN_x2plus v0.1.0/RealESRGAN_x4plus; do
  name=$(basename "$f")
  if [ ! -f "models/$name.pth" ]; then
    echo "AI モデルをダウンロード中: $name"
    curl -fL -o "models/$name.pth" "https://github.com/xinntao/Real-ESRGAN/releases/download/$f.pth"
  fi
done

echo "アイコンを作成中..."
.venv/bin/python make_icon.py

echo "アプリを作成中（数分かかります）..."
.venv/bin/pyinstaller --noconfirm --log-level WARN denoise.spec

echo "完成: dist/画像ノイズ除去.app"
