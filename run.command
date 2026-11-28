#!/bin/bash
# ダブルクリックで起動（初回は仮想環境の作成と AI モデルのダウンロードを自動で行う）
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi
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
exec .venv/bin/python gui.py
