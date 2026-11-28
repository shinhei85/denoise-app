"""AI（深層学習）による画像処理。

- ノイズ除去: SCUNet（実写真のノイズで学習済み）
- 超解像（拡大）: Real-ESRGAN（実写真の劣化で学習済み）

PyTorch の読み込みは重いので、AI 処理が選ばれたときに初めて import される。
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import spandrel
import torch

MODEL_DIR = Path(__file__).parent / "models"
MODELS = {
    "ai_psnr": "scunet_color_real_psnr.pth",  # 元画像に忠実
    "ai_gan": "scunet_color_real_gan.pth",  # 質感をよりくっきり再現
    "sr_x2": "RealESRGAN_x2plus.pth",  # 2 倍に拡大
    "sr_x4": "RealESRGAN_x4plus.pth",  # 4 倍に拡大
}
UPSCALE_MODELS = {2: "sr_x2", 4: "sr_x4"}
# 一度に推論するブロックの大きさ（入力側の画素数）。拡大モデルは出力が大きくなるので小さめにする
TILE = {"ai_psnr": 512, "ai_gan": 512, "sr_x2": 384, "sr_x4": 256}
PAD = 32  # ブロック同士の重なり（継ぎ目を防ぐ）


class Cancelled(Exception):
    """設定変更などで処理が不要になった。"""


def devices() -> dict[str, str]:
    out = {}
    if torch.backends.mps.is_available():
        out["mps"] = "GPU（Apple Silicon）"
    out["cpu"] = "CPU"
    return out


_lock = threading.Lock()
_cache: dict[tuple[str, str], spandrel.ImageModelDescriptor] = {}


def _model(name: str, device: str) -> spandrel.ImageModelDescriptor:
    key = (name, device)
    if key not in _cache:
        path = MODEL_DIR / MODELS[name]
        if not path.exists():
            raise ValueError(f"モデルファイルがありません: {path}（run.command で起動すると自動で取得します）")
        model = spandrel.ModelLoader().load_from_file(path)
        if not isinstance(model, spandrel.ImageModelDescriptor):
            raise ValueError(f"画像を変換するモデルではありません: {path}")
        _cache[key] = model.eval().to(device)
    return _cache[key]


def run_model(
    img: np.ndarray,
    name: str,
    device: str = "mps",
    threads: int = 1,
    progress=None,
    cancel=None,
) -> np.ndarray:
    """BGR またはグレースケール画像を AI モデルで処理する。拡大モデルでは出力が scale 倍になる。

    progress(done, total): ブロックごとに呼ばれる。
    cancel(): True を返すと Cancelled を送出して中断する。
    """
    if device not in devices():
        device = "cpu"
    gray = img.ndim == 2
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if gray else cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0)

    h, w = rgb.shape[:2]
    tile = TILE[name]
    tiles = [(y, xx) for y in range(0, h, tile) for xx in range(0, w, tile)]

    with _lock, torch.inference_mode():
        torch.set_num_threads(max(1, threads))
        model = _model(name, device)
        s = model.scale
        # 4 倍拡大では出力が大きくなるので、float ではなく 8bit で持つ
        out = np.empty((h * s, w * s, 3), dtype=np.uint8)
        for i, (y, xx) in enumerate(tiles):
            if cancel and cancel():
                raise Cancelled
            y1, x1 = min(y + tile, h), min(xx + tile, w)
            py, px = max(0, y - PAD), max(0, xx - PAD)
            py1, px1 = min(h, y1 + PAD), min(w, x1 + PAD)
            res = model(x[:, :, py:py1, px:px1].to(device))
            res = res[0, :, (y - py) * s : (y1 - py) * s, (xx - px) * s : (x1 - px) * s]
            out[y * s : y1 * s, xx * s : x1 * s] = (
                res.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            )
            if progress:
                progress(i + 1, len(tiles))

    return cv2.cvtColor(out, cv2.COLOR_RGB2GRAY if gray else cv2.COLOR_RGB2BGR)


def denoise_ai(img, name="ai_psnr", device="mps", threads=1, progress=None, cancel=None):
    """AI でノイズを除去する（サイズは変わらない）。"""
    return run_model(img, name, device, threads, progress, cancel)


def upscale_ai(img, scale=4, device="mps", threads=1, progress=None, cancel=None):
    """AI で scale 倍（2 / 4）に拡大する。"""
    if scale not in UPSCALE_MODELS:
        raise ValueError(f"対応していない倍率: {scale}")
    return run_model(img, UPSCALE_MODELS[scale], device, threads, progress, cancel)
