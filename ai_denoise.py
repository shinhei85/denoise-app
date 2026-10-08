"""AI（深層学習）によるノイズ除去。モデルは SCUNet（実写真のノイズで学習済み）。

PyTorch の読み込みは重いので、AI 手法が選ばれたときに初めて import される。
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
}
TILE = 512  # 一度に推論するブロックの大きさ（メモリ使用量を抑える）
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
_cache: dict[tuple[str, str], torch.nn.Module] = {}


def _model(name: str, device: str) -> torch.nn.Module:
    key = (name, device)
    if key not in _cache:
        path = MODEL_DIR / MODELS[name]
        if not path.exists():
            raise ValueError(f"モデルファイルがありません: {path}")
        _cache[key] = spandrel.ModelLoader().load_from_file(path).model.eval().to(device)
    return _cache[key]


def denoise_ai(
    img: np.ndarray,
    name: str = "ai_psnr",
    device: str = "mps",
    threads: int = 1,
    progress=None,
    cancel=None,
) -> np.ndarray:
    """BGR またはグレースケール画像のノイズを AI で除去する。

    progress(done, total): ブロックごとに呼ばれる。
    cancel(): True を返すと Cancelled を送出して中断する。
    """
    if device not in devices():
        device = "cpu"
    gray = img.ndim == 2
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if gray else cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0)

    h, w = rgb.shape[:2]
    tiles = [(y, xx) for y in range(0, h, TILE) for xx in range(0, w, TILE)]
    out = torch.empty_like(x)

    with _lock, torch.inference_mode():
        torch.set_num_threads(max(1, threads))
        model = _model(name, device)
        for i, (y, xx) in enumerate(tiles):
            if cancel and cancel():
                raise Cancelled
            y1, x1 = min(y + TILE, h), min(xx + TILE, w)
            py, px = max(0, y - PAD), max(0, xx - PAD)
            py1, px1 = min(h, y1 + PAD), min(w, x1 + PAD)
            res = model(x[:, :, py:py1, px:px1].to(device)).clamp(0, 1).cpu()
            out[:, :, y:y1, xx:x1] = res[:, :, y - py : y1 - py, xx - px : x1 - px]
            if progress:
                progress(i + 1, len(tiles))

    res = (out[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(res, cv2.COLOR_RGB2GRAY if gray else cv2.COLOR_RGB2BGR)
