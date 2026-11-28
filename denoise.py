"""画像ノイズ除去のコア処理（UI 非依存）。"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MAX_THREADS = os.cpu_count() or 1

METHODS = {
    "ai_psnr": "AI: SCUNet（自然・おすすめ）",
    "ai_gan": "AI: SCUNet（質感くっきり）",
    "nlm": "Non-local Means（汎用・高品質）",
    "bilateral": "バイラテラル（エッジ保持）",
    "median": "メディアン（ごま塩ノイズ向け）",
    "gaussian": "ガウシアン（軽い平滑化）",
    "none": "なし（拡大だけ行う）",
}
AI_METHODS = {"ai_psnr", "ai_gan"}
SCALES = {1: "しない", 2: "2 倍", 4: "4 倍"}  # AI 超解像（Real-ESRGAN）の倍率


def decode_image(data: bytes) -> np.ndarray:
    """バイト列を BGR / BGRA / グレースケールの ndarray に変換する。"""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("画像を読み込めませんでした（JPEG / PNG のみ対応）")
    if img.dtype != np.uint8:
        # 16bit PNG などは 8bit に変換
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def encode_image(img: np.ndarray, ext: str, jpeg_quality: int = 95) -> bytes:
    """ndarray を指定形式（.jpg / .png）のバイト列にする。"""
    ext = ext.lower()
    if ext in (".jpg", ".jpeg"):
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)  # JPEG は透過非対応
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    else:
        ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("画像のエンコードに失敗しました")
    return buf.tobytes()


# 帯に分割するときの重なり幅。どの手法の参照範囲（NLM: 探索窓/2 + テンプレート/2 = 20）よりも
# 大きくしてあるので、分割しても結果は一括処理と同じになる。
_PAD = 32
_MIN_STRIP = 64

# スレッド数は自前の分割処理で制御する。macOS 版 OpenCV（GCD）は setNumThreads が
# 「1 か全コアか」しか効かないため、OpenCV 内部の並列化は切っておく。
cv2.setNumThreads(1)


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def denoise(
    img: np.ndarray,
    method: str = "nlm",
    strength: int = 10,
    high_quality: bool = False,
    threads: int = MAX_THREADS,
    device: str = "mps",
    progress=None,
    cancel=None,
) -> np.ndarray:
    """ノイズを除去する。

    strength: 1〜30 程度。大きいほど強く除去する（ディテールも失われやすい）。
    high_quality: Non-local Means の探索範囲を広げる（処理時間は約 2 倍）。
    threads: 使用する CPU スレッド数。多いほど CPU 使用率が上がり速くなる。
    device / progress / cancel: AI 手法のみで使用（ai_denoise.denoise_ai を参照）。
    AI 手法では strength / high_quality は使わない。
    PNG のアルファチャンネルは処理せずそのまま保持する。
    """
    if method not in METHODS:
        raise ValueError(f"未知の手法: {method}")

    alpha = None
    if img.ndim == 3 and img.shape[2] == 4:
        img, alpha = img[:, :, :3], img[:, :, 3]

    if method == "none":
        out = img.copy()
    elif method in AI_METHODS:
        from ai_denoise import denoise_ai  # PyTorch の読み込みは重いので必要になってから

        out = denoise_ai(img, method, device, threads, progress, cancel)
    else:
        out = _parallel(img, threads, lambda part: _filter(part, method, strength, high_quality))

    if alpha is not None:
        out = np.dstack([out, alpha])
    return out


def process(
    img: np.ndarray,
    method: str = "nlm",
    strength: int = 10,
    high_quality: bool = False,
    threads: int = MAX_THREADS,
    device: str = "mps",
    scale: int = 1,
    progress=None,
    cancel=None,
) -> np.ndarray:
    """ノイズを除去し、scale > 1 なら続けて AI 超解像で拡大する。

    progress(stage, done, total): stage は "denoise" または "upscale"。
    PNG のアルファチャンネルは AI ではなくバイキュービック補間で拡大する。
    """
    if scale not in SCALES:
        raise ValueError(f"対応していない倍率: {scale}")

    def stage(name):
        return (lambda done, total: progress(name, done, total)) if progress else None

    out = denoise(img, method, strength, high_quality, threads, device, stage("denoise"), cancel)
    if scale == 1:
        return out

    from ai_denoise import upscale_ai

    alpha = None
    if out.ndim == 3 and out.shape[2] == 4:
        out, alpha = out[:, :, :3], out[:, :, 3]
    out = upscale_ai(out, scale, device, threads, stage("upscale"), cancel)
    if alpha is not None:
        alpha = cv2.resize(alpha, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
        out = np.dstack([out, alpha])
    return out


def _parallel(img: np.ndarray, threads: int, fn) -> np.ndarray:
    """画像を横帯に分割し、重なり付きで並列処理して結合する。"""
    h = img.shape[0]
    n = max(1, min(threads, MAX_THREADS, h // _MIN_STRIP))
    if n == 1:
        return fn(img)
    bounds = np.linspace(0, h, n + 1, dtype=int)
    jobs = [(max(0, a - _PAD), a, b, min(h, b + _PAD)) for a, b in zip(bounds, bounds[1:])]

    def run(job):
        lo, a, b, hi = job
        return fn(np.ascontiguousarray(img[lo:hi]))[a - lo : b - lo]

    with ThreadPoolExecutor(n) as pool:  # OpenCV は GIL を解放するので実際に並列で動く
        return np.vstack(list(pool.map(run, jobs)))


def _filter(img: np.ndarray, method: str, strength: int, high_quality: bool) -> np.ndarray:
    is_color = img.ndim == 3
    if method == "nlm":
        search = 35 if high_quality else 21
        if is_color:
            out = cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, search)
        else:
            out = cv2.fastNlMeansDenoising(img, None, strength, 7, search)
    elif method == "bilateral":
        out = cv2.bilateralFilter(img, d=9, sigmaColor=strength * 7.5, sigmaSpace=strength * 7.5)
    elif method == "median":
        out = cv2.medianBlur(img, _odd(max(3, strength // 3)))
    else:  # gaussian
        k = _odd(max(3, strength // 2))
        out = cv2.GaussianBlur(img, (k, k), 0)
    return out


def to_rgb(img: np.ndarray) -> np.ndarray:
    """表示用に OpenCV の BGR(A) を RGB(A) に変換する。"""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
