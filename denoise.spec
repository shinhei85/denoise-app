# PyInstaller の設定。build_app.sh から使う（直接なら: .venv/bin/pyinstaller --noconfirm denoise.spec）
# AI モデル（models/*.pth）もアプリ内に同梱するので、ネット接続なしで動く。

APP_NAME = "画像ノイズ除去"
# 実行ファイル名は ASCII にする（日本語だと codesign がクラッシュして署名できない）
EXE_NAME = "Denoise"
VERSION = "1.0.0"

from pathlib import Path

from PyInstaller.utils.hooks import get_package_paths

# torchvision の演算ライブラリ（_C_stable.so など）は import 文ではなく torch.ops.load_library で
# 読まれるので PyInstaller が見つけられない。ファイルを直接指定して入れる
TV_DIR = Path(get_package_paths("torchvision")[1])
TV_LIBS = [(str(p), "torchvision") for p in TV_DIR.glob("*.so")]

a = Analysis(
    ["gui.py"],
    binaries=TV_LIBS,
    datas=[("models/*.pth", "models")],
    # torchvision は spandrel が使うので除外しない
    excludes=["matplotlib", "IPython", "pytest", "torchaudio"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name=EXE_NAME,
    console=False,
    target_arch="arm64",
)
coll = COLLECT(exe, a.binaries, a.datas, name=EXE_NAME)
app = BUNDLE(
    coll,
    name=f"{APP_NAME}.app",
    icon="build/icon.icns",
    bundle_identifier="local.denoise-app",
    version=VERSION,
    info_plist={
        "CFBundleName": APP_NAME,
        "CFBundleDisplayName": APP_NAME,
        "CFBundleShortVersionString": VERSION,
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "画像",
                "CFBundleTypeRole": "Viewer",
                "LSItemContentTypes": ["public.jpeg", "public.png"],
            }
        ],
    },
)
