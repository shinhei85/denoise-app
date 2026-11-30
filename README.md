# 画像ノイズ除去アプリ（denoise-app）

写真のザラつきやノイズを、AI でぼやけさせずに取り除く Mac 向けのデスクトップアプリです。AI による高画質な拡大（超解像）もできます。
JPEG / PNG 画像を開くと元画像と処理後の画像を並べて比べられ、複数枚をまとめて保存できます。
処理はすべてパソコン内で行うので、画像を外部に送ることはありません。

## 特長

- **AI によるノイズ除去**: 実写真のノイズで学習済みの [SCUNet](https://github.com/cszn/SCUNet) を使っています。従来のフィルタと違い、輪郭や質感を残したままノイズだけを除去できます
- **AI 超解像（拡大）**: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) で 2 倍 / 4 倍に拡大します。ノイズ除去と組み合わせることも、拡大だけ行うこともできます
- **従来手法も選べる**: Non-local Means / バイラテラル / メディアン / ガウシアン。強さを調整できます
- **速い処理**: Apple Silicon の GPU を使えます。CPU で動かす場合は使うスレッド数を指定でき、増やすほど速くなります
- **プレビューしながら調整**: 設定を変えると自動で再処理します。処理中も画面は固まりません
- **ビフォー/アフターのスライダー**: 1 枚の画像の上で境界線をドラッグして、処理前と処理後を比べられます
- **一括処理**: 複数の画像を同じ設定でまとめて保存できます
- PNG の透過やグレースケール画像にも対応しています

### ノイズ除去の性能（テスト画像での比較）

| 手法 | PSNR（高いほど元画像に近い） |
|---|---|
| ノイズあり | 22.1 dB |
| Non-local Means | 29.9 dB |
| **AI: SCUNet** | **33.0 dB** |

処理時間（1600×1200、Apple M3）: AI を GPU で動かすと約 11 秒、CPU で動かすと約 26 秒。Non-local Means は約 0.6 秒です。

## 動作環境

- macOS（Apple Silicon 推奨。Intel Mac では AI 処理を CPU で行います）
- Python 3.10 以上

## 起動

**すぐに使いたい場合**: [Releases](https://github.com/shinhei85/denoise-app/releases/latest) から Mac アプリ（Apple Silicon 専用）をダウンロードできます。Python のインストールはいりません。

Finder で `run.command` をダブルクリックしてください。初回は必要なライブラリと AI モデル（約 270MB）を自動でダウンロードします。

GitHub からダウンロードした場合は、先にターミナルで実行権限を付けてください。

```bash
chmod +x run.command
```

ターミナルから起動する場合:

```bash
cd denoise-app
python3 -m venv .venv          # 初回のみ
.venv/bin/pip install -r requirements.txt   # 初回のみ
./run.command                  # 初回は AI モデルもダウンロードされる
```

## Mac アプリ（.app）にする

ターミナルで次を実行すると `dist/画像ノイズ除去.app` ができます（数分かかります）。

```bash
./build_app.sh
```

AI モデルもアプリの中に入るので、できたアプリは Python がなくても、ネットにつながっていなくても動きます。「アプリケーション」フォルダに入れて使ってください。サイズは約 1GB です。

- Apple Silicon の Mac 専用です（Intel Mac では動きません）
- Apple の正式な署名（公証）はしていません。ほかの Mac にコピーして使うと、初回は「開発元を確認できない」と表示されます。その場合は、アプリを右クリックして「開く」を選んでください

## 使い方

1. 「画像を開く…」で画像を選ぶ（複数選択可）
2. 手法を選ぶ。プレビューは自動で更新されます
3. 拡大したいときは「AI 超解像で拡大」で 2 倍 / 4 倍を選ぶ。プレビューは画像の一部を等倍で表示し、左に従来の拡大（バイキュービック）、右に AI の結果を並べます。プレビューをクリックすると表示する場所を移動できます
4. プレビュー上の「スライダーで比較」を選ぶと、1 枚の画像の左側に元画像、右側に処理後を表示します。境界線をドラッグして比べられます（拡大の等倍表示では、ダブルクリックで表示する場所を移動します）
5. 「選択中の画像を保存…」または「すべて一括保存…」で保存する（ファイル名は `元の名前_denoised.拡張子`。拡大したときは `元の名前_denoised_x4.拡張子` のようになります）

## 手法

| 手法 | 向いているノイズ |
|---|---|
| AI: SCUNet（自然） | **おすすめ**。実写真のノイズ全般。ぼやけにくい |
| AI: SCUNet（質感くっきり） | 質感をより残したいとき（細部が描き足されることがある） |
| Non-local Means | 一般的なノイズ（高感度撮影のザラつきなど） |
| バイラテラル | 輪郭を残したまま滑らかにしたいとき |
| メディアン | ごま塩ノイズ（白黒の点） |
| ガウシアン | 軽くぼかすだけで十分なとき |
| なし | ノイズ除去をせず、拡大だけ行いたいとき |

- 「強さ」と「高品質モード」（Non-local Means の探索範囲を広げる。処理時間は約 2 倍）は AI 以外の手法でだけ使います。
- **AI の実行デバイス**: 初期値は GPU で、こちらの方が速いです。CPU を選ぶと「CPU スレッド数」の設定で動きます。
- **CPU スレッド数**: 初期値は全コアです。他の作業を優先したいときは下げてください。
- **AI 超解像**: ノイズ除去のあとに拡大します。Real-ESRGAN は軽いノイズや圧縮ノイズも一緒に取り除くので、ノイズが少ない画像なら手法を「なし」にしても十分きれいになります。細部が描き足されることがあるので、記録や計測に使う画像には向きません。4 倍は時間がかかり（CPU では GPU の 5〜8 倍程度）、出力の画素数は 16 倍になります。透過 PNG の透明度は AI ではなく通常の補間で拡大します。

## ファイル構成

| ファイル | 内容 |
|---|---|
| `gui.py` | デスクトップ画面（Tkinter） |
| `denoise.py` | 従来手法のノイズ除去と画像の読み書き |
| `ai_denoise.py` | AI によるノイズ除去（SCUNet）と超解像（Real-ESRGAN） |
| `run.command` | 起動スクリプト（初回セットアップも行う） |
| `build_app.sh` | Mac アプリ（.app）を作るスクリプト |
| `denoise.spec` | アプリを作るときの設定（PyInstaller） |
| `make_icon.py` | アプリのアイコンを作る |

## 使用しているもの

- [OpenCV](https://opencv.org/)、[PyTorch](https://pytorch.org/)、[spandrel](https://github.com/chaiNNer-org/spandrel)、[Pillow](https://python-pillow.org/)
- AI モデル: [SCUNet](https://github.com/cszn/SCUNet)（Zhang et al., "Practical Blind Image Denoising via Swin-Conv-UNet and Data Synthesis", 2023）。学習済みの重みは [KAIR](https://github.com/cszn/KAIR) で公開されているものを使っています
- AI モデル: [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)（Wang et al., "Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data", 2021）。学習済みの重みは同リポジトリで公開されているものを使っています
