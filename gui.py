"""画像ノイズ除去アプリ（デスクトップ版 / Tkinter）。

起動: python gui.py
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from ai_denoise import Cancelled, devices
from denoise import (
    AI_METHODS,
    MAX_THREADS,
    METHODS,
    SCALES,
    decode_image,
    encode_image,
    process,
    to_rgb,
)

PREVIEW_SIZE = 520
FILE_TYPES = [("画像", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")]
STAGES = {"denoise": "AI ノイズ除去中", "upscale": "AI 拡大中"}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("画像ノイズ除去")
        root.minsize(1200, 680)

        self.files: list[Path] = []
        self.original = None  # 選択中の元画像 (ndarray)
        self.result = None  # 選択中の処理結果 (ndarray)
        self.result_key = None  # result を作った (path, 設定)
        self.generation = 0  # 古いプレビュー結果を捨てるための通し番号
        self.busy = False
        self.events: queue.Queue = queue.Queue()
        self._debounce = None
        self._photos: dict[int, ImageTk.PhotoImage] = {}  # GC 防止
        self.center = (0.5, 0.5)  # 拡大プレビューで表示する位置（画像に対する割合）

        self.devices = devices()
        self.method = tk.StringVar(value="ai_psnr")
        self.strength = tk.IntVar(value=10)
        self.high_quality = tk.BooleanVar(value=False)
        self.scale = tk.IntVar(value=1)
        self.zoom = tk.BooleanVar(value=True)
        self.threads = tk.IntVar(value=MAX_THREADS)
        self.device = tk.StringVar(value=next(iter(self.devices)))
        self.jpeg_quality = tk.IntVar(value=95)
        self.status = tk.StringVar(value="「画像を開く」から JPEG / PNG を選択してください")

        self._build()
        for var in (
            self.method, self.strength, self.high_quality, self.threads, self.device, self.scale
        ):
            var.trace_add("write", lambda *_: self._schedule_preview())
        for var in (self.scale, self.zoom):
            var.trace_add("write", lambda *_: self._display())
        root.after(50, self._poll_events)

    # ---------- UI 構築 ----------
    def _build(self):
        side = ttk.Frame(self.root, padding=10)
        side.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(side, text="画像を開く…", command=self.open_files).pack(fill=tk.X)
        self.listbox = tk.Listbox(side, width=30, height=10, exportselection=False)
        self.listbox.pack(fill=tk.X, pady=(6, 12))
        self.listbox.bind("<<ListboxSelect>>", lambda _: self._load_selected())

        ttk.Label(side, text="ノイズ除去の手法").pack(anchor=tk.W)
        for key, label in METHODS.items():
            ttk.Radiobutton(side, text=label, value=key, variable=self.method).pack(anchor=tk.W)

        self._slider(side, "強さ（AI 以外）", self.strength, 1, 30)
        ttk.Checkbutton(
            side, text="高品質モード（NLM・処理が重くなる）", variable=self.high_quality
        ).pack(anchor=tk.W, pady=(6, 0))

        ttk.Separator(side).pack(fill=tk.X, pady=10)
        ttk.Label(side, text="AI 超解像で拡大（Real-ESRGAN）").pack(anchor=tk.W)
        row = ttk.Frame(side)
        row.pack(anchor=tk.W)
        for s, label in SCALES.items():
            ttk.Radiobutton(row, text=label, value=s, variable=self.scale).pack(side=tk.LEFT)
        ttk.Checkbutton(
            side, text="拡大時は一部を等倍で表示（クリックで移動）", variable=self.zoom
        ).pack(anchor=tk.W)

        ttk.Separator(side).pack(fill=tk.X, pady=10)
        ttk.Label(side, text="AI の実行デバイス").pack(anchor=tk.W)
        names = list(self.devices.values())
        combo = ttk.Combobox(side, values=names, state="readonly", width=22)
        combo.set(names[0])
        combo.bind(
            "<<ComboboxSelected>>",
            lambda _: self.device.set(list(self.devices)[combo.current()]),
        )
        combo.pack(anchor=tk.W)
        ttk.Label(side, text=f"CPU スレッド数（最大 {MAX_THREADS}）").pack(anchor=tk.W, pady=(8, 0))
        ttk.Spinbox(side, from_=1, to=MAX_THREADS, textvariable=self.threads, width=6).pack(
            anchor=tk.W
        )
        self._slider(side, "JPEG 保存品質", self.jpeg_quality, 50, 100)

        ttk.Separator(side).pack(fill=tk.X, pady=10)
        self.save_btn = ttk.Button(side, text="選択中の画像を保存…", command=self.save_selected)
        self.save_btn.pack(fill=tk.X)
        self.save_all_btn = ttk.Button(side, text="すべて一括保存…", command=self.save_all)
        self.save_all_btn.pack(fill=tk.X, pady=(6, 0))
        self.progress = ttk.Progressbar(side, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(10, 0))

        main = ttk.Frame(self.root, padding=10)
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.titles, self.canvases = [], []
        for col in range(2):
            title = ttk.Label(main, font=("", 14, "bold"))
            title.grid(row=0, column=col)
            label = ttk.Label(main, relief=tk.SUNKEN, anchor=tk.CENTER)
            label.grid(row=1, column=col, padx=6, sticky="nsew")
            label.bind("<Button-1>", self._on_click)
            self.titles.append(title)
            self.canvases.append(label)
            main.columnconfigure(col, weight=1)
        main.rowconfigure(1, weight=1)
        ttk.Label(main, textvariable=self.status).grid(row=2, column=0, columnspan=2, pady=(8, 0))
        self._display()

    def _slider(self, parent, text, var, lo, hi):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(row, text=text).pack(side=tk.LEFT)
        ttk.Label(row, textvariable=var, width=4).pack(side=tk.RIGHT)
        ttk.Scale(
            parent, from_=lo, to=hi, orient=tk.HORIZONTAL,
            command=lambda v: var.set(round(float(v))),
        ).pack(fill=tk.X)
        parent.winfo_children()[-1].set(var.get())

    # ---------- 設定 ----------
    def _settings(self):
        """(手法, 強さ, 高品質, スレッド数, デバイス, 倍率)。結果に影響しない値は正規化する。"""
        try:
            threads = int(self.threads.get())
        except (tk.TclError, ValueError):
            threads = MAX_THREADS
        method, scale = self.method.get(), int(self.scale.get())
        strength, hq = int(self.strength.get()), bool(self.high_quality.get())
        if method in AI_METHODS or method == "none":  # 強さ・高品質モードは従来手法でのみ使う
            strength, hq = 0, False
        uses_ai = method in AI_METHODS or scale > 1
        device = self.device.get() if uses_ai else ""
        if device == "mps" and method in AI_METHODS | {"none"}:
            threads = 1  # GPU だけで処理するので CPU スレッド数は関係ない
        return (method, strength, hq, threads, device, scale)

    def _run(self, img, settings, progress=None, cancel=None):
        method, strength, hq, threads, device, scale = settings
        return process(img, method, strength, hq, threads, device or "cpu", scale, progress, cancel)

    def _describe(self, settings) -> str:
        if settings[4] == "mps":
            return "GPU"
        return f"{settings[3]} スレッド"

    # ---------- ファイル ----------
    def open_files(self):
        paths = filedialog.askopenfilenames(title="画像を選択", filetypes=FILE_TYPES)
        if not paths:
            return
        self.files = [Path(p) for p in paths]
        self.listbox.delete(0, tk.END)
        for p in self.files:
            self.listbox.insert(tk.END, p.name)
        self.listbox.selection_set(0)
        self._load_selected()

    def _selected_path(self) -> Path | None:
        sel = self.listbox.curselection()
        return self.files[sel[0]] if sel else None

    def _load_selected(self):
        path = self._selected_path()
        if path is None:
            return
        try:
            self.original = decode_image(path.read_bytes())
        except (OSError, ValueError) as e:
            messagebox.showerror("読み込みエラー", f"{path.name}: {e}")
            return
        self.result = None
        self.center = (0.5, 0.5)
        self._display()
        self._schedule_preview(delay=0)

    # ---------- プレビュー（バックグラウンド処理） ----------
    def _schedule_preview(self, delay: int = 300):
        if self._debounce:
            self.root.after_cancel(self._debounce)
        self._debounce = self.root.after(delay, self._start_preview)

    def _start_preview(self):
        self._debounce = None
        path = self._selected_path()
        if self.original is None or path is None:
            return
        settings = self._settings()
        if self.result is not None and self.result_key == (path, settings):
            return  # AI で強さを動かしたときなど、結果が変わらない場合
        self.generation += 1
        gen, img = self.generation, self.original
        self.result = None
        self._display()
        self.status.set(f"処理中…（{self._describe(settings)}）")

        def progress(stage, done, total):
            self.events.put(("preview_progress", gen, stage, done, total))

        def work():
            import time

            t = time.perf_counter()
            try:
                out = self._run(img, settings, progress, lambda: gen != self.generation)
                self.events.put(("preview", gen, (path, settings), out, time.perf_counter() - t))
            except Cancelled:
                pass
            except Exception as e:  # noqa: BLE001
                self.events.put(("error", gen, str(e)))

        threading.Thread(target=work, daemon=True).start()

    def _poll_events(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "preview" and ev[1] == self.generation:
                    _, _, key, out, sec = ev
                    self.result, self.result_key = out, key
                    self._display()
                    size = f"{out.shape[1]}×{out.shape[0]}"
                    self.status.set(f"完了: {sec:.2f} 秒（{self._describe(key[1])}）・出力 {size}")
                elif kind == "preview_progress" and ev[1] == self.generation and not self.busy:
                    _, _, stage, done, total = ev
                    self.progress.configure(maximum=total, value=done)
                    self.status.set(f"{STAGES[stage]}… {done}/{total} ブロック")
                elif kind == "error" and ev[1] == self.generation:
                    self.status.set(f"エラー: {ev[2]}")
                elif kind == "progress":
                    self.progress["value"] = ev[1]
                    self.status.set(ev[2])
                elif kind == "batch_done":
                    self._set_busy(False)
                    self.status.set(ev[1])
                    if ev[2]:
                        messagebox.showwarning("一部失敗", "\n".join(ev[2]))
        except queue.Empty:
            pass
        self.root.after(50, self._poll_events)

    # ---------- 表示 ----------
    def _zoom_scale(self) -> int:
        """一部を等倍で表示するときの倍率。全体表示なら 0。"""
        scale = int(self.scale.get())
        return scale if self.zoom.get() and scale > 1 and self.original is not None else 0

    def _display(self):
        """元画像と処理結果を表示する。拡大時は同じ範囲を切り出して等倍で比べる。"""
        s = self._zoom_scale()
        if s:
            self.titles[0].configure(text="元画像（一部・従来の拡大）")
            self.titles[1].configure(text=f"AI で {s} 倍に拡大（一部・等倍）")
        else:
            self.titles[0].configure(text="元画像")
            self.titles[1].configure(text="処理後")
        if self.original is None:
            return

        result = self.result
        if result is not None and result.shape[0] != self.original.shape[0] * int(self.scale.get()):
            result = None  # 倍率を切り替えた直後など、表示の倍率と合わない古い結果
        if not s:
            self._set_image(0, self.original, thumbnail=True)
            self._set_image(1, result, thumbnail=True)
            return

        h, w = self.original.shape[:2]
        # 原寸で切り出す範囲（元画像の画素数）。拡大後に PREVIEW_SIZE 四方になる
        ch, cw = min(h, PREVIEW_SIZE // s), min(w, PREVIEW_SIZE // s)
        y0 = min(max(0, round(self.center[1] * h - ch / 2)), h - ch)
        x0 = min(max(0, round(self.center[0] * w - cw / 2)), w - cw)
        crop = self.original[y0 : y0 + ch, x0 : x0 + cw]
        bicubic = cv2.resize(crop, (cw * s, ch * s), interpolation=cv2.INTER_CUBIC)
        self._set_image(0, bicubic)
        if result is not None:
            result = result[y0 * s : (y0 + ch) * s, x0 * s : (x0 + cw) * s]
        self._set_image(1, result)

    def _set_image(self, idx: int, img, thumbnail: bool = False):
        if img is None:
            self._photos.pop(idx, None)
            self.canvases[idx].configure(image="")
            return
        pil = Image.fromarray(to_rgb(img))
        if thumbnail:
            pil.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
        self._photos[idx] = ImageTk.PhotoImage(pil)
        self.canvases[idx].configure(image=self._photos[idx])

    def _on_click(self, event):
        """拡大プレビューで、クリックした位置が中央に来るよう表示範囲を動かす。"""
        s = self._zoom_scale()
        photo = self._photos.get(0)
        if not s or photo is None:
            return
        label = event.widget
        # ラベル中央に画像が置かれているので、中央からのずれを元画像の画素数に直す
        dx = (event.x - label.winfo_width() / 2) / s
        dy = (event.y - label.winfo_height() / 2) / s
        h, w = self.original.shape[:2]
        cw, ch = min(w, PREVIEW_SIZE // s), min(h, PREVIEW_SIZE // s)
        cx = min(max(self.center[0] * w + dx, cw / 2), w - cw / 2)
        cy = min(max(self.center[1] * h + dy, ch / 2), h - ch / 2)
        self.center = (cx / w, cy / h)
        self._display()

    # ---------- 保存 ----------
    def _out_name(self, path: Path, settings) -> str:
        method, scale = settings[0], settings[5]
        suffix = ("" if method == "none" else "_denoised") + (f"_x{scale}" if scale > 1 else "")
        return f"{path.stem}{suffix or '_copy'}{path.suffix.lower()}"

    def save_selected(self):
        path = self._selected_path()
        if path is None or self.busy:
            return
        settings = self._settings()
        if self.result is None or self.result_key != (path, settings):
            messagebox.showinfo("処理中", "プレビューの処理が終わってから保存してください。")
            return
        dest = filedialog.asksaveasfilename(
            initialdir=path.parent, initialfile=self._out_name(path, settings),
            defaultextension=path.suffix.lower(), filetypes=FILE_TYPES,
        )
        if dest:
            dest = Path(dest)
            dest.write_bytes(encode_image(self.result, dest.suffix, self.jpeg_quality.get()))
            self.status.set(f"保存しました: {dest}")

    def save_all(self):
        if not self.files or self.busy:
            return
        out_dir = filedialog.askdirectory(title="保存先フォルダを選択", initialdir=self.files[0].parent)
        if not out_dir:
            return
        out_dir, files = Path(out_dir), list(self.files)
        settings, quality = self._settings(), self.jpeg_quality.get()
        self._set_busy(True)
        self.progress.configure(maximum=len(files), value=0)

        def work():
            errors = []
            for i, path in enumerate(files, 1):
                self.events.put(("progress", i - 1, f"一括処理中 {i}/{len(files)}: {path.name}"))
                try:
                    out = self._run(decode_image(path.read_bytes()), settings)
                    (out_dir / self._out_name(path, settings)).write_bytes(
                        encode_image(out, path.suffix, quality)
                    )
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{path.name}: {e}")
            self.events.put(("progress", len(files), ""))
            done = len(files) - len(errors)
            self.events.put(("batch_done", f"{done} 枚を保存しました: {out_dir}", errors))

        threading.Thread(target=work, daemon=True).start()

    def _set_busy(self, busy: bool):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.save_btn.configure(state=state)
        self.save_all_btn.configure(state=state)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
