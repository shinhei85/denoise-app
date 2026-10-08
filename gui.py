"""画像ノイズ除去アプリ（デスクトップ版 / Tkinter）。

起動: python gui.py
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from ai_denoise import Cancelled, devices
from denoise import (
    AI_METHODS,
    MAX_THREADS,
    METHODS,
    decode_image,
    denoise,
    encode_image,
    to_rgb,
)

PREVIEW_SIZE = 520
FILE_TYPES = [("画像", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")]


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
        self._photos: list[ImageTk.PhotoImage] = []  # GC 防止

        self.devices = devices()
        self.method = tk.StringVar(value="ai_psnr")
        self.strength = tk.IntVar(value=10)
        self.high_quality = tk.BooleanVar(value=False)
        self.threads = tk.IntVar(value=MAX_THREADS)
        self.device = tk.StringVar(value=next(iter(self.devices)))
        self.jpeg_quality = tk.IntVar(value=95)
        self.status = tk.StringVar(value="「画像を開く」から JPEG / PNG を選択してください")

        self._build()
        for var in (self.method, self.strength, self.high_quality, self.threads, self.device):
            var.trace_add("write", lambda *_: self._schedule_preview())
        root.after(50, self._poll_events)

    # ---------- UI 構築 ----------
    def _build(self):
        side = ttk.Frame(self.root, padding=10)
        side.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(side, text="画像を開く…", command=self.open_files).pack(fill=tk.X)
        self.listbox = tk.Listbox(side, width=30, height=12, exportselection=False)
        self.listbox.pack(fill=tk.X, pady=(6, 12))
        self.listbox.bind("<<ListboxSelect>>", lambda _: self._load_selected())

        ttk.Label(side, text="手法").pack(anchor=tk.W)
        for key, label in METHODS.items():
            ttk.Radiobutton(side, text=label, value=key, variable=self.method).pack(anchor=tk.W)

        self._slider(side, "強さ（AI 以外）", self.strength, 1, 30)
        ttk.Checkbutton(
            side, text="高品質モード（NLM・処理が重くなる）", variable=self.high_quality
        ).pack(anchor=tk.W, pady=(6, 0))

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
        self.canvases = []
        for col, title in enumerate(("元画像", "ノイズ除去後")):
            ttk.Label(main, text=title, font=("", 14, "bold")).grid(row=0, column=col)
            label = ttk.Label(main, relief=tk.SUNKEN, anchor=tk.CENTER)
            label.grid(row=1, column=col, padx=6, sticky="nsew")
            self.canvases.append(label)
            main.columnconfigure(col, weight=1)
        main.rowconfigure(1, weight=1)
        ttk.Label(main, textvariable=self.status).grid(row=2, column=0, columnspan=2, pady=(8, 0))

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
        try:
            threads = int(self.threads.get())
        except (tk.TclError, ValueError):
            threads = MAX_THREADS
        method = self.method.get()
        if method in AI_METHODS:  # AI では強さ・高品質モードは使わない
            device = self.device.get()
            return (method, 0, False, 1 if device == "mps" else threads, device)
        return (method, int(self.strength.get()), bool(self.high_quality.get()), threads, "")

    def _run(self, img, settings, progress=None, cancel=None):
        method, strength, hq, threads, device = settings
        return denoise(img, method, strength, hq, threads, device or "cpu", progress, cancel)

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
        self._show(0, self.original)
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
        self.status.set(f"処理中…（{self._describe(settings)}）")

        def progress(done, total):
            self.events.put(("preview_progress", gen, done, total))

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
                    self._show(1, out)
                    self.status.set(f"完了: {sec:.2f} 秒（{self._describe(key[1])}）")
                elif kind == "preview_progress" and ev[1] == self.generation and not self.busy:
                    _, _, done, total = ev
                    self.progress.configure(maximum=total, value=done)
                    self.status.set(f"AI 処理中… {done}/{total} ブロック")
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

    def _show(self, idx: int, img):
        pil = Image.fromarray(to_rgb(img))
        pil.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
        photo = ImageTk.PhotoImage(pil)
        self._photos = (self._photos + [photo])[-2:]
        self.canvases[idx].configure(image=photo)
        if idx == 0:
            self.canvases[1].configure(image="")

    # ---------- 保存 ----------
    def _out_name(self, path: Path) -> str:
        return f"{path.stem}_denoised{path.suffix.lower()}"

    def save_selected(self):
        path = self._selected_path()
        if path is None or self.busy:
            return
        if self.result is None or self.result_key != (path, self._settings()):
            messagebox.showinfo("処理中", "プレビューの処理が終わってから保存してください。")
            return
        dest = filedialog.asksaveasfilename(
            initialdir=path.parent, initialfile=self._out_name(path),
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
                    (out_dir / self._out_name(path)).write_bytes(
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
