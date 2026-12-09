"""Интерфейс на tkinter: видео слева, панель управления справа."""

import os
import time
import tkinter as tk
from PIL import Image, ImageTk

from .camera import list_cameras
from .config import ANIME_EFFECT, ANIME_STYLES, EFFECTS, IMAGE_EFFECT
from .engine import Engine, State
from .overlay import load_image


BG = "#0f1014"


PANEL = "#17181d"


CARD = "#22242b"


CARD_HOVER = "#2c2f38"


FG = "#eceef3"


MUTED = "#8b909c"


ACCENT = "#7b6cff"


GREEN = "#2fcf7a"


RED = "#ff5a6a"


FONT = "Segoe UI"


class Pill(tk.Label):
    """Плоская кнопка с подсветкой при наведении и активным состоянием."""

    def __init__(self, parent, text, command, **kw):
        super().__init__(parent, text=text, bg=CARD, fg=FG, font=(FONT, 10),
                         padx=10, pady=6, cursor="hand2", **kw)
        self.command = command
        self.active = False
        self.color = ACCENT
        self.bind("<Button-1>", lambda e: self.command())
        self.bind("<Enter>", lambda e: self._paint(hover=True))
        self.bind("<Leave>", lambda e: self._paint())

    def set_active(self, active, color=ACCENT):
        if active != self.active or color != self.color:
            self.active, self.color = active, color
            self._paint()

    def _paint(self, hover=False):
        if self.active:
            self.config(bg=self.color, fg="#ffffff")
        else:
            self.config(bg=CARD_HOVER if hover else CARD, fg=FG)


class App:
    def __init__(self, root, st):
        self.root, self.st = root, st
        root.title("Hand Effects")
        root.configure(bg=BG)
        root.geometry("1360x820")
        root.minsize(900, 760)

        # --- видео
        self.view = tk.Frame(root, bg=BG)
        self.view.pack(side="left", fill="both", expand=True)
        self.video = tk.Label(self.view, bg=BG, bd=0)
        self.video.place(relx=0.5, rely=0.5, anchor="center")
        self.placeholder = tk.Label(self.view, text="", bg=BG, fg=MUTED, font=(FONT, 13))
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        self.view.bind("<Configure>", self._on_resize)
        self.photo = None
        self.seen_seq = -1

        # --- панель
        panel = tk.Frame(root, bg=PANEL, width=290)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        inner = tk.Frame(panel, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=18, pady=18)

        self.power = tk.Label(inner, text="", font=(FONT, 12, "bold"), fg="#ffffff",
                              pady=11, cursor="hand2")
        self.power.pack(fill="x", pady=(0, 4))
        self.power.bind("<Button-1>", lambda e: self.toggle_enabled())

        self.toast = tk.Label(inner, text="", bg=PANEL, fg=ACCENT, font=(FONT, 9), anchor="w")
        self.toast.pack(fill="x")

        self._section(inner, "КАМЕРА")
        camrow = tk.Frame(inner, bg=PANEL)
        camrow.pack(fill="x")
        self.cam_btn = tk.Menubutton(camrow, text="", bg=CARD, fg=FG, activebackground=CARD_HOVER,
                                     activeforeground=FG, font=(FONT, 10), anchor="w", padx=10, pady=7,
                                     relief="flat", bd=0, highlightthickness=0, cursor="hand2",
                                     indicatoron=False)
        self.cam_btn.pack(side="left", fill="x", expand=True)
        self.cam_menu = tk.Menu(self.cam_btn, tearoff=False, bg=CARD, fg=FG, activebackground=ACCENT,
                                activeforeground="#ffffff", bd=0, font=(FONT, 10))
        self.cam_btn.config(menu=self.cam_menu)
        rescan = Pill(camrow, "⟳", self.rescan_cameras)
        rescan.config(padx=9, pady=7)
        rescan.pack(side="left", padx=(6, 0))
        self.shown_cam = None
        self._fill_camera_menu()

        self._section(inner, "ЭФФЕКТ")
        grid = tk.Frame(inner, bg=PANEL)
        grid.pack(fill="x")
        cols = 3
        grid.columnconfigure(tuple(range(cols)), weight=1, uniform="c")
        self.effect_btns = []
        labels = {EFFECTS.index("Liquid Glass"): "Glass", ANIME_EFFECT: "✨ Anime",
                  IMAGE_EFFECT: "🖼 PNG"}
        for i, name in enumerate(EFFECTS):
            b = Pill(grid, labels.get(i, name), lambda i=i: self.set_effect(i))
            b.config(padx=4, font=(FONT, 9))
            b.grid(row=i // cols, column=i % cols, sticky="ew",
                   padx=(0 if i % cols == 0 else 3, 0), pady=(0, 3))
            self.effect_btns.append(b)

        # настройки выбранного эффекта: показывается только нужный блок
        ctx = tk.Frame(inner, bg=PANEL)
        ctx.pack(fill="x")
        self.ctx_image = tk.Frame(ctx, bg=PANEL)
        self.ctx_anime = tk.Frame(ctx, bg=PANEL)
        self.ctx_shown = None

        self._section(self.ctx_anime, "АНИМЕ-СТИЛЬ")
        srow = tk.Frame(self.ctx_anime, bg=PANEL)
        srow.pack(fill="x")
        self.style_btns = {}
        srow.columnconfigure((0, 1, 2), weight=1, uniform="st")
        for j, name in enumerate(ANIME_STYLES):
            b = Pill(srow, name, lambda n=name: self.set_style(n))
            b.config(padx=4, font=(FONT, 9))
            b.grid(row=j // 3, column=j % 3, sticky="ew", padx=(0 if j % 3 == 0 else 3, 0), pady=(0, 3))
            self.style_btns[name] = b
        self.toon_btn = Pill(self.ctx_anime, "Рисовка: контуры + заливки", self.toggle_toon)
        self.toon_btn.pack(fill="x", pady=(3, 0))

        self._section(self.ctx_image, "КАРТИНКА")
        imgrow = tk.Frame(self.ctx_image, bg=PANEL)
        imgrow.pack(fill="x")
        self.img_btn = tk.Menubutton(imgrow, text="", bg=CARD, fg=FG, activebackground=CARD_HOVER,
                                     activeforeground=FG, font=(FONT, 10), anchor="w", padx=10, pady=7,
                                     relief="flat", bd=0, highlightthickness=0, cursor="hand2",
                                     indicatoron=False)
        self.img_btn.pack(side="left", fill="x", expand=True)
        self.img_menu = tk.Menu(self.img_btn, tearoff=False, bg=CARD, fg=FG, activebackground=ACCENT,
                                activeforeground="#ffffff", bd=0, font=(FONT, 10))
        self.img_btn.config(menu=self.img_menu)
        add = Pill(imgrow, "＋", self.add_image)
        add.config(padx=9, pady=7)
        add.pack(side="left", padx=(6, 0))
        self._fill_image_menu()

        self._section(inner, "СИЛА")
        self.strength_var = tk.DoubleVar(value=st.strength)
        tk.Scale(inner, from_=0.2, to=3.0, resolution=0.1, orient="horizontal",
                 variable=self.strength_var, command=self._on_strength,
                 bg=PANEL, fg=FG, troughcolor=CARD, activebackground=ACCENT,
                 highlightthickness=0, bd=0, sliderrelief="flat", sliderlength=22,
                 width=10, font=(FONT, 9)).pack(fill="x")

        self._section(inner, "ФОРМА")
        seg = tk.Frame(inner, bg=PANEL)
        seg.pack(fill="x")
        seg.columnconfigure((0, 1), weight=1, uniform="s")
        # чем задаётся рамка
        self.two_btn = Pill(seg, "2 руки · 4 пальца", lambda: self.set_three(False))
        self.three_btn = Pill(seg, "1 рука · 3 пальца", lambda: self.set_three(True))
        self.two_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=(0, 3))
        self.three_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0), pady=(0, 3))
        # ровная или по пальцам
        self.rect_btn = Pill(seg, "Прямоугольник", lambda: self.set_mode(False))
        self.free_btn = Pill(seg, "По пальцам", lambda: self.set_mode(True))
        self.rect_btn.grid(row=1, column=0, sticky="ew", padx=(0, 3))
        self.free_btn.grid(row=1, column=1, sticky="ew", padx=(3, 0))
        for b in (self.two_btn, self.three_btn):
            b.config(font=(FONT, 9))

        self._section(inner, "ПОКАЗЫВАТЬ")
        tog = tk.Frame(inner, bg=PANEL)
        tog.pack(fill="x")
        tog.columnconfigure((0, 1), weight=1, uniform="t")
        self.outline_btn = Pill(tog, "Контур", self.toggle_outline)
        self.points_btn = Pill(tog, "Точки пальцев", self.toggle_points)
        self.outline_btn.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.points_btn.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        # --- низ панели
        bottom = tk.Frame(inner, bg=PANEL)
        bottom.pack(side="bottom", fill="x")
        tk.Label(bottom, justify="left", anchor="w", bg=PANEL, fg=MUTED, font=(FONT, 9),
                 text=("• пальцы рамки в одну точку — вкл / выкл\n"
                       "• кулак (когда выкл) — след. эффект")).pack(fill="x")
        self.stats = tk.Label(bottom, text="", bg=PANEL, fg="#5d616c", font=("Consolas", 9), anchor="w", justify="left")
        self.stats.pack(fill="x", pady=(10, 0))

        # --- клавиши
        root.bind("<space>", lambda e: self.toggle_enabled())
        root.bind("<Key-e>", lambda e: self.next_effect())
        root.bind("<Key-i>", lambda e: self.add_image())
        root.bind("<Key-plus>", lambda e: self.bump(0.2))
        root.bind("<Key-equal>", lambda e: self.bump(0.2))
        root.bind("<Key-minus>", lambda e: self.bump(-0.2))
        root.bind("<Key-m>", lambda e: self.set_mode(not st.free_mode))
        root.bind("<Key-f>", lambda e: self.set_three(not st.three_finger))
        root.bind("<Key-c>", lambda e: self.toggle_outline())
        root.bind("<Key-h>", lambda e: self.toggle_points())
        root.bind("<Escape>", lambda e: self.close())
        root.bind("<Key-q>", lambda e: self.close())
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.refresh_controls()
        self.tick_video()
        self.tick_ui()

    def _section(self, parent, title):
        tk.Label(parent, text=title, bg=PANEL, fg=MUTED, font=(FONT, 8, "bold"),
                 anchor="w").pack(fill="x", pady=(10, 4))

    # --- действия
    def toggle_enabled(self):
        self.st.enabled = not self.st.enabled
        self.refresh_controls()

    def set_effect(self, i):
        if i == IMAGE_EFFECT and not self.st.images:
            self.add_image()          # картинок ещё нет — сразу предложить выбрать
            return
        self.st.effect = i
        self.refresh_controls()

    def set_style(self, name):
        self.st.anime_style = name
        self.refresh_controls()

    def toggle_toon(self):
        self.st.anime_toon = not self.st.anime_toon
        self.refresh_controls()

    def next_effect(self):
        i = (self.st.effect + 1) % len(EFFECTS)
        if i == IMAGE_EFFECT and not self.st.images:
            i = (i + 1) % len(EFFECTS)
        self.set_effect(i)

    # --- картинки
    def add_image(self):
        from tkinter import filedialog, messagebox
        paths = filedialog.askopenfilenames(
            parent=self.root, title="Выбери картинки",
            filetypes=[("Картинки", "*.png *.jpg *.jpeg *.webp *.bmp"), ("PNG", "*.png"), ("Все файлы", "*.*")])
        loaded = 0
        for p in paths:
            try:
                img = load_image(p)
            except Exception as e:
                messagebox.showerror("Hand Effects", f"{os.path.basename(p)}: {e}", parent=self.root)
                continue
            self.st.images.append((os.path.basename(p), img))
            loaded += 1
        if loaded:
            self.st.image_idx = len(self.st.images) - 1
            self.st.effect = IMAGE_EFFECT
            self.st.enabled = True
            self._fill_image_menu()
            self.refresh_controls()

    def select_image(self, i):
        self.st.image_idx = i
        self.st.effect = IMAGE_EFFECT
        self._fill_image_menu()
        self.refresh_controls()

    def remove_image(self):
        st = self.st
        if not st.images:
            return
        st.images.pop(min(st.image_idx, len(st.images) - 1))
        st.image_idx = max(0, min(st.image_idx, len(st.images) - 1))
        if not st.images and st.effect == IMAGE_EFFECT:
            st.effect = 0
        self._fill_image_menu()
        self.refresh_controls()

    def _fill_image_menu(self):
        st = self.st
        m = self.img_menu
        m.delete(0, "end")
        for i, (name, _img) in enumerate(st.images):
            m.add_command(label=("✓  " if i == st.image_idx else "     ") + name,
                          command=lambda i=i: self.select_image(i))
        if st.images:
            m.add_separator()
        m.add_command(label="Загрузить…", command=self.add_image)
        if st.images:
            m.add_command(label="Убрать текущую", command=self.remove_image)
        if st.images:
            name = st.images[min(st.image_idx, len(st.images) - 1)][0]
            if len(name) > 24:
                name = name[:23] + "…"
        else:
            name = "Нет картинок"
        self.img_btn.config(text=f"{name}   ▾")

    def set_three(self, three):
        self.st.three_finger = three
        self.refresh_controls()

    def set_mode(self, free):
        self.st.free_mode = free
        self.refresh_controls()

    def toggle_outline(self):
        self.st.show_outline = not self.st.show_outline
        self.refresh_controls()

    def toggle_points(self):
        self.st.show_points = not self.st.show_points
        self.refresh_controls()

    def select_camera(self, i):
        self.st.cam_request = i
        self._update_cam_label()

    def rescan_cameras(self):
        self.st.cameras = list_cameras()
        self._fill_camera_menu()

    def _fill_camera_menu(self):
        self.cam_menu.delete(0, "end")
        if not self.st.cameras:
            self.cam_menu.add_command(label="Камеры не найдены", state="disabled")
        for i, name in enumerate(self.st.cameras):
            self.cam_menu.add_command(label=name, command=lambda i=i: self.select_camera(i))
        self._update_cam_label()

    def _update_cam_label(self):
        st = self.st
        self.shown_cam = (st.camera_index, st.cam_request, len(st.cameras))
        i = st.cam_request if st.cam_request is not None else st.camera_index
        name = st.cameras[i] if i < len(st.cameras) else ("Нет камер" if not st.cameras else f"Камера {i}")
        if len(name) > 24:
            name = name[:23] + "…"
        self.cam_btn.config(text=f"{name}   ▾")

    def bump(self, d):
        self.st.strength = round(min(3.0, max(0.2, self.st.strength + d)), 1)
        self.strength_var.set(self.st.strength)

    def _on_strength(self, _v):
        self.st.strength = float(self.strength_var.get())

    def _on_resize(self, e):
        self.st.view_size = (max(1, e.width), max(1, e.height))

    def close(self):
        self.st.stop = True
        self.root.after(150, self.root.destroy)

    # --- обновление
    def refresh_controls(self):
        st = self.st
        self.power.config(text="●  ВКЛЮЧЕНО" if st.enabled else "●  ВЫКЛЮЧЕНО",
                          bg=GREEN if st.enabled else RED)
        for i, b in enumerate(self.effect_btns):
            b.set_active(i == st.effect)
        self.rect_btn.set_active(not st.free_mode)
        self.free_btn.set_active(st.free_mode)
        self.two_btn.set_active(not st.three_finger)
        self.three_btn.set_active(st.three_finger)
        self.outline_btn.set_active(st.show_outline)
        self.points_btn.set_active(st.show_points)
        for name, b in self.style_btns.items():
            b.set_active(name == st.anime_style)
        self.toon_btn.set_active(st.anime_toon)
        want = {IMAGE_EFFECT: self.ctx_image, ANIME_EFFECT: self.ctx_anime}.get(st.effect)
        if want is not self.ctx_shown:
            if self.ctx_shown is not None:
                self.ctx_shown.pack_forget()
            if want is not None:
                want.pack(fill="x")
            self.ctx_shown = want

    def tick_video(self):
        st = self.st
        if st.frame_seq != self.seen_seq and st.frame is not None:
            self.seen_seq = st.frame_seq
            self.photo = ImageTk.PhotoImage(Image.fromarray(st.frame))
            self.video.config(image=self.photo)
            if self.placeholder.winfo_ismapped():
                self.placeholder.place_forget()
        self.root.after(5, self.tick_video)

    def tick_ui(self):
        st = self.st
        # жесты меняют состояние из потока обработки — синхронизируем кнопки
        self.refresh_controls()
        if abs(self.strength_var.get() - st.strength) > 0.05:
            self.strength_var.set(st.strength)
        msg = st.error or st.status
        if st.frame is None:
            # нет картинки (запуск / переключение камеры / ошибка) — показываем статус
            if self.photo is not None:
                self.video.config(image="")
                self.photo = None
            self.placeholder.config(text=msg or "")
            if not self.placeholder.winfo_ismapped():
                self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        if self.shown_cam != (st.camera_index, st.cam_request, len(st.cameras)):
            self._update_cam_label()
        self.toast.config(text=st.toast if time.time() < st.toast_until else "")
        anime = f" · {st.anime_info}" if st.effect == ANIME_EFFECT and st.anime_info else ""
        self.stats.config(text=f"{st.fps:4.1f} FPS · руки {st.ai_ms:4.1f} ms\n{st.cam_desc}"
                          + anime + (f"\n{st.error}" if st.error else ""))
        self.root.after(120, self.tick_ui)


def main():
    st = State()
    try:  # чёткий текст на экранах с масштабированием
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    st.cameras = list_cameras()
    st.cam_request = 0
    Engine(st).start()
    root = tk.Tk()
    App(root, st)
    root.mainloop()
    st.stop = True
