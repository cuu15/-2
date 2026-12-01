"""
app_tkinter.py — Rot-IIR-SSM 心房顫動（AF）偵測展示介面（介面組）

放在「競賽學生包_RotSSM_AF」資料夾裡，與 rotssm_numpy.py 同一層。
執行：python app_tkinter.py
需求：pip install numpy matplotlib        （讀 PTB-XL 原始檔另需 wfdb）

畫面
  左側：紀錄清單、判定 / 頻段影響分析 / 串流回放 / 批次測試、結果燈號
  分頁：12 導程｜串流回放｜頻段影響分析｜極點圖／可靠性／可解釋性｜批次測試｜模型性能｜校準曲線

遵守老師的規則
  · predict() 直接吃原始 mV 訊號（已內建 z-score 與機率校正），不自己再處理
  · 模型計算全部在背景執行緒，畫面只在主執行緒更新（queue + after）
  · 資料庫標註在「判定之後」才顯示
  · 只用測試集紀錄；畫面標示「研究示範用途，非醫療器材」
"""
import csv
import os
import queue
import random
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, NullFormatter

# 打包成 exe 時，weights/ data/ 會在 sys._MEIPASS 底下
BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from rotssm_numpy import RotSSM  # noqa: E402
from rotssm_stream import StreamingRotSSM  # noqa: E402

FS, N = 500, 5000
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
BANDS = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 100)]
FINE_BANDS = [(0, 1), (1, 2), (2, 3.5), (3.5, 5), (5, 10), (10, 20), (20, 40), (40, 100)]
DISCLAIMER = "研究示範用途，非醫療器材，不可用於臨床診斷"

matplotlib.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Heiti TC",
                                          "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
UI_FONT = "Microsoft JhengHei" if sys.platform.startswith("win") else \
    ("PingFang TC" if sys.platform == "darwin" else "Noto Sans CJK TC")
MONO_FONT = "Consolas" if sys.platform.startswith("win") else \
    ("Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono")
# 介面用色（僅影響 UI；ECG 與分析圖維持各自白底／粉紅網格）
UI_BG = "#0b1220"             # 深海軍藍主背景
UI_CARD = "#111c2e"           # 深藍灰區塊
UI_CARD_ALT = "#16243a"
UI_LINE = "#263750"           # 低對比細邊框
UI_TEXT = "#e6edf7"
UI_MUTED = "#a8b5c7"
UI_ACCENT = "#35c2d1"         # 科技青藍色
UI_ACCENT_DARK = "#147e91"
UI_OK = "#56c596"
UI_WARN = "#e6a66b"
UI_ERROR = "#e58a91"
BG_PENDING = "#17263a"

PAPER = "#fff5f5"
GRID_MINOR = "#f6caca"
GRID_MAJOR = "#e88a8a"
RED, GREEN, GREY = "#e74c3c", "#27ae60", "#95a5a6"
BG_AF, BG_OK = "#f8c4c4", "#c8ecd0"


def ecg_paper(ax, x_major=0.2, y_major=0.5):
    ax.set_facecolor(PAPER)
    ax.xaxis.set_major_locator(MultipleLocator(x_major))
    ax.yaxis.set_major_locator(MultipleLocator(y_major))
    ax.xaxis.set_minor_locator(MultipleLocator(x_major / 5))
    ax.yaxis.set_minor_locator(MultipleLocator(y_major / 5))
    ax.grid(which="minor", color=GRID_MINOR, lw=0.3)
    ax.grid(which="major", color=GRID_MAJOR, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, labelsize=7, colors="#888")
    for s in ax.spines.values():
        s.set_color(GRID_MAJOR)


def auroc(y, p):
    """Mann–Whitney U（排名法），同分取平均排名，O(n log n)。"""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    while i < len(sp):                         # 同分 → 平均排名
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, p):
    """PR 曲線下面積（average precision）。"""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if (y == 1).sum() == 0:
        return float("nan")
    o = np.argsort(-p, kind="mergesort")
    tp = np.cumsum(y[o] == 1)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * (y[o] == 1)).sum() / (y == 1).sum())


def confusion_metrics(y, pred):
    """回傳 dict：TP FN FP TN 與各項指標；分母為 0 時給 nan。"""
    y, pred = np.asarray(y), np.asarray(pred).astype(bool)
    tp = int(((y == 1) & pred).sum()); fn = int(((y == 1) & ~pred).sum())
    fp = int(((y == 0) & pred).sum()); tn = int(((y == 0) & ~pred).sum())
    div = lambda a, b: a / b if b else float("nan")
    return dict(TP=tp, FN=fn, FP=fp, TN=tn,
                acc=div(tp + tn, tp + fn + fp + tn), sens=div(tp, tp + fn), spec=div(tn, tn + fp),
                ppv=div(tp, tp + fp), npv=div(tn, tn + fn), f1=div(2 * tp, 2 * tp + fp + fn),
                bal=(div(tp, tp + fn) + div(tn, tn + fp)) / 2)          # 平衡準確率（不受 AF 比例影響）


def spec_at_sens(y, p, target=0.90):
    """敏感度達到 target 時，最高可得的特異度（ROC 上讀值，只用來報告，不用來改門檻）。"""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos = np.sort(p[y == 1])
    if pos.size == 0 or (y == 0).sum() == 0:
        return float("nan"), float("nan")
    k = int(np.floor((1 - target) * pos.size + 1e-9))   # 最多可漏抓 k 筆
    t = pos[k]
    return float((p[y == 0] < t).mean()), float(t)


# ======================================================================
class Record:
    """一筆紀錄。x 可以先給，或用 loader 需要時再讀（PTB-XL 原始檔）。"""

    def __init__(self, ecg_id, label, x=None, loader=None):
        try:
            ecg_id = int(ecg_id)
        except (TypeError, ValueError):
            ecg_id = str(ecg_id)              # 外部資料庫的編號可能是文字
        self.id, self.label, self._x, self._loader = ecg_id, label, x, loader

    @property
    def x(self):
        if self._x is None:
            self._x = np.asarray(self._loader(), dtype=np.float32)
        return self._x


class Worker(threading.Thread):
    """唯一的背景計算執行緒：工作排隊依序做，結果丟回主執行緒的 queue。"""

    def __init__(self, out_q):
        super().__init__(daemon=True)
        self.jobs, self.out = queue.Queue(), out_q

    def submit(self, tag, fn, *args):
        self.jobs.put((tag, fn, args))

    def run(self):
        while True:
            tag, fn, args = self.jobs.get()
            try:
                self.out.put((tag, fn(*args), None))
            except Exception as e:  # 錯誤也交回主執行緒顯示
                self.out.put((tag, None, e))


class RandomTestDialog(tk.Toplevel):
    """隨機抽樣測試的設定視窗。"""

    def __init__(self, master, n_total, n_af, has_label):
        super().__init__(master)
        self.title("隨機抽樣測試")
        self.resizable(False, False)
        self.transient(master)
        self.result = None
        f = ttk.Frame(self, padding=16)
        f.pack()
        ttk.Label(f, text=f"目前清單共 {n_total} 筆（AF {n_af} 筆）", font=(UI_FONT, 11, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(f, text="抽幾筆").grid(row=1, column=0, sticky="w", pady=(10, 2))
        self.n = tk.IntVar(value=min(50, n_total))
        ttk.Spinbox(f, from_=2, to=n_total, textvariable=self.n, width=8).grid(
            row=1, column=1, sticky="w", pady=(10, 2))
        ttk.Label(f, text="亂數種子（請評審說一個數字）").grid(row=2, column=0, sticky="w", pady=2)
        self.seed = tk.StringVar(value=str(random.randint(1, 9999)))
        e = ttk.Entry(f, textvariable=self.seed, width=10)
        e.grid(row=2, column=1, sticky="w", pady=2)
        self.mode = tk.StringVar(value="half" if has_label and 0 < n_af < n_total else "natural")
        ttk.Radiobutton(f, text="AF、非 AF 各半（看得到兩類的表現）", value="half",
                        variable=self.mode).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Radiobutton(f, text="依資料原本比例（AF 約 6.7%，最接近真實情況）", value="natural",
                        variable=self.mode).grid(row=4, column=0, columnspan=2, sticky="w")
        if not has_label or n_af == 0:
            self.mode.set("natural")
        ttk.Label(f, text="同一個種子每次抽到的紀錄都一樣，可以事後重現。", style="Small.TLabel").grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        b = ttk.Frame(f)
        b.grid(row=6, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(b, text="取消", command=self.destroy).pack(side="right")
        ttk.Button(b, text="開始抽樣測試", style="Accent.TButton", command=self._ok).pack(side="right", padx=6)
        self.bind("<Return>", lambda ev: self._ok())
        self.bind("<Escape>", lambda ev: self.destroy())
        e.focus_set()
        e.select_range(0, "end")
        self.grab_set()

    def _ok(self):
        try:
            n = int(self.n.get())
            seed = int(self.seed.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("輸入錯誤", "筆數和亂數種子都要是整數。", parent=self)
            return
        if n < 2:
            messagebox.showerror("輸入錯誤", "至少抽 2 筆。", parent=self)
            return
        self.result = (n, seed, self.mode.get())
        self.destroy()


# ======================================================================
class App(tk.Tk):
    MODE_REC = "逐點遞迴 O(1)"
    MODE_PAD = "每秒重算（補零）"

    def __init__(self):
        super().__init__()
        self.title(f"Rot-IIR-SSM 心房顫動偵測展示（{DISCLAIMER}）")
        self.geometry("1400x860")
        self.minsize(1250, 760)

        self.q = queue.Queue()
        self.worker = Worker(self.q)
        self.worker.start()

        try:
            self.model = RotSSM(os.path.join(BASE, "weights", "best_macro_f1.pt"),
                                os.path.join(BASE, "weights", "calibration.json"))
        except Exception as e:
            messagebox.showerror("模型載入失敗",
                                 f"{e}\n\n請確認 app_tkinter.py 放在學生包資料夾內，"
                                 "旁邊有 weights/ 資料夾。")
            raise SystemExit(1)
        self.thr = float(self.model.cal["threshold_clinical"])
        self.streamer = StreamingRotSSM(self.model)   # 逐點遞迴版（同一組權重）

        self.records, self.cur, self.token = [], None, 0
        self.integrity = ""
        self.ext_source = ""
        self.fine = tk.BooleanVar(value=False)
        self._busy = False
        self._batch_cancel = False
        self.batch_rows = []

        # 串流狀態
        self.s_lead = tk.StringVar(value="II")
        self.s_speed = tk.StringVar(value="1x")
        self.s_mode = tk.StringVar(value=self.MODE_REC)
        self.s_style = tk.StringVar(value="監視器")
        self._peak_cache = {}
        self.s_fed, self.s_curve = 0, []
        self.s_pos, self.s_playing, self.s_after = 0.0, False, None
        self.s_probs = np.full(10, np.nan)
        self.s_req_k, self.s_pending = 0, False
        self.s_bg = None
        self.s_token = 0

        self._style()
        self._build_ui()
        self._load_npz(os.path.join(BASE, "data", "demo_20.npz"), "示範資料 demo_20（測試集 20 筆）")
        self._plot_poles()
        if self.records:                  # 開啟時先顯示第一筆，畫面不會空白
            self.lb.selection_set(0)
            self.on_select()
        self.bind("<space>", lambda e: self.toggle_stream() if self.nb.index("current") == 1 else None)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.after(100, self._poll_queue)

    # ================================================================ 版面
    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        self.configure(bg=UI_BG)
        st.configure(".", font=(UI_FONT, 10), background=UI_BG, foreground=UI_TEXT)
        st.configure("TFrame", background=UI_BG)
        st.configure("TLabel", background=UI_BG, foreground=UI_TEXT)
        st.configure("Small.TLabel", background=UI_BG, foreground=UI_MUTED, font=(UI_FONT, 9))
        st.configure("Warn.TLabel", background=UI_BG, foreground=UI_WARN, font=(UI_FONT, 9, "bold"))
        st.configure("Big.TLabel", background=UI_BG, foreground=UI_TEXT, font=(UI_FONT, 22, "bold"))
        st.configure("Meta.TLabel", background=UI_BG, foreground=UI_MUTED, font=(UI_FONT, 9))
        st.configure("Title.TLabel", background=UI_BG, foreground=UI_TEXT, font=(UI_FONT, 16, "bold"))
        st.configure("Subtitle.TLabel", background=UI_BG, foreground=UI_MUTED, font=(UI_FONT, 9))
        st.configure("Ready.TLabel", background=UI_BG, foreground=UI_OK, font=(UI_FONT, 9, "bold"))
        st.configure("Busy.TLabel", background=UI_BG, foreground=UI_WARN, font=(UI_FONT, 9, "bold"))
        st.configure("MetricName.TLabel", background=UI_BG, foreground=UI_MUTED, font=(UI_FONT, 8))
        st.configure("MetricValue.TLabel", background=UI_BG, foreground=UI_ACCENT, font=(UI_FONT, 12, "bold"))
        st.configure("TButton", padding=(8, 5), background=UI_CARD_ALT, foreground=UI_TEXT,
                     bordercolor=UI_LINE, lightcolor=UI_LINE, darkcolor=UI_LINE, focuscolor=UI_ACCENT)
        st.map("TButton", background=[("disabled", UI_CARD), ("pressed", UI_ACCENT_DARK),
                                      ("active", "#203652")],
               foreground=[("disabled", "#718096"), ("active", "#ffffff")])
        st.configure("Side.TButton", padding=(8, 6), font=(UI_FONT, 10))
        st.configure("Accent.TButton", padding=(8, 8), foreground="#07131c", background=UI_ACCENT,
                     bordercolor=UI_ACCENT, lightcolor=UI_ACCENT, darkcolor=UI_ACCENT,
                     font=(UI_FONT, 11, "bold"))
        st.map("Accent.TButton", background=[("disabled", "#355365"), ("pressed", UI_ACCENT_DARK),
                                              ("active", "#63d3df")],
               foreground=[("disabled", "#a1b1bf"), ("active", "#07131c")])
        st.configure("Section.TLabelframe", background=UI_BG, bordercolor=UI_LINE, padding=(8, 6))
        st.configure("Section.TLabelframe.Label", background=UI_BG, foreground=UI_ACCENT,
                     font=(UI_FONT, 10, "bold"))
        st.configure("TLabelframe", background=UI_BG, bordercolor=UI_LINE)
        st.configure("TLabelframe.Label", background=UI_BG, foreground=UI_ACCENT,
                     font=(UI_FONT, 10, "bold"))
        st.configure("TNotebook", background=UI_BG, bordercolor=UI_LINE, tabmargins=(2, 4, 2, 0))
        st.configure("TNotebook.Tab", background=UI_CARD_ALT, foreground=UI_MUTED,
                     padding=(9, 6), font=(UI_FONT, 9, "bold"), bordercolor=UI_LINE)
        st.map("TNotebook.Tab", background=[("selected", UI_CARD), ("active", "#203652")],
               foreground=[("selected", UI_ACCENT), ("active", UI_TEXT)])
        st.configure("Treeview", rowheight=26, font=(UI_FONT, 9), background=UI_CARD,
                     fieldbackground=UI_CARD, foreground=UI_TEXT, bordercolor=UI_LINE)
        st.map("Treeview", background=[("selected", "#1b5265")], foreground=[("selected", "#ffffff")])
        st.configure("Treeview.Heading", font=(UI_FONT, 9, "bold"), background=UI_CARD_ALT,
                     foreground=UI_TEXT, bordercolor=UI_LINE, padding=(5, 6))
        st.map("Treeview.Heading", background=[("active", "#203652")])
        st.configure("TCheckbutton", background=UI_BG, foreground=UI_TEXT)
        st.map("TCheckbutton", background=[("active", UI_BG)], foreground=[("disabled", UI_MUTED)])
        st.configure("TCombobox", fieldbackground=UI_CARD, background=UI_CARD_ALT,
                     foreground=UI_TEXT, arrowcolor=UI_ACCENT, bordercolor=UI_LINE)
        st.map("TCombobox", fieldbackground=[("readonly", UI_CARD)],
               foreground=[("readonly", UI_TEXT)])
        st.configure("TProgressbar", troughcolor=UI_CARD_ALT, background=UI_ACCENT,
                     bordercolor=UI_LINE, lightcolor=UI_ACCENT, darkcolor=UI_ACCENT)
        st.configure("TSeparator", background=UI_LINE)

    def _build_header(self):
        """頂部系統標題區（只有顯示，沒有功能）。"""
        head = ttk.Frame(self, padding=(14, 8, 14, 6))
        head.pack(side="top", fill="x")
        ttl = ttk.Frame(head)
        ttl.pack(side="left")
        ttk.Label(ttl, text="Rot-IIR-SSM 心房顫動偵測系統", style="Title.TLabel").pack(anchor="w")
        ttk.Label(ttl, text="ECG Intelligence System  ·  12-lead Atrial Fibrillation Detection",
                  style="Subtitle.TLabel").pack(anchor="w")
        info = ttk.Frame(head)
        info.pack(side="right")
        self.hdr_state = ttk.Label(info, text="● 系統就緒  Ready", style="Ready.TLabel")
        self.hdr_state.pack(anchor="e")
        n_param = sum(v.size for k, v in self.model.sd.items()
                      if "running" not in k and "num_batches" not in k)
        ttk.Label(info, style="Meta.TLabel",
                  text=f"模型 Rot-IIR-SSM（{n_param:,} 參數）  ·  溫度校正 T = {self.model.cal['T']:g}"
                       f"  ·  門檻 {self.thr}  ·  CPU 推論").pack(anchor="e")
        ttk.Separator(self, orient="horizontal").pack(side="top", fill="x")

    def _build_ui(self):
        self._build_header()
        # ---- 左側面板
        left = ttk.Frame(self, padding=(10, 8, 8, 8), width=290)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        ttk.Separator(self, orient="vertical").pack(side="left", fill="y")

        dfr = ttk.LabelFrame(left, text=" ① 資料來源  Data ", style="Section.TLabelframe")
        dfr.pack(fill="both", expand=True)
        self.src_label = ttk.Label(dfr, text="", style="Small.TLabel", wraplength=250)
        self.src_label.pack(anchor="w")
        row = ttk.Frame(dfr)
        row.pack(fill="x", pady=4)
        row.columnconfigure((0, 1), weight=1, uniform="src")
        ttk.Button(row, text="開啟 npz…", style="Side.TButton",
                   command=self.open_npz).grid(row=0, column=0, sticky="ew")
        ttk.Button(row, text="讀取 PTB-XL…", style="Side.TButton",
                   command=self.open_ptbxl).grid(row=0, column=1, sticky="ew", padx=(4, 0))
        lbf = ttk.Frame(dfr)
        lbf.pack(fill="both", expand=True)
        self.lb = tk.Listbox(lbf, height=4, font=(MONO_FONT, 11), exportselection=False,
                             activestyle="none", selectbackground=UI_ACCENT_DARK, selectforeground="white",
                             relief="flat", bd=0, highlightthickness=1, highlightbackground=UI_LINE,
                             highlightcolor=UI_ACCENT, background=UI_CARD, foreground=UI_TEXT)
        sb = ttk.Scrollbar(lbf, orient="vertical", command=self.lb.yview)
        self.lb.configure(yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.lb.bind("<<ListboxSelect>>", self.on_select)

        ofr = ttk.LabelFrame(left, text=" ② 分析操作  Analysis ", style="Section.TLabelframe")
        ofr.pack(fill="x", pady=(8, 0))
        ofr.columnconfigure((0, 1), weight=1, uniform="ops")
        self.btn_pred = ttk.Button(ofr, text="判定", style="Accent.TButton",
                                   command=self.on_predict, state="disabled")
        self.btn_pred.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.btn_expl = ttk.Button(ofr, text="頻段影響分析", style="Side.TButton",
                                   command=self.on_explain, state="disabled")
        self.btn_expl.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        self.btn_stream = ttk.Button(ofr, text="串流回放", style="Side.TButton",
                                     command=self.open_stream, state="disabled")
        self.btn_stream.grid(row=1, column=1, sticky="ew", pady=(6, 0), padx=(4, 0))
        ttk.Checkbutton(ofr, text="細分 0–5 Hz（多跑 3 次）", variable=self.fine).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self.btn_batch = ttk.Button(ofr, text="批次測試（清單全部）", style="Side.TButton",
                                    command=self.on_batch)
        self.btn_batch.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.btn_rand1 = ttk.Button(ofr, text="隨機抽一筆", style="Side.TButton",
                                    command=self.on_random_one)
        self.btn_rand1.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.btn_randn = ttk.Button(ofr, text="隨機抽樣測試…", style="Side.TButton",
                                    command=self.on_random_test)
        self.btn_randn.grid(row=4, column=1, sticky="ew", pady=(4, 0), padx=(4, 0))

        rfr = ttk.LabelFrame(left, text=" ③ AI 判定結果  Result ", style="Section.TLabelframe")
        rfr.pack(fill="x", pady=(8, 0))
        card = tk.Frame(rfr, highlightthickness=1, highlightbackground=UI_LINE, bd=0)
        card.pack(fill="x")
        self.lbl_result = tk.Label(card, text="請選擇紀錄", font=(UI_FONT, 20, "bold"),
                                   height=1, pady=4, bd=0, bg=BG_PENDING, fg=UI_MUTED)
        self.lbl_result.pack(fill="x")
        self.lbl_result_sub = tk.Label(card, text="No record selected", font=(UI_FONT, 9),
                                       bd=0, bg=BG_PENDING, fg=UI_MUTED, pady=2)
        self.lbl_result_sub.pack(fill="x")
        grid = ttk.Frame(rfr)
        grid.pack(fill="x", pady=(6, 2))
        grid.columnconfigure((0, 1, 2), weight=1, uniform="metric")
        self.metric = {}
        for c, (key, name) in enumerate((("p", "AF 機率\nProbability"), ("thr", "判定門檻\nThreshold"),
                                         ("t", "推論時間\nInference"))):
            ttk.Label(grid, text=name, style="MetricName.TLabel", justify="center").grid(row=0, column=c)
            self.metric[key] = ttk.Label(grid, text="—", style="MetricValue.TLabel")
            self.metric[key].grid(row=1, column=c)
        self.metric["thr"].configure(text=f"{self.thr}")
        self.lbl_detail = ttk.Label(rfr, text="", justify="left", wraplength=255, style="Small.TLabel")
        self.lbl_detail.pack(anchor="w", pady=(4, 0))

        bottom = ttk.Frame(left)
        bottom.pack(side="bottom", fill="x", pady=(6, 0), before=dfr)   # 先保留底部聲明的空間
        ttk.Separator(bottom, orient="horizontal").pack(fill="x", pady=(0, 4))
        ttk.Label(bottom, text=f"※{DISCLAIMER}", style="Warn.TLabel",
                  wraplength=265).pack(anchor="w")
        self.prog = ttk.Progressbar(bottom, mode="determinate", maximum=100)
        self.prog.pack(fill="x", pady=(4, 2))
        self.status = ttk.Label(bottom, text="", style="Small.TLabel", wraplength=265)
        self.status.pack(anchor="w")

        # ---- 右側分頁
        self.nb = ttk.Notebook(self)
        self.nb.pack(side="right", fill="both", expand=True, padx=(8, 8), pady=(6, 8))
        self._tab_ecg()
        self._tab_stream()
        self._tab_band()
        self._tab_poles()
        self._tab_batch()
        self._tab_reliability()
        self._tab_calibration_curve()

    def _canvas(self, parent, figsize):
        fig = Figure(figsize=figsize, dpi=100, facecolor="white")
        cv = FigureCanvasTkAgg(fig, master=parent)
        cv.get_tk_widget().pack(fill="both", expand=True)
        return fig, cv

    def _tab_ecg(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="12 導程 ECG")
        self.fig_ecg, self.cv_ecg = self._canvas(f, (11, 7.8))

    def _tab_stream(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="串流回放 Stream")
        bar = ttk.Frame(f, padding=(6, 6))
        bar.pack(fill="x")
        self.btn_play = ttk.Button(bar, text="▶ 播放", width=9, command=self.toggle_stream)
        self.btn_play.pack(side="left")
        ttk.Button(bar, text="⟲ 重來", width=8, command=self.reset_stream).pack(side="left", padx=4)
        ttk.Label(bar, text="導程").pack(side="left", padx=(12, 2))
        cb = ttk.Combobox(bar, textvariable=self.s_lead, values=LEADS, width=5, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self._setup_stream_axes())
        ttk.Label(bar, text="速度").pack(side="left", padx=(12, 2))
        ttk.Combobox(bar, textvariable=self.s_speed, values=["0.5x", "1x", "2x"],
                     width=5, state="readonly").pack(side="left")
        ttk.Label(bar, text="模式").pack(side="left", padx=(12, 2))
        mcb = ttk.Combobox(bar, textvariable=self.s_mode, values=[self.MODE_REC, self.MODE_PAD],
                           width=15, state="readonly")
        mcb.pack(side="left")
        mcb.bind("<<ComboboxSelected>>", lambda e: (self._update_mode_note(), self.reset_stream()))
        ttk.Label(bar, text="畫面").pack(side="left", padx=(12, 2))
        scb = ttk.Combobox(bar, textvariable=self.s_style, values=["監視器", "心電圖紙"],
                           width=7, state="readonly")
        scb.pack(side="left")
        scb.bind("<<ComboboxSelected>>", lambda e: self._setup_stream_axes())
        row2 = ttk.Frame(f, padding=(6, 0, 6, 2))       # 第二列：說明文字＋即時結果
        row2.pack(fill="x")
        self.s_big = tk.Label(row2, text="AF 機率 --", font=(UI_FONT, 16, "bold"), padx=8,
                              bg=UI_BG, fg=UI_TEXT)
        self.s_big.pack(side="right")
        self.s_note = ttk.Label(row2, text="", style="Small.TLabel", padding=(2, 0), wraplength=700)
        self.s_note.pack(side="left", fill="x", expand=True, anchor="w")
        self._update_mode_note()
        self.fig_s, self.cv_s = self._canvas(f, (11, 7))
        gs = self.fig_s.add_gridspec(2, 1, height_ratios=[2.4, 1], hspace=0.3)
        self.ax_s = self.fig_s.add_subplot(gs[0])
        self.ax_p = self.fig_s.add_subplot(gs[1])
        self.fig_s.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.08)
        self.cv_s.mpl_connect("draw_event", self._on_stream_draw)

    def _tab_band(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="頻段影響分析 Band")
        ttk.Label(f, padding=8, wraplength=1000, justify="left", style="Small.TLabel",
                  text="做法：上圖為這筆紀錄的頻譜（12 導程平均），色塊是被遮罩的頻段；下圖比較遮罩各頻段前後的 AF 機率，"
                       "機率變化越大，代表模型越依賴該頻段。遮罩作用在模型內部各層的頻率響應，不是直接濾波輸入訊號。"
                       "注意：0–5 Hz 含心電圖大部分能量，遮掉後變化最大，部分原因是訊號本身被移除；"
                       "結論應寫「模型主要依賴低頻節律資訊」，不要寫成「找到 AF 的頻率特徵」。").pack(anchor="w")
        self.fig_b, self.cv_b = self._canvas(f, (11, 6.5))
        self._band_placeholder("請先選一筆紀錄並按「判定」，再按「頻段影響分析」。")

    def _tab_poles(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="極點圖／可靠性／可解釋性 Poles")
        ttk.Label(f, padding=8, style="Small.TLabel",
                  wraplength=1000, justify="left",
                  text="12 層 × 270 通道的 IIR 極點（對應論文 Fig. 3）。"
                       "可解釋性：極點角度 θ 就是頻率（f = θ × 500 / 2π Hz），右圖是模型自己學到的頻率分布；"
                       "ρ 越大記憶越長。"
                       "可靠性：所有極點都在單位圓內（ρ < 0.995），結構上保證穩定、不會發散，"
                       "是未來放到晶片上運作的基礎（目前尚未做硬體實作）。").pack(anchor="w")
        self.fig_pol, self.cv_pol = self._canvas(f, (11, 6.5))

    def _tab_batch(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="批次測試 Batch")
        top = ttk.Frame(f, padding=(10, 9, 10, 5))
        top.pack(fill="x")
        self.batch_summary = ttk.Label(top, text="批次評估尚未執行 · 選取資料後按左側「批次測試」或「隨機抽樣測試」開始分析",
                                       font=(UI_FONT, 10, "bold"), foreground=UI_TEXT,
                                       wraplength=820, justify="left")
        self.batch_summary.pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="匯出 CSV", command=self.export_batch, style="Side.TButton").pack(side="right")
        self.btn_cancel = ttk.Button(top, text="停止", command=self._cancel_batch, state="disabled")
        self.btn_cancel.pack(side="right", padx=4)

        # 六項指標卡片：寬視窗 6 欄，較窄視窗自動改為 3×2。
        self.batch_kpi_frame = ttk.Frame(f, padding=(7, 4, 7, 8))
        self.batch_kpi_frame.pack(fill="x")
        self.batch_kpi_cards = []
        self.batch_kpis = {}
        metric_specs = [
            ("auroc", "AUROC", "ROC 曲線下面積"),
            ("sens", "RECALL / SENSITIVITY", "敏感度"),
            ("spec", "SPECIFICITY", "特異度"),
            ("bal", "BALANCED ACCURACY", "平衡準確率"),
            ("f1", "F1-SCORE", "F1 分數"),
            ("ppv", "PRECISION", "精確度"),
        ]
        for key, title, subtitle in metric_specs:
            card = tk.Frame(self.batch_kpi_frame, bg=UI_CARD, highlightthickness=1,
                            highlightbackground=UI_LINE, bd=0, height=76)
            card.grid_propagate(False)
            tk.Label(card, text=title, bg=UI_CARD, fg=UI_MUTED,
                     font=(UI_FONT, 8, "bold"), anchor="w").pack(fill="x", padx=10, pady=(8, 0))
            value = tk.Label(card, text="—", bg=UI_CARD, fg=UI_ACCENT,
                             font=(UI_FONT, 18, "bold"), anchor="w")
            value.pack(fill="x", padx=10, pady=(0, 0))
            tk.Label(card, text=subtitle, bg=UI_CARD, fg=UI_MUTED,
                     font=(UI_FONT, 8), anchor="w").pack(fill="x", padx=10, pady=(0, 5))
            self.batch_kpi_cards.append(card)
            self.batch_kpis[key] = value
        self._metric_columns = None
        self.batch_kpi_frame.bind("<Configure>", self._layout_metric_cards)

        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 9))
        cmf = ttk.Frame(body, width=390)
        cmf.pack(side="right", fill="y", padx=(10, 0))
        cmf.pack_propagate(False)
        self.fig_cm, self.cv_cm = self._canvas(cmf, (4.0, 3.8))
        self._plot_cm(np.zeros((2, 2), dtype=int))
        cols = ("id", "label", "p", "pred", "ok", "t")
        self.tv = ttk.Treeview(body, columns=cols, show="headings")
        for c, t, w in zip(cols, ("ecg_id", "資料庫標註", "AF 機率", "模型判定", "結果", "秒"),
                           (90, 110, 110, 110, 130, 70)):
            self.tv.heading(c, text=t)
            self.tv.column(c, width=w, anchor="center")
        self.tv.tag_configure("wrong", background="#4b2b38", foreground="#ffdce4")
        self.tv.pack(side="left", fill="both", expand=True)
        self.tv.bind("<Double-1>", self._batch_goto)

    def _layout_metric_cards(self, event=None):
        """依批次頁可用寬度排列 KPI 卡片（寬版 6 欄、窄版 3×2）。"""
        width = event.width if event is not None else self.batch_kpi_frame.winfo_width()
        cols = 3 if width < 860 else 6
        if cols == self._metric_columns:
            return
        self._metric_columns = cols
        for column in range(6):
            self.batch_kpi_frame.columnconfigure(column, weight=1 if column < cols else 0)
        for index, card in enumerate(self.batch_kpi_cards):
            card.grid(row=index // cols, column=index % cols, sticky="ew",
                      padx=4, pady=3)

    def _set_batch_kpis(self, values):
        """將既有評估統計以百分比呈現；不自行產生或估算指標。"""
        for key, label in self.batch_kpis.items():
            value = values.get(key, float("nan"))
            label.configure(text="—" if not np.isfinite(value) else f"{value * 100:.2f}%")

    # ================================================================ 資料
    def _set_records(self, recs, src_text):
        self.stop_stream()
        self.token += 1
        self.records, self.cur = recs, None
        self.lb.delete(0, "end")
        for r in recs:
            self.lb.insert("end", f"{str(r.id):>6}")
        if getattr(self, "ext_source", ""):
            note = "外部驗證資料，有 AF 標註"
        elif all(r.label is not None for r in recs):
            note = "全部來自保留測試集"
        else:
            note = "外部資料，無資料庫標註"
        self.src_label.configure(text=f"{src_text}\n共 {len(recs)} 筆（{note}）")
        self._ui_result("none")
        self.lbl_detail.configure(text="")
        for b in (self.btn_pred, self.btn_expl, self.btn_stream):
            b.configure(state="disabled")
        self.fig_ecg.clear()
        self.cv_ecg.draw_idle()

    def _load_npz(self, path, src_text=None):
        name = os.path.basename(path)
        self.status.configure(text=f"讀取 {name} 中…（大檔案要等幾十秒）")
        self.update_idletasks()
        try:
            try:
                d = np.load(path)
                keys = set(d.files)
                ids = d["ecg_id"] if "ecg_id" in keys else d["ids"]
            except ValueError:                 # 文字編號存成 object 陣列
                d = np.load(path, allow_pickle=True)
                keys = set(d.files)
                ids = d["ecg_id"] if "ecg_id" in keys else d["ids"]
            X = d["X"]
            if X.ndim != 3 or X.shape[1:] != (12, N):
                raise ValueError(f"X 的形狀是 {X.shape}，需要 (筆數, 12, 5000)。")
            # 有 ecg_id 的是 PTB-XL 測試集，y = AF 標註；
            # 只有 ids 的是外部資料庫（例如 PTB-DB），y 是別的標籤（心肌梗塞），不能拿來算 AF 成績
            af_labels = "ecg_id" in keys and "y" in keys
            y = d["y"] if af_labels else np.full(len(ids), -1)
            # 有 source 欄位的是外部驗證資料庫（例如 Chapman），有 AF 標註但不在 PTB-XL 名單
            ext_source = str(d["source"]) if "source" in keys else ""
        except Exception as e:
            self.status.configure(text="")
            messagebox.showerror("無法讀取 npz", f"{name}\n\n{type(e).__name__}: {e}\n\n"
                                 "格式需含 X (N,12,5000)，以及 ecg_id 或 ids (N,)。")
            return
        recs = [Record(i, None if int(l) < 0 else int(l), x=X[k])   # 標註 -1 = 未知
                for k, (i, l) in enumerate(zip(ids, y))]
        self.integrity = ""
        self.ext_source = ext_source
        self._set_records(recs, src_text or name)
        self.status.configure(text=f"已載入 {len(recs)} 筆")
        if af_labels and ext_source:
            self.status.configure(text=f"外部驗證資料：{ext_source}（模型從沒見過，不在 PTB-XL 名單）")
        elif af_labels:
            self._check_integrity(recs, name)
        if not af_labels:
            messagebox.showinfo(
                "外部資料",
                f"{name} 共 {len(recs)} 筆，是模型從沒看過的外部資料庫。\n\n"
                "檔內的 y 不是 AF 標註（PTB-DB 是心肌梗塞標籤），已忽略。\n"
                "這份資料只能「體驗」模型在陌生資料上的判定，不能計算 AF 準確率。")

    def _check_integrity(self, recs, name):
        """檢查：編號都在保留測試集名單、沒有重複、標註與名單一致。"""
        try:
            with open(os.path.join(BASE, "data", "test_ecg_ids.csv"), encoding="utf-8") as f:
                ref = {int(r["ecg_id"]): int(r["label_af"]) for r in csv.DictReader(f)}
        except Exception:
            return
        ids = [r.id for r in recs]
        not_in = [i for i in ids if i not in ref]
        dup = len(ids) - len(set(ids))
        bad = [r.id for r in recs if r.id in ref and r.label is not None and r.label != ref[r.id]]
        ok = not not_in and not dup and not bad
        msg = (f"資料檢查：{len(ids) - len(not_in)}/{len(ids)} 筆在保留測試集名單　"
               f"重複 {dup}　標註不一致 {len(bad)}　" + ("✔ 通過" if ok else "✘ 有問題"))
        self.status.configure(text=msg)
        self.integrity = msg
        if not ok:
            messagebox.showwarning(
                "資料檢查未通過",
                f"{name}\n\n{msg}\n\n"
                + (f"不在測試集名單的例子：{not_in[:5]}（這些病人可能參與過訓練，不能拿來算成績）\n" if not_in else "")
                + (f"標註不一致的例子：{bad[:5]}\n" if bad else ""))

    def open_npz(self):
        p = filedialog.askopenfilename(title="選擇 npz（格式同 demo_20.npz）",
                                       initialdir=os.path.join(BASE, "data"),
                                       filetypes=[("NumPy npz", "*.npz")])
        if p:
            self._load_npz(p)

    def open_ptbxl(self):
        try:
            import wfdb
        except ImportError:
            messagebox.showerror("缺少套件", "讀 PTB-XL 原始檔需要 wfdb：\n\npip install wfdb")
            return
        root = filedialog.askdirectory(title="選擇 PTB-XL 資料夾（裡面要有 records500）")
        if not root:
            return
        if not os.path.isdir(os.path.join(root, "records500")):
            messagebox.showerror("資料夾不對", "這個資料夾裡沒有 records500/。\n請選 PTB_XL_1.03 那一層。")
            return
        n = simpledialog.askinteger("抽樣", "AF、非 AF 各抽幾筆？（固定亂數種子，每次結果相同）",
                                    initialvalue=25, minvalue=1, maxvalue=1000, parent=self)
        if not n:
            return
        with open(os.path.join(BASE, "data", "test_ecg_ids.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rng = random.Random(0)
        picked = []
        for lab in ("1", "0"):
            group = [r for r in rows if r["label_af"] == lab]
            picked += rng.sample(group, min(n, len(group)))
        picked.sort(key=lambda r: int(r["ecg_id"]))
        missing = [r for r in picked if not os.path.isfile(os.path.join(root, r["filename_hr"] + ".dat"))]
        if missing:
            messagebox.showwarning("部分檔案不存在",
                                   f"{len(missing)} 筆在資料夾中找不到（例如 {missing[0]['filename_hr']}），已略過。")
            picked = [r for r in picked if r not in missing]

        def loader(fn):
            return lambda: wfdb.rdsamp(os.path.join(root, fn))[0].T  # (5000,12) → (12,5000)

        self.ext_source = ""
        self._set_records([Record(r["ecg_id"], int(r["label_af"]), loader=loader(r["filename_hr"]))
                           for r in picked], f"PTB-XL 原始檔：{root}")

    # ================================================================ 選取 / 12 導程
    def on_select(self, _e=None):
        sel = self.lb.curselection()
        if not sel or self._busy:
            return
        self.stop_stream()
        self.token += 1
        self.cur = self.records[sel[0]]
        try:
            x = self.cur.x
        except Exception as e:
            messagebox.showerror("讀取失敗", str(e))
            return
        if x.shape != (12, N):
            messagebox.showerror("格式錯誤", f"這筆形狀是 {x.shape}，需要 (12, 5000)。"
                                 "\n（wfdb 讀出的要先 .T 轉置）")
            return
        self.plot_ecg(x)
        self._ui_result("pending")
        self.lbl_detail.configure(text=f"ecg_id = {self.cur.id}")
        self.btn_pred.configure(state="normal")
        self.btn_expl.configure(state="disabled")
        self.btn_stream.configure(state="normal")
        self._band_placeholder("請先按「判定」，再按「頻段影響分析」。")
        self.reset_stream()
        if self.nb.index("current") in (2, 3, 4):
            self.nb.select(0)

    def plot_ecg(self, x):
        fig = self.fig_ecg
        fig.clear()
        gs = fig.add_gridspec(6, 2, hspace=0.12, wspace=0.035)
        t = np.arange(N) / FS
        for i in range(12):
            ax = fig.add_subplot(gs[i % 6, i // 6])
            ecg_paper(ax)
            ax.plot(t, x[i], lw=0.6, color="black")
            lo, hi = np.percentile(x[i], [0.5, 99.5])
            pad = max(0.25, 0.12 * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlim(0, 10)
            ax.xaxis.set_major_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(NullFormatter())
            ax.text(0.008, 0.9, LEADS[i], transform=ax.transAxes, fontsize=10, weight="bold",
                    va="top", color="#233044",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID_MAJOR, lw=0.6, alpha=0.9))
            if i % 6 == 5:
                ax.set_xticks(range(11))
                ax.set_xticklabels([str(s) for s in range(11)])
                ax.xaxis.set_minor_locator(MultipleLocator(0.2))
                ax.tick_params(axis="x", labelsize=8, colors="#65758b", pad=2)
                ax.set_xlabel("時間 (s)　·　格線：小格 0.04 s × 0.1 mV，大格 0.2 s × 0.5 mV",
                              fontsize=8, color="#65758b")
        fig.subplots_adjust(left=0.012, right=0.99, top=0.985, bottom=0.065)
        self.cv_ecg.draw_idle()

    # ================================================================ 判定
    def _ui_result(self, state, p=None, dt=None):
        """只更新結果區的外觀：state = none / pending / running / af / nonaf。"""
        look = {"none": ("請選擇紀錄", "No record selected", BG_PENDING, UI_MUTED),
                "pending": ("尚未判定", "Pending", BG_PENDING, UI_TEXT),
                "running": ("判定中…", "Running inference", BG_PENDING, UI_TEXT),
                "af": ("AF", "Atrial Fibrillation", BG_AF, "#922b21"),
                "nonaf": ("非 AF", "Non-AF", BG_OK, "#1e8449")}[state]
        self.lbl_result.configure(text=look[0], bg=look[2], fg=look[3])
        self.lbl_result_sub.configure(text=look[1], bg=look[2], fg=look[3])
        self.metric["p"].configure(text="—" if p is None else f"{p:.3f}",
                                   foreground=look[3] if state in ("af", "nonaf") else UI_TEXT)
        self.metric["t"].configure(text="—" if dt is None else f"{dt:.2f} s")

    def _set_busy(self, busy, msg=""):
        self._busy = busy
        st = "disabled" if busy else "normal"
        for b in (self.btn_pred, self.btn_batch, self.btn_rand1, self.btn_randn):
            b.configure(state=st)
        self.lb.configure(state=st)
        if busy:
            self.btn_expl.configure(state="disabled")
            self.prog.configure(mode="indeterminate")
            self.prog.start(12)
        else:
            self.prog.stop()
            self.prog.configure(mode="determinate", value=0)
        self.status.configure(text=msg)
        if hasattr(self, "hdr_state"):
            self.hdr_state.configure(text="● 計算中  Processing" if busy else "● 系統就緒  Ready",
                                     style="Busy.TLabel" if busy else "Ready.TLabel")

    def on_predict(self):
        if self.cur is None:
            return
        self._set_busy(True, "判定中…（背景計算，視窗不會卡住）")
        self._ui_result("running")
        rec, tok = self.cur, self.token

        def job():
            t0 = time.perf_counter()
            p, is_af = self.model.predict(rec.x)
            return tok, rec, p, bool(is_af), time.perf_counter() - t0

        self.worker.submit("pred", job)

    def _show_pred(self, rec, p, is_af, dt):
        self._ui_result("af" if is_af else "nonaf", p, dt)
        lines = [f"ecg_id = {rec.id}"]
        if rec.label is not None:
            truth = rec.label == 1
            lines.append(f"資料庫標註 = {'AF' if truth else '非 AF'}　"
                         f"{'✔ 判定正確' if truth == is_af else '✘ 判定錯誤'}")
        if abs(p - self.thr) < 0.05:
            lines.append("⚠ 機率接近門檻，屬於邊界案例")
        self.lbl_detail.configure(text="\n".join(lines))
        self.btn_expl.configure(state="normal")

    # ================================================================ 頻段解釋
    def on_explain(self):
        if self.cur is None:
            return
        bands = FINE_BANDS if self.fine.get() else BANDS
        self._set_busy(True, f"頻段分析中…（要跑 {len(bands) + 1} 次推論）")
        rec, tok = self.cur, self.token

        def job():
            p0, _ = self.model.predict(rec.x)
            drops, pms = [], []
            for lo, hi in bands:
                pm, _ = self.model.predict(rec.x, band_mask=self.model.band_mask(lo, hi))
                drops.append(p0 - pm)
                pms.append(pm)
            freqs, psd = self._spectrum(rec.x)
            return tok, rec, p0, bands, drops, pms, (freqs, psd)

        self.worker.submit("expl", job)

    def _band_placeholder(self, msg):
        self.fig_b.clear()
        self.fig_b.text(0.5, 0.5, msg, ha="center", va="center", fontsize=13, color="#888")
        self.cv_b.draw_idle()

    @staticmethod
    def _spectrum(x):
        """12 導程平均功率頻譜（Hann 窗），回傳 (頻率 Hz, 功率)。"""
        x = np.asarray(x, dtype=np.float64)
        x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
        w = np.hanning(x.shape[1])
        P = (np.abs(np.fft.rfft(x * w, axis=1)) ** 2).mean(0) / (w ** 2).sum()
        return np.fft.rfftfreq(x.shape[1], 1.0 / FS), P

    def _plot_band(self, rec, p0, bands, drops, pms, spec):
        fig = self.fig_b
        fig.clear()
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.5)
        ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        cmap = matplotlib.colormaps["tab10"]
        top = int(np.argmax(np.abs(drops)))
        names = [f"{lo:g}–{hi:g} Hz" for lo, hi in bands]

        # 上：頻譜 + 被遮罩頻段色塊
        fr, P = spec
        k = fr > 0
        ax1.semilogy(fr[k], P[k] + 1e-12, color="#2c3e50", lw=0.8)
        for i, (lo, hi) in enumerate(bands):
            ax1.axvspan(max(lo, 0.1), hi, color=cmap(i % 10), alpha=0.22 if i != top else 0.4)
            ax1.text((max(lo, 0.1) + hi) / 2 if hi < 100 else (lo + hi) / 2, 1.0,
                     names[i], transform=ax1.get_xaxis_transform(), ha="center", va="top",
                     fontsize=8, rotation=90 if hi - lo < 4 else 0)
        ax1.set_xlim(0.1, 100)
        ax1.set_xscale("log")
        ax1.set_xlabel("頻率 (Hz)")
        ax1.set_ylabel("功率（12 導程平均）")
        ax1.set_title("輸入訊號頻譜與被遮罩的頻段", fontsize=11)
        ax1.grid(alpha=0.3, which="both")

        # 下：遮罩前後 AF 機率
        x = np.arange(len(bands))
        ax2.bar(x, pms, color=[cmap(i % 10) for i in range(len(bands))], alpha=0.85)
        ax2.axhline(p0, color="black", lw=1.4, ls="--", label=f"未遮罩 {p0:.3f}")
        ax2.axhline(self.thr, color=RED, lw=1.2, ls=":", label=f"判定門檻 {self.thr}")
        for i, (pm, d) in enumerate(zip(pms, drops)):
            flip = (pm >= self.thr) != (p0 >= self.thr)
            ax2.text(i, pm + 0.015, f"{pm:.3f}\n({-d:+.3f})" + ("\n判定翻轉" if flip else ""),
                     ha="center", va="bottom", fontsize=9,
                     color=RED if flip else "black", fontweight="bold" if i == top else "normal")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names)
        ax2.set_ylim(0, min(1.25, max(max(pms), p0, self.thr) * 1.3 + 0.1))
        ax2.set_ylabel("遮罩該頻段後的 AF 機率")
        ax2.set_title(f"ecg_id {rec.id}　遮罩前 AF 機率 {p0:.3f}　→　變化最大：{names[top]}（{-drops[top]:+.3f}）",
                      fontsize=11)
        ax2.legend(loc="upper right", fontsize=9)
        ax2.grid(axis="y", alpha=0.3)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.08)
        self.cv_b.draw_idle()
        self.nb.select(2)

    # ================================================================ 極點圖
    def _plot_poles(self):
        fig = self.fig_pol
        fig.clear()
        ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
        t = np.linspace(0, 2 * np.pi, 400)
        ax1.plot(np.cos(t), np.sin(t), "k--", lw=0.6)
        freqs = []
        sc = None
        for layer in range(12):
            rho, theta, _ = self.model.poles(layer)
            for sgn in (1, -1):           # 實係數濾波器：極點成共軛對
                sc = ax1.scatter(rho * np.cos(theta), sgn * rho * np.sin(theta), s=4,
                                 c=np.full(rho.size, layer), cmap="viridis", vmin=0, vmax=11)
            freqs.append(np.abs(theta) * FS / (2 * np.pi))
        ax1.set_aspect("equal")
        ax1.set_xlim(0.55, 1.05)          # 極點都集中在 z = 1 附近，放大來看
        ax1.set_ylim(-0.6, 0.6)
        ax1.axhline(0, color="#ccc", lw=0.5)
        ax1.axvline(0, color="#ccc", lw=0.5)
        rho_max = max(float(self.model.poles(l)[0].max()) for l in range(12))
        ax1.set_title(f"極點位置（放大到 z = 1 附近；虛線＝單位圓；最大 ρ = {rho_max:.4f} < 1）", fontsize=10)
        fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04, label="層")
        f = np.concatenate(freqs)
        ax2.hist(f, bins=80, color="#7b2cbf")
        ax2.set_xlabel("極點頻率 (Hz)")
        ax2.set_ylabel("通道數")
        n_in = int((f <= 40).sum())
        ax2.axvline(40, color="#e74c3c", ls="--", lw=1)
        ax2.set_title(f"極點頻率分布（共 {f.size} 個，中位數 {np.median(f):.1f} Hz；"
                      f"0–40 Hz 有 {n_in} 個，{100 * n_in / f.size:.1f}%）", fontsize=10)
        ax2.grid(alpha=0.3)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.1, wspace=0.3)
        self.cv_pol.draw_idle()

    # ================================================================ 串流回放
    def _update_mode_note(self):
        if self.s_mode.get() == self.MODE_REC:
            txt = ("逐點遞迴：每進來 1 個取樣點，每層只更新 270 個通道 × 2 個狀態（論文的 O(1) 串流），"
                   "AF 機率每 0.1 秒更新。正規化參數取自整段紀錄（與訓練時相同的前處理）；"
                   "第 10 秒的結果與「判定」完全一致。")
        else:
            txt = ("每秒重算：每累積 1 秒，就把目前為止的訊號（前方補零到 10 秒）整段重新判定一次。"
                   "前幾秒資料少，機率偏低是正常的；第 10 秒的結果等於完整判定。")
        self.s_note.configure(text=txt)

    def open_stream(self):
        self.nb.select(1)
        self.reset_stream()

    def reset_stream(self):
        self.s_pos = 0.0
        self.stop_stream()
        self.s_token += 1                 # 丟掉還在算的舊結果
        self.s_probs[:] = np.nan
        self.s_req_k = 0
        self.s_fed, self.s_curve = 0, []
        if self.cur is not None:
            x = self.cur.x.astype(float)
            self.streamer.reset(x.mean(1), x.std(1))
        self.s_big.configure(text="AF 機率 --", fg=UI_TEXT)
        self._setup_stream_axes()

    def _setup_stream_axes(self):
        fig = self.fig_s
        fig.clear()
        self.s_bg = None
        if self.s_style.get() == "監視器" and self.cur is not None:
            self._setup_monitor()
            return
        fig.set_facecolor("white")
        gs = fig.add_gridspec(2, 1, height_ratios=[2.4, 1], hspace=0.3)
        self.ax_s = fig.add_subplot(gs[0])
        self.ax_p = fig.add_subplot(gs[1])
        fig.subplots_adjust(left=0.06, right=0.98, top=0.96, bottom=0.08)
        ax, axp = self.ax_s, self.ax_p
        if self.cur is None:
            self.cv_s.draw_idle()
            return
        lead = LEADS.index(self.s_lead.get())
        y = self.cur.x[lead]
        ecg_paper(ax)
        lo, hi = np.percentile(y, [0.5, 99.5])
        pad = max(0.3, 0.15 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, 5)
        ax.xaxis.set_major_formatter(NullFormatter())
        ax.set_ylabel(f"導程 {self.s_lead.get()} (mV)", fontsize=9, color="#666")
        ax.set_xlabel("最近 5 秒", fontsize=9, color="#666")
        self.s_line, = ax.plot([], [], color="black", lw=1.1, animated=True)
        self.s_time = ax.text(0.995, 0.96, "", transform=ax.transAxes, ha="right", va="top",
                              fontsize=12, weight="bold", color="#2c7be5", animated=True)

        axp.set_xlim(0, 10)
        axp.set_ylim(0, 1.02)
        axp.axhline(self.thr, ls="--", color=RED, lw=1)
        axp.text(10, self.thr + 0.02, f"門檻 {self.thr}", ha="right", va="bottom", fontsize=8, color=RED)
        axp.set_xlabel("時間 (s)", fontsize=9, color="#666")
        axp.set_ylabel("AF 機率", fontsize=9, color="#666")
        axp.set_xticks(range(11))
        axp.grid(alpha=0.3)
        axp.tick_params(labelsize=8, colors="#888")
        self.s_pline, = axp.plot([], [], color="#555", lw=1.2, animated=True)
        self.s_pline_hi, = axp.plot([], [], color=RED, lw=2.2, animated=True)
        self.s_pline_lo, = axp.plot([], [], color=GREEN, lw=2.2, animated=True)
        self.s_pdots = axp.scatter([], [], s=36, zorder=3, animated=True)
        self.s_cursor = axp.axvline(0, color="#2c7be5", lw=1.4, animated=True)
        self.s_bg = None
        self.cv_s.draw()

    def _on_stream_draw(self, _e):
        self.s_bg = self.cv_s.copy_from_bbox(self.fig_s.bbox)
        self._draw_stream()

    def _draw_stream(self):
        if self.s_bg is None or self.cur is None:
            return
        if self.s_style.get() == "監視器":
            self._draw_monitor()
            return
        pos = int(self.s_pos)
        lead = LEADS.index(self.s_lead.get())
        lo = max(0, pos - 2500)
        self.s_line.set_data((np.arange(lo, pos) - lo) / FS, self.cur.x[lead, lo:pos])
        self.s_time.set_text(f"{pos / FS:4.1f} s")
        if self.s_mode.get() == self.MODE_REC:
            if self.s_curve:
                t, p = np.array(self.s_curve).T
                hi = p >= self.thr
                # 跨門檻的線段兩邊都畫，線才不會斷掉
                hi_draw = hi | np.r_[hi[1:], False]
                lo_draw = ~hi | np.r_[~hi[1:], False]
                self.s_pline_hi.set_data(t, np.where(hi_draw, p, np.nan))
                self.s_pline_lo.set_data(t, np.where(lo_draw, p, np.nan))
            else:
                self.s_pline_hi.set_data([], [])
                self.s_pline_lo.set_data([], [])
            self.s_pline.set_data([], [])
            self.s_pdots.set_offsets(np.empty((0, 2)))
        else:
            k = np.flatnonzero(~np.isnan(self.s_probs))
            xs, ps = k + 1, self.s_probs[k]
            self.s_pline.set_data(xs, ps)
            self.s_pline_hi.set_data([], [])
            self.s_pline_lo.set_data([], [])
            self.s_pdots.set_offsets(np.c_[xs, ps] if k.size else np.empty((0, 2)))
            self.s_pdots.set_facecolor([RED if p >= self.thr else GREEN for p in ps] if k.size else [])
        self.s_cursor.set_xdata([pos / FS, pos / FS])
        self.cv_s.restore_region(self.s_bg)
        for a in (self.s_line, self.s_time):
            self.ax_s.draw_artist(a)
        for a in (self.s_pline, self.s_pline_lo, self.s_pline_hi, self.s_pdots, self.s_cursor):
            self.ax_p.draw_artist(a)
        self.cv_s.blit(self.fig_s.bbox)

    # ---------------------------------------------------------- 監視器風格
    MON_BG, MON_GREEN, MON_CYAN, MON_YELLOW = "#000000", "#39ff14", "#3fe0ff", "#ffd400"
    MON_WIN = 2500                        # 掃描視窗 5 秒

    def _r_peaks(self, rec):
        """簡易 R 波偵測（只用來顯示心率，不影響 AF 判讀）。"""
        if rec.id in self._peak_cache:
            return self._peak_cache[rec.id]
        y = rec.x[1].astype(float)                       # 導程 II
        y = y - np.convolve(y, np.ones(100) / 100, mode="same")
        d = np.diff(y, prepend=y[0])
        e = np.convolve(d * d, np.ones(40) / 40, mode="same")
        thr = 0.3 * np.percentile(e, 99)
        up = np.flatnonzero((e[1:] > thr) & (e[:-1] <= thr)) + 1
        peaks, last = [], -1000
        for i in up:
            lo, hi = max(0, i - 50), min(N, i + 50)
            p = lo + int(np.argmax(np.abs(y[lo:hi])))
            if p - last > 150:                           # 0.3 秒不反應期
                peaks.append(p)
                last = p
        pk = np.array(peaks, dtype=int)
        self._peak_cache[rec.id] = pk
        return pk

    def _setup_monitor(self):
        fig = self.fig_s
        fig.set_facecolor(self.MON_BG)
        gs = fig.add_gridspec(4, 2, width_ratios=[3.3, 1], hspace=0.12, wspace=0.04,
                              left=0.015, right=0.99, top=0.97, bottom=0.04)
        sel = self.s_lead.get()
        self.mon_leads = [sel] + [l for l in ("II", "V1", "V5") if l != sel][:2]
        self.mon_axes, self.mon_cur, self.mon_old = [], [], []
        for r, name in enumerate(self.mon_leads):
            ax = fig.add_subplot(gs[r, 0])
            ax.set_facecolor(self.MON_BG)
            ax.set_axis_off()
            y = self.cur.x[LEADS.index(name)]
            lo, hi = np.percentile(y, [0.5, 99.5])
            pad = max(0.2, 0.15 * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlim(0, self.MON_WIN / FS)
            ax.text(0.003, 0.97, f"{name}    x1    25 mm/s", transform=ax.transAxes,
                    color=self.MON_GREEN, fontsize=9, va="top", family="monospace")
            ax.plot([0, 0], [lo - pad * 0.3, hi + pad * 0.3], color=self.MON_GREEN, lw=2)
            c, = ax.plot([], [], color=self.MON_GREEN, lw=1.3, animated=True)
            o, = ax.plot([], [], color=self.MON_GREEN, lw=1.3, animated=True)
            self.mon_axes.append(ax)
            self.mon_cur.append(c)
            self.mon_old.append(o)

        axp = fig.add_subplot(gs[3, 0])                  # AF 機率趨勢
        axp.set_facecolor(self.MON_BG)
        axp.set_xlim(0, 10)
        axp.set_ylim(-0.05, 1.1)
        axp.set_axis_off()
        axp.add_patch(Rectangle((0, -0.05), 10, 1.15, fill=False, ec=self.MON_CYAN, lw=1))
        axp.axhline(self.thr, ls="--", color=self.MON_YELLOW, lw=1)
        axp.text(0.003, 0.97, "AF 機率趨勢  0–10 s", transform=axp.transAxes,
                 color=self.MON_CYAN, fontsize=9, va="top")
        axp.text(9.95, self.thr + 0.03, f"門檻 {self.thr}", color=self.MON_YELLOW,
                 fontsize=8, ha="right", va="bottom")
        self.mon_pline, = axp.plot([], [], color=self.MON_CYAN, lw=2, animated=True)
        self.mon_axp = axp

        side = fig.add_subplot(gs[:, 1])                 # 右側數值
        side.set_facecolor(self.MON_BG)
        side.set_axis_off()
        side.set_xlim(0, 1)
        side.set_ylim(0, 1)
        boxes = [(0.59, 0.35, "HR  bpm", self.MON_GREEN),
                 (0.21, 0.35, "AF 機率", self.MON_CYAN),
                 (0.02, 0.17, "判讀", self.MON_YELLOW)]
        for y0, h, title, col in boxes:
            side.add_patch(Rectangle((0.03, y0), 0.94, h, fill=False, ec="#d0d0d0", lw=1.2))
            side.text(0.07, y0 + h - 0.03, title, color=col, fontsize=10, va="top", weight="bold")
        self.mon_hr = side.text(0.5, 0.75, "--", color=self.MON_GREEN, fontsize=58,
                                ha="center", va="center", weight="bold", animated=True)
        self.mon_af = side.text(0.5, 0.37, "--", color=self.MON_CYAN, fontsize=50,
                                ha="center", va="center", weight="bold", animated=True)
        self.mon_state = side.text(0.5, 0.095, "", color=self.MON_YELLOW, fontsize=18,
                                   ha="center", va="center", weight="bold", animated=True)
        self.mon_time = side.text(0.95, 0.995, "", color="#bbbbbb", fontsize=10,
                                  ha="right", va="top", animated=True)
        self.mon_side = side
        self.cv_s.draw()

    def _draw_monitor(self):
        pos = int(self.s_pos)
        W, gap = self.MON_WIN, 60
        page = (pos - 1) // W if pos > 0 else 0
        start = page * W
        cut = pos - start
        for name, c, o in zip(self.mon_leads, self.mon_cur, self.mon_old):
            y = self.cur.x[LEADS.index(name)]
            c.set_data(np.arange(cut) / FS, y[start:pos])
            if page > 0 and cut + gap < W:               # 上一頁還沒被蓋掉的部分
                i0 = start - W + cut + gap
                o.set_data((np.arange(i0, start) - (start - W)) / FS, y[i0:start])
            else:
                o.set_data([], [])

        # AF 機率
        if self.s_mode.get() == self.MODE_REC:
            tp = np.array(self.s_curve) if self.s_curve else np.empty((0, 2))
        else:
            k = np.flatnonzero(~np.isnan(self.s_probs))
            tp = np.c_[k + 1, self.s_probs[k]] if k.size else np.empty((0, 2))
        self.mon_pline.set_data(tp[:, 0], tp[:, 1]) if tp.size else self.mon_pline.set_data([], [])
        if tp.size:
            p = tp[-1, 1]
            af = p >= self.thr
            self.mon_af.set_text(f"{p:.2f}")
            self.mon_af.set_color("#ff3b3b" if af else self.MON_CYAN)
            self.mon_state.set_text("疑似 AF" if af else "非 AF")
            self.mon_state.set_color("#ff3b3b" if af else self.MON_GREEN)
        else:
            self.mon_af.set_text("--")
            self.mon_af.set_color(self.MON_CYAN)
            self.mon_state.set_text("分析中…" if pos else "")

        # 心率：最近 5 個 RR 間期平均
        pk = self._r_peaks(self.cur)
        pk = pk[pk < pos][-6:]
        self.mon_hr.set_text(f"{60 * FS / np.mean(np.diff(pk)):.0f}" if pk.size >= 2 else "--")
        self.mon_time.set_text(f"ecg_id {self.cur.id}    {pos / FS:4.1f} s")

        self.cv_s.restore_region(self.s_bg)
        for ax, c, o in zip(self.mon_axes, self.mon_cur, self.mon_old):
            ax.draw_artist(o)
            ax.draw_artist(c)
        self.mon_axp.draw_artist(self.mon_pline)
        for t in (self.mon_hr, self.mon_af, self.mon_state, self.mon_time):
            self.mon_side.draw_artist(t)
        self.cv_s.blit(self.fig_s.bbox)

    def toggle_stream(self):
        if self.cur is None:
            return
        if self.s_playing:
            self.stop_stream()
            return
        if self.s_pos >= N:
            self.reset_stream()
        self.s_playing = True
        self.btn_play.configure(text="⏸ 暫停")
        self._s_last = time.perf_counter()
        self._stream_tick()

    def stop_stream(self):
        self.s_playing = False
        if hasattr(self, "btn_play"):
            self.btn_play.configure(text="▶ 播放")
        if self.s_after is not None:
            self.after_cancel(self.s_after)
            self.s_after = None
        if self.cur is not None and self.s_pos > 0:
            self._request_stream_pred()

    def _stream_tick(self):
        if not self.s_playing:
            return
        now = time.perf_counter()
        speed = float(self.s_speed.get().rstrip("x"))
        self.s_pos = min(N, self.s_pos + (now - self._s_last) * FS * speed)
        self._s_last = now
        if self.s_mode.get() == self.MODE_REC:
            self._feed_recursive()
        else:
            self._request_stream_pred()
        self._draw_stream()
        if self.s_pos >= N:
            self.stop_stream()
            return
        self.s_after = self.after(30, self._stream_tick)

    def _feed_recursive(self):
        """把新進來的取樣點送進遞迴模型；每 50 點（0.1 秒）記一次機率。"""
        target = int(self.s_pos)
        x = self.cur.x
        p = None
        while self.s_fed < target:
            nxt = min(target, (self.s_fed // 50 + 1) * 50)
            p = self.streamer.push(x[:, self.s_fed:nxt])
            self.s_fed = nxt
            if nxt % 50 == 0 or nxt == N:
                self.s_curve.append((nxt / FS, p))
        if p is not None:
            af = p >= self.thr
            self.s_big.configure(text=f"{self.s_fed / FS:4.1f} 秒　AF 機率 {p:.2f}　{'疑似 AF' if af else '非 AF'}",
                                 fg="#c0392b" if af else "#1e8449")

    def _request_stream_pred(self):
        """每滿 1 秒送一次判定；上一次還沒算完就先不送，之後直接跳到最新的秒數。"""
        avail = int(self.s_pos // FS)
        if self.s_mode.get() == self.MODE_REC or self.s_pending or avail == 0:
            return
        if avail > self.s_req_k:
            k = avail
        elif not self.s_playing:          # 暫停或播完：把跳過的秒數補算
            miss = [j + 1 for j in range(avail) if np.isnan(self.s_probs[j])]
            if not miss:
                return
            k = miss[0]
        else:
            return
        self.s_req_k, self.s_pending = max(self.s_req_k, k), True
        n = k * FS
        x, tok = self.cur.x, self.s_token
        seg = np.zeros_like(x)
        seg[:, -n:] = x[:, :n]

        def job():
            p, _ = self.model.predict(seg)
            return tok, k, p

        self.worker.submit("stream", job)

    def _show_stream_pred(self, k, p):
        self.s_probs[k - 1] = p
        k = int(np.flatnonzero(~np.isnan(self.s_probs))[-1]) + 1   # 顯示最新一秒
        p = self.s_probs[k - 1]
        af = p >= self.thr
        self.s_big.configure(text=f"{k} 秒　AF 機率 {p:.2f}　{'疑似 AF' if af else '非 AF'}",
                             fg="#c0392b" if af else "#1e8449")
        self._draw_stream()
        if not self.s_playing:
            self._request_stream_pred()

    # ================================================================ 批次測試
    def on_batch(self):
        if not self.records:
            return
        recs = list(self.records)
        if len(recs) > 300:
            n = len(recs)
            ans = messagebox.askyesnocancel(
                "資料很多",
                f"清單共 {n} 筆，全部跑完約需 Mac {n * 0.4 / 60:.0f} 分鐘、Windows {n * 1.1 / 60:.0f} 分鐘。\n\n"
                "「是」＝全部跑\n"
                "「否」＝抽 500 筆：AF 全部收進來，其餘隨機抽非 AF（固定亂數種子，"
                "與老師 README 的 500 筆驗證方式相同）\n"
                "「取消」＝不跑")
            if ans is None:
                return
            if ans is False:
                pos = [r for r in recs if r.label == 1]
                other = [r for r in recs if r.label != 1]
                rng = random.Random(0)
                pick = pos + rng.sample(other, max(0, min(len(other), 500 - len(pos))))
                order = {id(r): i for i, r in enumerate(recs)}
                recs = sorted(pick, key=lambda r: order[id(r)])
        self._run_batch(recs)

    def _run_batch(self, recs, title=""):
        """跑一批紀錄（批次測試、隨機抽樣測試共用）。"""
        self.batch_recs = recs
        self.batch_title = title
        self.stop_stream()
        self._batch_cancel = False
        self.batch_rows = []
        self.tv.delete(*self.tv.get_children())
        self._set_batch_kpis({})
        self.batch_summary.configure(text=f"批次評估執行中 · 共 {len(recs)} 筆紀錄")
        self._plot_cm(np.zeros((2, 2), dtype=int))
        self._set_busy(True, "批次測試中…")
        self.btn_stream.configure(state="disabled")
        self.prog.stop()
        self.prog.configure(mode="determinate", maximum=len(recs), value=0)
        self.btn_cancel.configure(state="normal")
        self.nb.select(4)

        def job():
            for i, r in enumerate(recs):
                if self._batch_cancel:
                    break
                t0 = time.perf_counter()
                p, is_af = self.model.predict(r.x)
                self.q.put(("brow", (i, len(recs), r, p, bool(is_af), time.perf_counter() - t0), None))
            return True

        self.worker.submit("bdone", job)

    def on_random_test(self):
        """上台用：評審說一個數字當亂數種子，現場隨機抽 N 筆判定。"""
        if not self.records:
            return
        dlg = RandomTestDialog(self, len(self.records),
                               sum(1 for r in self.records if r.label == 1),
                               any(r.label is not None for r in self.records))
        self.wait_window(dlg)
        if not dlg.result:
            return
        n, seed, mode = dlg.result
        rng = random.Random(seed)
        recs = list(self.records)
        if mode == "half":
            pos = [r for r in recs if r.label == 1]
            neg = [r for r in recs if r.label == 0]
            k = min(n // 2, len(pos), len(neg))
            pick = rng.sample(pos, k) + rng.sample(neg, k)
        else:
            pick = rng.sample(recs, min(n, len(recs)))
        rng.shuffle(pick)                      # 打亂順序，AF 不會集中在前面
        desc = "AF、非 AF 各半" if mode == "half" else "依資料原本比例"
        self._run_batch(pick, f"隨機抽樣 {len(pick)} 筆（亂數種子 {seed}，{desc}）")

    def on_random_one(self):
        """隨機抽一筆並選取，標註仍在判定後才顯示。"""
        if not self.records or self._busy:
            return
        i = random.randrange(len(self.records))
        self.nb.select(0)
        self.lb.selection_clear(0, "end")
        self.lb.selection_set(i)
        self.lb.see(i)
        self.on_select()
        self.status.configure(text=f"隨機抽到第 {i + 1} 筆：ecg_id {self.records[i].id}，請按「判定」")

    def _cancel_batch(self):
        self._batch_cancel = True

    def _batch_add(self, i, n, r, p, is_af, dt):
        ok = None if r.label is None else (r.label == 1) == is_af
        self.batch_rows.append((r, p, is_af, dt))
        self.tv.insert("", "end", values=(r.id, "—" if r.label is None else ("AF" if r.label else "非 AF"),
                                          f"{p:.3f}", "AF" if is_af else "非 AF",
                                          "" if ok is None else ("✔ " if ok else "✘ ") + (
                                              ("TP 真陽性" if is_af else "FN 偽陰性") if r.label == 1
                                              else ("FP 偽陽性" if is_af else "TN 真陰性")), f"{dt:.2f}"),
                       tags=("wrong",) if ok is False else ())
        self.tv.yview_moveto(1)
        self.prog.configure(value=i + 1)
        self.status.configure(text=f"批次測試 {i + 1}/{n}")
        if n <= 100 or (i + 1) % 10 == 0 or i + 1 == n:
            self._update_batch_summary()

    def _update_batch_summary(self):
        rows = [(r.label, p, a) for r, p, a, _ in self.batch_rows if r.label is not None]
        if not rows:
            self._set_batch_kpis({})
            if self.batch_rows:
                n = len(self.batch_rows)
                k = sum(1 for _, _, a, _ in self.batch_rows if a)
                med = float(np.median([p for _, p, _, _ in self.batch_rows]))
                self.batch_summary.configure(
                    text=f"已測 {n} 筆外部資料 · 判為 AF {k} 筆 · AF 機率中位數 {med:.3f} · "
                         "無標註，無法計算效能指標")
            return
        y = np.array([l for l, _, _ in rows])
        p = np.array([q for _, q, _ in rows])
        pred = np.array([a for _, _, a in rows]).astype(int)
        m = confusion_metrics(y, pred)
        f2 = lambda v: "—" if np.isnan(v) else f"{v:.2f}"
        a = auroc(y, p)
        # 卡片放不受 AF 比例影響的指標；準確率只在文字列出並註明（AF 很少時準確率會偏高、易誤導）
        self._set_batch_kpis({"auroc": a, "sens": m["sens"], "spec": m["spec"], "bal": m["bal"],
                              "f1": m["f1"], "ppv": m["ppv"]})
        self.batch_summary.configure(
            text=(f"【{self.batch_title}】\n" if getattr(self, "batch_title", "") else "")
            + f"已評估 {len(rows)} 筆有標註紀錄 · AF {int((y == 1).sum())} · Non-AF {int((y == 0).sum())} · "
              f"門檻 {self.thr} · TP {m['TP']} FN {m['FN']} FP {m['FP']} TN {m['TN']} · "
              f"準確率 {m['acc'] * 100:.1f}%（受 AF 比例影響，僅供參考）")
        cm = np.array([[((y == 1) & (pred == 1)).sum(), ((y == 1) & (pred == 0)).sum()],
                       [((y == 0) & (pred == 1)).sum(), ((y == 0) & (pred == 0)).sum()]])
        self._plot_cm(cm)

    def _plot_cm(self, cm):
        """混淆矩陣：列＝資料庫標註，欄＝模型判定。"""
        fig = self.fig_cm
        fig.clear()
        ax = fig.add_subplot(111)
        rgb = np.array([[(0.80, 0.92, 0.87), (0.98, 0.86, 0.87)],
                        [(0.98, 0.86, 0.87), (0.80, 0.92, 0.87)]])
        ax.imshow(rgb, interpolation="nearest", aspect="equal")
        names = [["TP  真陽性\nTrue Positive", "FN  偽陰性\nFalse Negative"],
                 ["FP  偽陽性\nFalse Positive", "TN  真陰性\nTrue Negative"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i - 0.12, str(cm[i, j]), ha="center", va="center",
                        fontsize=23, weight="bold", color="#172334")
                ax.text(j, i + 0.26, names[i][j], ha="center", va="center",
                        fontsize=7.5, color="#334155", linespacing=1.25)
        ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["AF", "Non-AF"], fontsize=9, color="#334155")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["AF", "Non-AF"], fontsize=9, color="#334155")
        ax.set_xlabel("模型判定  ·  Predicted", fontsize=9, color="#334155", labelpad=8)
        ax.set_ylabel("資料庫標註  ·  Actual", fontsize=9, color="#334155", labelpad=8)
        ax.set_title(f"混淆矩陣  ·  Classification Threshold {self.thr:.3f}",
                     fontsize=11, weight="bold", color="#233044", pad=12)
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_color(UI_LINE)
            spine.set_linewidth(0.8)
        fig.subplots_adjust(left=0.22, right=0.98, top=0.87, bottom=0.13)
        self.cv_cm.draw_idle()

    def _batch_goto(self, _e):
        sel = self.tv.selection()
        if not sel:
            return
        eid = str(self.tv.item(sel[0], "values")[0])
        for i, r in enumerate(self.records):
            if str(r.id) == eid:
                self.lb.selection_clear(0, "end")
                self.lb.selection_set(i)
                self.lb.see(i)
                self.on_select()
                break

    def export_batch(self):
        if not self.batch_rows:
            messagebox.showinfo("匯出", "還沒有批次測試結果。")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="batch_result.csv",
                                         filetypes=[("CSV", "*.csv")])
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["ecg_id", "label_af", "af_prob", "pred_af", "correct", "seconds"])
            for r, prob, a, dt in self.batch_rows:
                w.writerow([r.id, "" if r.label is None else r.label, f"{prob:.4f}", int(a),
                            "" if r.label is None else int((r.label == 1) == a), f"{dt:.3f}"])
        messagebox.showinfo("已匯出", p)

    # ================================================================ 模型性能
    def _tab_reliability(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="模型性能 Performance")
        top = ttk.Frame(f, padding=(8, 6))
        top.pack(fill="x")
        ttk.Label(top, wraplength=900, justify="left", style="Small.TLabel",
                  text="批次測試跑完後自動更新，只用有 AF 標註的資料。括號內是 bootstrap 1000 次的 95% 信賴區間。"
                       "注意：精確度(PPV)、F1、AUPRC 會隨資料裡 AF 的比例改變，報告時要寫清楚用哪份資料。").pack(side="left")
        ttk.Button(top, text="匯出報告（PNG＋PDF＋CSV）", command=self.export_report).pack(side="right")
        self.fig_rel, self.cv_rel = self._canvas(f, (11, 7))
        self.rel_table = None
        self.fig_rel.text(0.5, 0.5, "請先在「批次測試」跑完一批有 AF 標註的資料", ha="center",
                          va="center", fontsize=13, color="#888")

    def _tab_calibration_curve(self):
        f = ttk.Frame(self.nb)
        self.nb.add(f, text="校準曲線 Calibration")
        ttk.Label(f, padding=8, wraplength=1000, justify="left", style="Small.TLabel",
                  text="機率校準曲線：將批次測試中的預測 AF 機率分成 10 個等寬區間，"
                       "比較各區間平均預測機率與實際 AF 比例；誤差棒為 95% Wilson 信賴區間。只使用有 AF 標註的資料；"
                       "此圖僅供評估，不會重新校準模型或改變判定結果。現有「模型性能」頁面與功能維持不變。"
                  ).pack(anchor="w")
        self.fig_cal, self.cv_cal = self._canvas(f, (11, 6.5))
        self.fig_cal.text(0.5, 0.5, "請先在「批次測試」跑完一批有 AF 標註的資料", ha="center",
                          va="center", fontsize=13, color="#888")

    def _plot_calibration_curve(self):
        rows = [(r.label, p) for r, p, _, _ in self.batch_rows if r.label is not None]
        fig = self.fig_cal
        fig.clear()
        if len(rows) < 10:
            fig.text(0.5, 0.5, "需要至少 10 筆有 AF 標註的批次測試資料才能繪製校準曲線",
                     ha="center", va="center", fontsize=13, color="#888")
            self.cv_cal.draw_idle()
            return

        y = np.asarray([label for label, _ in rows], dtype=int)
        p = np.asarray([prob for _, prob in rows], dtype=float)
        brier = float(np.mean((p - y) ** 2))
        bins = np.linspace(0.0, 1.0, 11)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        mean_p, observed, counts, ci_low, ci_high = [], [], [], [], []
        ece = 0.0
        z = 1.96                              # 95% Wilson score interval
        for b in range(10):
            mask = idx == b
            if mask.any():
                n_bin = int(mask.sum())
                rate = float(y[mask].mean())
                denom = 1.0 + z ** 2 / n_bin
                center = (rate + z ** 2 / (2 * n_bin)) / denom
                half = z * np.sqrt(rate * (1.0 - rate) / n_bin + z ** 2 / (4 * n_bin ** 2)) / denom
                mean_p.append(float(p[mask].mean()))
                observed.append(rate)
                counts.append(n_bin)
                ci_low.append(max(0.0, center - half))
                ci_high.append(min(1.0, center + half))
                ece += float(mask.mean()) * abs(mean_p[-1] - observed[-1])

        ax = fig.add_subplot(111)
        navy, teal, grid = "#23395B", "#0F766E", "#E5EAF0"
        ax.set_facecolor("#FBFCFE")
        ax.plot([0, 1], [0, 1], ls="--", color=navy, alpha=0.65, lw=1.5,
                label="完美校準基準")
        yerr = np.vstack([np.asarray(observed) - np.asarray(ci_low),
                          np.asarray(ci_high) - np.asarray(observed)])
        ax.errorbar(mean_p, observed, yerr=yerr, fmt="o-", color=teal, ecolor=teal,
                    elinewidth=1.25, capsize=4, capthick=1.25, lw=2.2, ms=6,
                    markerfacecolor="white", markeredgewidth=1.8, label="模型（95% Wilson CI）",
                    zorder=3)
        for x, yy, n in zip(mean_p, observed, counts):
            ax.annotate(f"n={n}", (x, yy), textcoords="offset points", xytext=(5, 7),
                        fontsize=8, color="#526174")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="平均預測 AF 機率（分箱後）",
               ylabel="實際 AF 比例（分箱後）", xticks=np.linspace(0, 1, 6),
               yticks=np.linspace(0, 1, 6))
        ax.set_title("Calibration Curve｜機率校準曲線", loc="left", pad=28,
                     fontsize=14, fontweight="bold", color=navy)
        ax.text(0, 1.025,
                f"樣本數 {len(y)}（AF {int(y.sum())}／非 AF {len(y) - int(y.sum())}）"
                f"     ECE {ece:.3f}     Brier Score {brier:.3f}（越低越好）",
                transform=ax.transAxes, fontsize=9, color="#526174", va="bottom")
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#526174", length=0)
        for spine in ax.spines.values():
            spine.set_color("#CBD5E1")
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0",
                  framealpha=0.95, fontsize=9)
        fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.13)
        self.cv_cal.draw_idle()

    def _plot_reliability(self):
        rows = [(r.label, p, dt) for r, p, _, dt in self.batch_rows if r.label is not None]
        fig = self.fig_rel
        fig.clear()
        self.rel_table = None
        if len(rows) < 10 or len({l for l, _, _ in rows}) < 2:
            fig.text(0.5, 0.5, "需要至少 10 筆、同時有 AF 與非 AF 標註的資料才能評估模型性能",
                     ha="center", va="center", fontsize=13, color="#888")
            self.cv_rel.draw_idle()
            return
        y = np.array([l for l, _, _ in rows])
        p = np.array([q for _, q, _ in rows])
        dts = np.array([d for _, _, d in rows])
        thr = self.thr

        def stats(yy, pp):
            m = confusion_metrics(yy, pp >= thr)
            return [auroc(yy, pp), auprc(yy, pp), m["sens"], m["spec"], m["bal"], m["f1"],
                    m["ppv"], m["npv"], spec_at_sens(yy, pp)[0], m["acc"]]

        names = ["AUROC", "AUPRC", "敏感度", "特異度", "平衡準確率", "F1", "精確度 PPV",
                 "陰性預測值 NPV", "特異度@敏感度0.90", "準確率（僅參考）"]
        point = stats(y, p)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(1000):
            k = rng.integers(0, len(y), len(y))
            if y[k].min() != y[k].max():
                boots.append(stats(y[k], p[k]))
        lo, hi = np.nanpercentile(np.array(boots), [2.5, 97.5], axis=0)

        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        ece, xs, ys, ns = 0.0, [], [], []
        for b in range(10):
            m = idx == b
            if m.any():
                xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(int(m.sum()))
                ece += m.mean() * abs(p[m].mean() - y[m].mean())
        cm = confusion_metrics(y, p >= thr)

        table = [(n, v, a, b) for n, v, a, b in zip(names, point, lo, hi)]
        table += [("ECE（校準誤差）", ece, np.nan, np.nan),
                  ("平均推論時間 (秒/筆)", float(dts.mean()), np.nan, np.nan),
                  ("最慢一筆 (秒)", float(dts.max()), np.nan, np.nan)]
        self.rel_table = dict(n=len(y), n_af=int((y == 1).sum()), thr=thr, cm=cm, rows=table,
                              integrity=self.integrity)

        gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.32)
        order = np.argsort(-p, kind="mergesort")
        tps = np.cumsum(y[order] == 1)
        fps = np.cumsum(y[order] == 0)

        ax = fig.add_subplot(gs[0, 0])                       # ROC
        ax.plot(np.r_[0, fps / (y == 0).sum()], np.r_[0, tps / (y == 1).sum()], color="#2c7be5", lw=2)
        ax.plot([0, 1], [0, 1], ls="--", color="#bbb")
        ax.plot(1 - cm["spec"], cm["sens"], "o", color=RED, ms=8, label=f"門檻 {thr}")
        sp90 = point[8]
        if not np.isnan(sp90):
            ax.plot(1 - sp90, 0.90, "s", color="#7b2cbf", ms=7, mfc="white", label="敏感度 0.90 時")
        ax.set(xlabel="1 − 特異度", ylabel="敏感度")
        ax.set_title(f"ROC　AUROC {point[0]:.3f}", fontsize=10)
        ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[0, 1])                       # PR
        rec = tps / (y == 1).sum()
        prec = tps / np.arange(1, len(y) + 1)
        ax.plot(np.r_[0, rec], np.r_[1, prec], color="#7b2cbf", lw=2)
        ax.axhline((y == 1).mean(), ls="--", color="#bbb", label=f"亂猜基準 {(y == 1).mean():.2f}")
        ax.plot(cm["sens"], cm["ppv"], "o", color=RED, ms=8, label=f"門檻 {thr}")
        ax.set(xlabel="敏感度（Recall）", ylabel="精確度（Precision）", ylim=(0, 1.02))
        ax.set_title(f"PR 曲線　AUPRC {point[1]:.3f}", fontsize=10)
        ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[0, 2])                       # calibration
        ax.plot([0, 1], [0, 1], ls="--", color="#bbb", label="完美校準")
        ax.plot(xs, ys, "o-", color="#e67e22", lw=2, label="模型")
        for xv, yv, nv in zip(xs, ys, ns):
            ax.annotate(str(nv), (xv, yv), textcoords="offset points", xytext=(4, -10), fontsize=7, color="#666")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="模型給的 AF 機率", ylabel="實際 AF 比例")
        ax.set_title(f"校準圖　ECE {ece:.3f}", fontsize=10)
        ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[1, 0])                       # distribution
        hb = np.linspace(0, 1, 26)
        ax.hist(p[y == 0], bins=hb, color=GREEN, alpha=0.7, label=f"非 AF（{(y == 0).sum()}）")
        ax.hist(p[y == 1], bins=hb, color=RED, alpha=0.7, label=f"AF（{(y == 1).sum()}）")
        ax.axvline(thr, ls="--", color="black", lw=1)
        ax.set_yscale("log"); ax.set(xlabel="AF 機率", ylabel="筆數（對數）")
        ax.set_title("兩類機率分布", fontsize=10); ax.legend(fontsize=8)

        ax = fig.add_subplot(gs[1, 1])                       # threshold trade-off
        ts = np.linspace(0.01, 0.99, 99)
        ax.plot(ts, [(p[y == 1] >= t).mean() for t in ts], color=RED, lw=2, label="敏感度")
        ax.plot(ts, [(p[y == 0] < t).mean() for t in ts], color=GREEN, lw=2, label="特異度")
        ax.axvline(thr, ls="--", color="black", lw=1)
        ax.set(xlabel="門檻", ylim=(0, 1.02)); ax.set_title("門檻取捨", fontsize=10)
        ax.legend(fontsize=8, loc="lower center"); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[1, 2])                       # metric table
        ax.axis("off")
        cell = []
        for n, v, a, b in table:
            vv = "—" if np.isnan(v) else f"{v:.3f}"
            ci = "" if np.isnan(a) else f"{a:.3f}–{b:.3f}"
            cell.append([n, vv, ci])
        tb = ax.table(cellText=cell, colLabels=["指標", "數值", "95% CI"], loc="center",
                      cellLoc="center", colWidths=[0.46, 0.2, 0.34])
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.12)
        ax.set_title(f"TP {cm['TP']}　FN {cm['FN']}　FP {cm['FP']}　TN {cm['TN']}", fontsize=10, pad=22)

        fig.suptitle(f"模型性能評估：{len(y)} 筆（AF {(y == 1).sum()}、非 AF {(y == 0).sum()}）　門檻 {thr}",
                     fontsize=12, y=0.995)
        fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.08)
        self.cv_rel.draw_idle()

    def export_report(self):
        if not self.rel_table:
            messagebox.showinfo("匯出報告", "請先跑完一次有 AF 標註的批次測試。")
            return
        base = filedialog.asksaveasfilename(defaultextension=".png", initialfile="reliability_report.png",
                                            filetypes=[("PNG", "*.png")])
        if not base:
            return
        self.fig_rel.savefig(base, dpi=150)
        pdf_path = os.path.splitext(base)[0] + ".pdf"
        self.fig_rel.savefig(pdf_path)
        t = self.rel_table
        csv_path = os.path.splitext(base)[0] + ".csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["資料筆數", t["n"], "AF 筆數", t["n_af"], "門檻", t["thr"]])
            w.writerow(["TP", t["cm"]["TP"], "FN", t["cm"]["FN"], "FP", t["cm"]["FP"], "TN", t["cm"]["TN"]])
            if t["integrity"]:
                w.writerow([t["integrity"]])
            w.writerow([])
            w.writerow(["指標", "數值", "95% CI 下限", "95% CI 上限"])
            for n, v, a, b in t["rows"]:
                w.writerow([n, f"{v:.4f}", "" if np.isnan(a) else f"{a:.4f}", "" if np.isnan(b) else f"{b:.4f}"])
        messagebox.showinfo("已匯出", f"{base}\n{pdf_path}\n{csv_path}")

    # ================================================================ 佇列（主執行緒）
    def _poll_queue(self):
        try:
            while True:
                tag, res, err = self.q.get_nowait()
                if err is not None:
                    if tag == "stream":
                        self.s_pending = False
                    else:
                        self._set_busy(False)
                        self.btn_cancel.configure(state="disabled")
                    messagebox.showerror("計算失敗", f"{type(err).__name__}: {err}")
                elif tag == "pred":
                    tok, rec, p, is_af, dt = res
                    self._set_busy(False, f"判定完成（{dt:.2f} 秒）")
                    if tok == self.token:
                        self._show_pred(rec, p, is_af, dt)
                elif tag == "expl":
                    tok, rec, p0, bands, drops, pms, spec = res
                    self._set_busy(False, "頻段影響分析完成")
                    self.btn_expl.configure(state="normal")
                    if tok == self.token:
                        self._plot_band(rec, p0, bands, drops, pms, spec)
                elif tag == "stream":
                    tok, k, p = res
                    self.s_pending = False
                    if tok == self.s_token:
                        self._show_stream_pred(k, p)
                elif tag == "brow":
                    self._batch_add(*res)
                elif tag == "bdone":
                    self._set_busy(False, "批次測試完成" if not self._batch_cancel else "批次測試已停止")
                    self._update_batch_summary()
                    self._plot_reliability()
                    self._plot_calibration_curve()
                    self.btn_cancel.configure(state="disabled")
                    if self.cur is not None:
                        self.btn_stream.configure(state="normal")
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)


if __name__ == "__main__":
    App().mainloop()
