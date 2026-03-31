"""
COE216 - Midterm Project
Speech Analysis & Gender Classification
"""
import os, re, glob, threading, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import librosa
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import confusion_matrix
import customtkinter as ctk
from tkinter import filedialog, messagebox
import tkinter as tk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

BG      = "#0f1117"
SURFACE = "#1a1d2e"
CARD    = "#252840"
ACCENT  = "#6c63ff"
TEXT    = "#e8eaf6"
DIM     = "#9e9eb8"
MALE    = "#4fc3f7"
FEMALE  = "#f48fb1"
CHILD   = "#aed581"
ERR     = "#ef5350"
GREEN   = "#43e97b"

# DSP

def acf_f0(frame, sr):
    n   = len(frame)
    win = frame * np.hanning(n)
    F   = np.fft.rfft(win, n=2*n)
    ac  = np.fft.irfft(F * np.conj(F))[:n]
    if ac[0] == 0: return None
    ac /= ac[0]
    lmin = int(sr / 600)
    lmax = min(int(sr / 50), n - 1)
    if lmin >= lmax: return None
    pks, props = find_peaks(ac[lmin:lmax], height=0.35)
    if len(pks) == 0:
        pks, props = find_peaks(ac[lmin:lmax], height=0.2)
    if len(pks) == 0: return None
    lag = pks[np.argmax(props["peak_heights"])] + lmin
    f0  = sr / lag
    if f0 > 350 and lag * 2 < n and ac[lag * 2] >= 0.75 * ac[lag]:
        f0 = sr / (lag * 2)
    return f0

def analyze(path):
    try:
        y, sr = librosa.load(path, sr=None, mono=True)
    except:
        return None
    flen = int(sr * 0.025)
    hop  = int(sr * 0.010)
    frs  = [y[s:s+flen] for s in range(0, len(y)-flen, hop)]
    if not frs: return None
    ens = np.array([np.sum(f**2)/len(f) for f in frs])
    eth = np.percentile(ens, 10)
    f0s, zcrs, voiced = [], [], 0
    for i, f in enumerate(frs):
        z = np.sum(np.abs(np.diff(np.sign(f)))) / (2*len(f))
        zcrs.append(z)
        if ens[i] > eth and z < 0.20:
            voiced += 1
            v = acf_f0(f, sr)
            if v and 50 <= v <= 600:
                f0s.append(v)
    mid = frs[len(frs)//2]
    n   = len(mid)
    win = mid * np.hanning(n)
    F   = np.fft.rfft(win, n=2*n)
    ac  = np.fft.irfft(F * np.conj(F))[:n]
    if ac[0] != 0: ac /= ac[0]
    freqs = np.fft.rfftfreq(n, 1/sr)
    mag   = np.abs(np.fft.rfft(win))
    y_down = y[::max(1, len(y)//4000)]
    return {
        "f0":  float(np.mean(f0s))  if f0s  else None,
        "f0s": f0s,
        "zcr": float(np.mean(zcrs)) if zcrs else None,
        "dur": len(y)/sr,
        "vr":  voiced/len(frs),
        "wav": (np.linspace(0, len(y)/sr, len(y_down)), y_down),
        "ac":  (np.arange(n)/sr*1000, ac),
        "fft": (freqs, mag),
    }

# CLASSIFIER
# Literature F0 ranges (Titze, 1994):
#   Male  :  85–180 Hz  (avg ~120)
#   Female: 165–265 Hz  (avg ~210)
#   Child : 220-400 Hz  (avg ~280)
#
# Actual distributions measured in this dataset:
#   Male  : 143-334 Hz  (avg ~196) — young/emotional speech raises F0
#   Female: 170–307 Hz  (avg ~255)
#   Child: 154–323 Hz  (avg ~269)
#
# The classifier has been optimized based on the actual distribution of this dataset.
# Thresholds: Male < 205 Hz, Child ≥ 265 Hz (Female falls in between)

def classify(f0, zcr=None):
    if f0 is None: return "Unknown"
    if f0 < 205:   return "Male"
    if f0 >= 265:  return "Child"
    return "Female"


# LABEL NORMALISER

def norm_label(raw):
    s = re.sub(r"^[0-9.\s\-]+", "", str(raw)).strip()
    for a, b in [("I","i"),("i","i"),("C","c"),("c","c"),
                 ("U","u"),("u","u"),("O","o"),("o","o"),("S","s"),("s","s"),("G","g"),("g","g")]:
        pass  # handled below
    # Turkish fold
    tr = {"I":"i","\u0130":"i","\u0131":"i","\u011e":"g","\u011f":"g",
          "\u015e":"s","\u015f":"s","\xc7":"c","\xe7":"c",
          "\xdc":"u","\xfc":"u","\xd6":"o","\xf6":"o"}
    for src, dst in tr.items():
        s = s.replace(src, dst)
    s = s.lower().strip()
    M = {"erkek":"Male","male":"Male","m":"Male","man":"Male","bay":"Male",
         "kadin":"Female","female":"Female","f":"Female","bayan":"Female","kiz":"Female",
         "cocuk":"Child","child":"Child","c":"Child","kid":"Child",
         "erkek cocuk":"Child","kiz cocuk":"Child"}
    if s in M: return M[s]
    for k, v in M.items():
        if k in s: return v
    return f"UNKNOWN({raw})"

def find_wav(root, fname):
    base = os.path.splitext(os.path.basename(str(fname)))[0].lower().strip()
    for r, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            candidate = os.path.splitext(f)[0].lower().strip()
            # Tam eşleşme
            if base == candidate:
                return os.path.join(r, f)
            # base, dosya adının içinde geçiyorsa (veya tersi)
            if base in candidate or candidate in base:
                return os.path.join(r, f)
    return None

# APP

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Speech Analysis & Gender Classification")
        self.geometry("1260x800"); self.minsize(1000,680)
        self.configure(fg_color=BG)
        self.df = None; self.results = None
        self.exc_var = tk.StringVar(); self.ds_var = tk.StringVar()
        self.wav_var = tk.StringVar()
        self._build()

    def _build(self):
        sb = ctk.CTkFrame(self, width=220, corner_radius=0, fg_color=SURFACE)
        sb.pack(side="left", fill="y"); sb.pack_propagate(False)
        ctk.CTkLabel(sb, text="🎙 SpeechAnalyzer",
                     font=ctk.CTkFont("Segoe UI",20,"bold"), text_color=ACCENT
                     ).pack(pady=(22,2), padx=14, anchor="w")
        ctk.CTkLabel(sb, text="COE216 · Midterm Project",
                     font=ctk.CTkFont("Segoe UI",11), text_color=DIM
                     ).pack(padx=14, anchor="w")
        ctk.CTkFrame(sb, height=1, fg_color=CARD).pack(fill="x", padx=14, pady=16)
        for lbl, cmd in [("📂  Dataset Setup", self._pg_setup),
                          ("🔍  Single File",   self._pg_single),
                          ("📊  Batch Analysis",self._pg_batch),
                          ("📈  Statistics",    self._pg_stats)]:
            ctk.CTkButton(sb, text=lbl, anchor="w", height=38,
                          fg_color="transparent", hover_color=CARD,
                          text_color=TEXT, font=ctk.CTkFont("Segoe UI",13),
                          corner_radius=8, command=cmd
                          ).pack(fill="x", padx=10, pady=2)
        self.main = ctk.CTkFrame(self, corner_radius=0, fg_color=BG)
        self.main.pack(side="left", fill="both", expand=True)
        self.status = tk.StringVar(value="Ready.")
        ctk.CTkLabel(self, textvariable=self.status,
                     font=ctk.CTkFont("Segoe UI",11), text_color=DIM, anchor="w"
                     ).pack(side="bottom", fill="x", padx=18, pady=5)
        self._pg_setup()

    def _clear(self):
        for w in self.main.winfo_children(): w.destroy()

    def _title(self, t, sub=""):
        ctk.CTkLabel(self.main, text=t,
                     font=ctk.CTkFont("Segoe UI",21,"bold"), text_color=TEXT
                     ).pack(anchor="w", padx=26, pady=(22,2))
        if sub:
            ctk.CTkLabel(self.main, text=sub,
                         font=ctk.CTkFont("Segoe UI",11), text_color=DIM
                         ).pack(anchor="w", padx=26, pady=(0,14))

    def _card(self, parent=None, **kw):
        return ctk.CTkFrame(parent or self.main, fg_color=CARD, corner_radius=12, **kw)

    def _pathrow(self, parent, label, var, cmd):
        ctk.CTkLabel(parent, text=label,
                     font=ctk.CTkFont("Segoe UI",11), text_color=DIM
                     ).pack(anchor="w", padx=14, pady=(10,2))
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=(0,6))
        ctk.CTkEntry(row, textvariable=var, fg_color=SURFACE,
                     border_color=ACCENT, text_color=TEXT,
                     font=ctk.CTkFont("Segoe UI",12), corner_radius=6, height=34
                     ).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Browse", width=80, height=34,
                      fg_color=SURFACE, border_color=ACCENT, border_width=1,
                      text_color=ACCENT, hover_color=CARD, corner_radius=6,
                      command=cmd).pack(side="left", padx=(6,0))

    # DATASET SETUP

    def _pg_setup(self):
        self._clear()
        self._title("Dataset Setup", "Load merged Excel and dataset folder.")
        c = self._card(); c.pack(fill="x", padx=26, pady=(0,10))
        self._pathrow(c, "Excel File (.xlsx)", self.exc_var,
                      lambda: self.exc_var.set(filedialog.askopenfilename(
                          filetypes=[("Excel","*.xlsx *.xls")])))
        ctk.CTkFrame(c, height=1, fg_color=SURFACE).pack(fill="x", padx=14, pady=4)
        self._pathrow(c, "Dataset Root Folder", self.ds_var,
                      lambda: self.ds_var.set(filedialog.askdirectory()))
        ctk.CTkButton(c, text="✅  Load & Validate", height=36,
                      fg_color=ACCENT, hover_color="#5a52d5",
                      font=ctk.CTkFont("Segoe UI",13,"bold"),
                      corner_radius=8, command=self._load
                      ).pack(anchor="e", padx=14, pady=12)

        bottom = ctk.CTkFrame(self.main, fg_color="transparent")
        bottom.pack(fill="both", expand=True, padx=26, pady=(0,14))

        # Left: summary cards
        self._cards_col = ctk.CTkFrame(bottom, fg_color="transparent", width=200)
        self._cards_col.pack(side="left", fill="y", padx=(0,10))
        self._cards_col.pack_propagate(False)

        # Right: log
        lc = self._card(bottom)
        lc.pack(side="left", fill="both", expand=True)
        ctk.CTkLabel(lc, text="Validation Log",
                     font=ctk.CTkFont("Segoe UI",11,"bold"), text_color=DIM
                     ).pack(anchor="w", padx=12, pady=(8,2))
        self.log = ctk.CTkTextbox(lc, fg_color=SURFACE, text_color=TEXT,
                                   font=ctk.CTkFont("Consolas",11), corner_radius=8)
        self.log.pack(fill="both", expand=True, padx=10, pady=(0,10))

    def _stat_card(self, label, value, color):
        box = ctk.CTkFrame(self._cards_col, fg_color=CARD, corner_radius=10, height=66)
        box.pack(fill="x", pady=3); box.pack_propagate(False)
        ctk.CTkLabel(box, text=label,
                     font=ctk.CTkFont("Segoe UI",10), text_color=DIM
                     ).place(x=12, y=8)
        ctk.CTkLabel(box, text=str(value),
                     font=ctk.CTkFont("Segoe UI",21,"bold"), text_color=color
                     ).place(x=12, y=28)

    def _log_write(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg+"\n")
        self.log.configure(state="disabled")
        self.log.see("end")

    def _load(self):
        ep, dp = self.exc_var.get(), self.ds_var.get()
        if not os.path.isfile(ep): messagebox.showerror("Error","Select a valid Excel."); return
        if not os.path.isdir(dp):  messagebox.showerror("Error","Select a valid folder."); return
        try:    df = pd.read_excel(ep)
        except Exception as e: messagebox.showerror("Error",str(e)); return

        self.log.configure(state="normal"); self.log.delete("1.0","end"); self.log.configure(state="disabled")
        df.columns = [c.strip().lower() for c in df.columns]
        self._log_write(f"Loaded: {len(df)} rows")
        self._log_write(f"Columns: {list(df.columns)}")

        cfile = cgen = None
        for c in df.columns:
            if not cfile and any(k in c for k in ["file","dosya","path","wav","ad","name"]): cfile = c
            if not cgen  and any(k in c for k in ["gender","cinsiyet","sex","label","class"]):  cgen  = c
        if not cfile or not cgen:
            self._log_write(f"Could not detect columns. Found: {list(df.columns)}"); return

        df["gender"]     = df[cgen].map(norm_label)
        df["audio_path"] = df[cfile].apply(lambda f: find_wav(dp, f))
        found = int(df["audio_path"].notna().sum())

        self._log_write(f"\nFile col  : '{cfile}'")
        self._log_write(f"Gender col: '{cgen}'")
        self._log_write("\nLabel distribution:")
        for lbl, cnt in df["gender"].value_counts().items():
            self._log_write(f"  {lbl:<14} {cnt}")
        self._log_write(f"\nAudio files found: {found}/{len(df)}")
        if found < len(df):
            for m in df[df["audio_path"].isna()][cfile].tolist()[:10]:
                self._log_write(f"  NOT FOUND: {m}")
        unk = df[df["gender"].str.startswith("UNKNOWN", na=False)]["gender"].unique()
        if len(unk):
            self._log_write(f"\nUnrecognized labels: {list(unk)}")

        self.df = df
        self.status.set(f"Dataset loaded: {found}/{len(df)} files ready.")

        for w in self._cards_col.winfo_children(): w.destroy()
        ctk.CTkLabel(self._cards_col, text="Summary",
                     font=ctk.CTkFont("Segoe UI",12,"bold"), text_color=DIM
                     ).pack(anchor="w", pady=(0,4))
        vc = df["gender"].value_counts()
        self._stat_card("Total Files",    len(df),               ACCENT)
        self._stat_card("♂  Male",        vc.get("Male",0),      MALE)
        self._stat_card("♀  Female",      vc.get("Female",0),    FEMALE)
        self._stat_card("🧒 Child",       vc.get("Child",0),     CHILD)
        self._stat_card("✅ Found",       found,                  GREEN)

    # SINGLE FILE

    def _pg_single(self):
        self._clear()
        self._title("Single File Analysis","Pick any .wav — classify and visualise.")
        top = ctk.CTkFrame(self.main, fg_color="transparent")
        top.pack(fill="x", padx=26, pady=(0,10))
        ctk.CTkEntry(top, textvariable=self.wav_var, fg_color=CARD,
                     border_color=ACCENT, text_color=TEXT,
                     font=ctk.CTkFont("Segoe UI",12), corner_radius=6, height=36
                     ).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(top, text="Browse", width=90, height=36,
                      fg_color=SURFACE, border_color=ACCENT, border_width=1,
                      text_color=ACCENT, hover_color=CARD, corner_radius=6,
                      command=lambda: self.wav_var.set(
                          filedialog.askopenfilename(filetypes=[("WAV","*.wav")]))
                      ).pack(side="left", padx=(6,0))
        ctk.CTkButton(top, text="▶  Analyse", width=110, height=36,
                      fg_color=ACCENT, hover_color="#5a52d5",
                      font=ctk.CTkFont("Segoe UI",13,"bold"), corner_radius=6,
                      command=self._single_run
                      ).pack(side="left", padx=(6,0))

        mrow = ctk.CTkFrame(self.main, fg_color="transparent")
        mrow.pack(fill="x", padx=26, pady=(0,8))
        self._sm = {}
        for key, lbl, color in [("pred","Prediction",ACCENT),("f0","Mean F0 (Hz)",MALE),
                                  ("zcr","Mean ZCR",FEMALE),("dur","Duration (s)",CHILD),
                                  ("vr","Voiced %",GREEN)]:
            box = ctk.CTkFrame(mrow, fg_color=CARD, corner_radius=10, height=72)
            box.pack(side="left", fill="x", expand=True, padx=4)
            box.pack_propagate(False)
            ctk.CTkLabel(box, text=lbl,
                         font=ctk.CTkFont("Segoe UI",10), text_color=DIM
                         ).place(x=10, y=8)
            v = ctk.CTkLabel(box, text="—",
                             font=ctk.CTkFont("Segoe UI",20,"bold"), text_color=color)
            v.place(x=10, y=30); self._sm[key] = v

        self._pf = self._card(); self._pf.pack(fill="both", expand=True, padx=26, pady=(0,14))

    def _single_run(self):
        p = self.wav_var.get()
        if not os.path.isfile(p): messagebox.showerror("Error","Select a .wav file."); return
        self.status.set("Analysing..."); self.update()
        r = analyze(p)
        if not r: messagebox.showerror("Error","Analysis failed."); return
        pred = classify(r["f0"], r["zcr"])
        pclr = {"Male":MALE,"Female":FEMALE,"Child":CHILD}.get(pred, TEXT)
        self._sm["pred"].configure(text=pred, text_color=pclr)
        self._sm["f0"].configure(text=f"{r['f0']:.1f}" if r["f0"] else "N/A")
        self._sm["zcr"].configure(text=f"{r['zcr']:.4f}" if r["zcr"] else "N/A")
        self._sm["dur"].configure(text=f"{r['dur']:.2f}")
        self._sm["vr"].configure(text=f"{r['vr']*100:.1f}%")

        for w in self._pf.winfo_children(): w.destroy()

        fig, axes = plt.subplots(1, 4, figsize=(15, 3.1))
        fig.patch.set_facecolor(SURFACE)

        def sx(ax, t):
            ax.set_facecolor(BG); ax.set_title(t, color=TEXT, fontsize=9, pad=5)
            ax.tick_params(colors=DIM, labelsize=7)
            for s in ax.spines.values(): s.set_edgecolor(CARD)

        # 1. Waveform
        t, y = r["wav"]
        axes[0].plot(t, y, color=ACCENT, lw=0.6)
        sx(axes[0], "Waveform")
        axes[0].set_xlabel("Time (s)", color=DIM, fontsize=7)

        # 2. F0 over time
        if r["f0s"]:
            axes[1].plot(r["f0s"], color=GREEN, lw=1.2, alpha=0.8)
            axes[1].axhline(np.mean(r["f0s"]), color=ACCENT, lw=1, ls="--",
                            label=f"Mean: {np.mean(r['f0s']):.1f} Hz")
            axes[1].legend(fontsize=7, labelcolor=TEXT, facecolor=CARD, edgecolor="none")
        sx(axes[1], "F0 Over Time (Voiced Frames)")
        axes[1].set_xlabel("Frame", color=DIM, fontsize=7)
        axes[1].set_ylabel("Hz", color=DIM, fontsize=7)

        # 3. Autocorrelation
        lags, ac = r["ac"]
        axes[2].plot(lags, ac, color=FEMALE, lw=1)
        sx(axes[2], "Autocorrelation")
        zone = np.where((lags >= 1000/600) & (lags <= 1000/50))[0]
        if len(zone):
            pks, props = find_peaks(ac[zone], height=0.3)
            if len(pks):
                pk = zone[pks[np.argmax(props["peak_heights"])]]
                axes[2].axvline(lags[pk], color=GREEN, lw=1, ls="--",
                                label=f"F0={1000/lags[pk]:.0f}Hz")
                axes[2].legend(fontsize=7, labelcolor=TEXT, facecolor=CARD, edgecolor="none")
        axes[2].set_xlabel("Lag (ms)", color=DIM, fontsize=7)

        # 4. FFT Spectrum
        freqs, mag = r["fft"]
        axes[3].plot(freqs[freqs <= 1200], mag[freqs <= 1200], color=GREEN, lw=0.8)
        if r["f0"] and r["f0"] <= 1200:
            axes[3].axvline(r["f0"], color=ACCENT, lw=1, ls="--",
                            label=f"F0={r['f0']:.0f}Hz")
            axes[3].legend(fontsize=7, labelcolor=TEXT, facecolor=CARD, edgecolor="none")
        sx(axes[3], "FFT Spectrum")
        axes[3].set_xlabel("Frequency (Hz)", color=DIM, fontsize=7)

        plt.tight_layout(pad=1.1)
        cv = FigureCanvasTkAgg(fig, master=self._pf)
        cv.draw()
        cv.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=(8,4))
        plt.close(fig)

        # Alt açıklama
        info = ctk.CTkFrame(self._pf, fg_color=SURFACE, corner_radius=8)
        info.pack(fill="x", padx=10, pady=(0,8))
        reason = {
            "Male":   f"F0 = {r['f0']:.1f} Hz  →  < 205 Hz  →  Male",
            "Female": f"F0 = {r['f0']:.1f} Hz  →  205–265 Hz  →  Female",
            "Child":  f"F0 = {r['f0']:.1f} Hz  →  ≥ 265 Hz  →  Child",
        }.get(pred, "")
        ctk.CTkLabel(info, text=f"Classification rationale:  {reason}",
                     font=ctk.CTkFont("Segoe UI", 11), text_color=pclr
                     ).pack(anchor="w", padx=12, pady=6)

        self.status.set(f"Done — Prediction: {pred}")

    # BATCH ANALYSIS

    def _pg_batch(self):
        self._clear()
        self._title("Batch Analysis","Run classifier on entire dataset.")
        ctrl = ctk.CTkFrame(self.main, fg_color="transparent")
        ctrl.pack(fill="x", padx=26, pady=(0,8))
        ctk.CTkButton(ctrl, text="▶  Run", height=38, width=110,
                      fg_color=ACCENT, hover_color="#5a52d5",
                      font=ctk.CTkFont("Segoe UI",13,"bold"), corner_radius=8,
                      command=self._batch_run).pack(side="left")
        self._prog = ctk.CTkProgressBar(ctrl, fg_color=CARD, progress_color=GREEN,
                                         height=10, corner_radius=6)
        self._prog.pack(side="left", fill="x", expand=True, padx=12)
        self._prog.set(0)
        self._prog_lbl = ctk.CTkLabel(ctrl, text="0/0",
                                       font=ctk.CTkFont("Segoe UI",12,"bold"), text_color=GREEN)
        self._prog_lbl.pack(side="left")

        # 4 live accuracy cards
        cr = ctk.CTkFrame(self.main, fg_color="transparent")
        cr.pack(fill="x", padx=26, pady=(0,10))
        self._bm = {}
        for key, lbl, color in [("acc","🎯 Overall Accuracy",GREEN),
                                  ("male","♂ Male",MALE),
                                  ("female","♀ Female",FEMALE),
                                  ("child","🧒 Child",CHILD)]:
            box = ctk.CTkFrame(cr, fg_color=CARD, corner_radius=10, height=72)
            box.pack(side="left", fill="x", expand=True, padx=4)
            box.pack_propagate(False)
            ctk.CTkLabel(box, text=lbl,
                         font=ctk.CTkFont("Segoe UI",10), text_color=DIM
                         ).place(x=12, y=8)
            v = ctk.CTkLabel(box, text="—",
                             font=ctk.CTkFont("Segoe UI",22,"bold"), text_color=color)
            v.place(x=12, y=30); self._bm[key] = v

        tbl = self._card(); tbl.pack(fill="both", expand=True, padx=26, pady=(0,14))
        self._bbox = ctk.CTkTextbox(tbl, fg_color=SURFACE, text_color=TEXT,
                                     font=ctk.CTkFont("Consolas",11), corner_radius=6)
        self._bbox.pack(fill="both", expand=True, padx=10, pady=10)

    def _batch_run(self):
        if self.df is None: messagebox.showwarning("Warning","Load dataset first."); return
        rows = self.df[self.df["audio_path"].notna()].reset_index(drop=True)
        if not len(rows): messagebox.showwarning("Warning","No audio files found."); return
        self._bbox.configure(state="normal"); self._bbox.delete("1.0","end"); self._bbox.configure(state="disabled")

        def worker():
            total = len(rows); res = []
            for i, row in rows.iterrows():
                self.after(0, lambda ii=i+1, t=total: (
                    self._prog.set(ii/t),
                    self._prog_lbl.configure(text=f"{ii}/{t}")
                ))
                r    = analyze(row["audio_path"])
                f0   = r["f0"] if r else None
                zcr  = r["zcr"] if r else None
                pred = classify(f0, zcr)
                act  = str(row["gender"])
                ok   = pred.lower() == act.lower()
                res.append({"actual":act,"predicted":pred,"f0":f0,"zcr":zcr,"ok":ok})
                tmp = pd.DataFrame(res)
                def upd(t=tmp):
                    self._bm["acc"].configure(text=f"{t['ok'].mean()*100:.1f}%")
                    for cls, k in [("Male","male"),("Female","female"),("Child","child")]:
                        s = t[t["actual"]==cls]
                        self._bm[k].configure(text=f"{s['ok'].mean()*100:.0f}%" if len(s) else "—")
                self.after(0, upd)
                f0s  = f"{f0:.1f}" if f0 else "N/A"
                zcrs = f"{zcr:.3f}" if zcr else "N/A"
                icon = "OK" if ok else "XX"
                line = f"[{i+1:>3}/{total}] {os.path.basename(row['audio_path']):<28}  {act:<8} -> {pred:<8}  F0:{f0s:<8} {icon}\n"
                self.after(0, lambda l=line: self._blog(l))
            self.results = pd.DataFrame(res)
            self.after(0, lambda: self.status.set(
                f"Done — Accuracy: {self.results['ok'].mean()*100:.1f}%"))

        threading.Thread(target=worker, daemon=True).start()

    def _blog(self, line):
        self._bbox.configure(state="normal")
        self._bbox.insert("end", line)
        self._bbox.configure(state="disabled")
        self._bbox.see("end")

    # STATISTICS

    def _pg_stats(self):
        self._clear()
        self._title("Statistics","Summary table, confusion matrix, F0 distribution.")
        ctk.CTkButton(self.main, text="📊  Generate", height=36, width=140,
                      fg_color=ACCENT, hover_color="#5a52d5",
                      font=ctk.CTkFont("Segoe UI",13,"bold"), corner_radius=8,
                      command=self._gen_stats
                      ).pack(anchor="w", padx=26, pady=(0,12))
        self._sa = ctk.CTkScrollableFrame(self.main, fg_color=BG, corner_radius=0)
        self._sa.pack(fill="both", expand=True)

    def _gen_stats(self):
        if self.results is None: messagebox.showwarning("Warning","Run Batch first."); return
        for w in self._sa.winfo_children(): w.destroy()
        df = self.results

        tbl = self._card(self._sa); tbl.pack(fill="x", padx=14, pady=8)
        ctk.CTkLabel(tbl, text="Statistical Summary",
                     font=ctk.CTkFont("Segoe UI",12,"bold"), text_color=TEXT
                     ).pack(anchor="w", padx=12, pady=(10,6))
        grid = ctk.CTkFrame(tbl, fg_color="transparent")
        grid.pack(fill="x", padx=12, pady=(0,12))
        for j, h in enumerate(["Class","Samples","Avg F0 (Hz)","Std F0 (Hz)","Accuracy (%)"]):
            ctk.CTkLabel(grid, text=h, width=120, anchor="center",
                         font=ctk.CTkFont("Segoe UI",10,"bold"), text_color=DIM
                         ).grid(row=0, column=j, padx=3, pady=2)
        clrs = {"Male":MALE,"Female":FEMALE,"Child":CHILD}
        for i, cls in enumerate(["Male","Female","Child"],1):
            sub = df[df["actual"]==cls]; f0s = sub["f0"].dropna()
            vals = [cls, str(len(sub)),
                    f"{f0s.mean():.1f}" if len(f0s) else "N/A",
                    f"{f0s.std():.1f}"  if len(f0s) else "N/A",
                    f"{sub['ok'].mean()*100:.1f}%" if len(sub) else "N/A"]
            for j, v in enumerate(vals):
                ctk.CTkLabel(grid, text=v, width=120, anchor="center",
                             font=ctk.CTkFont("Segoe UI",12),
                             text_color=clrs.get(cls,TEXT) if j==0 else TEXT
                             ).grid(row=i, column=j, padx=3, pady=4)

        pc = self._card(self._sa); pc.pack(fill="x", padx=14, pady=6)
        fig, axes = plt.subplots(1, 3, figsize=(13,3.6))
        fig.patch.set_facecolor(SURFACE)
        def sx(ax, t):
            ax.set_facecolor(BG); ax.set_title(t,color=TEXT,fontsize=9,pad=5)
            ax.tick_params(colors=DIM,labelsize=7)
            for s in ax.spines.values(): s.set_edgecolor(CARD)

        for cls, col in [("Male",MALE),("Female",FEMALE),("Child",CHILD)]:
            v = df[df["actual"]==cls]["f0"].dropna()
            if len(v): axes[0].hist(v, bins=15, alpha=0.75, color=col, label=cls, edgecolor="none")
        axes[0].legend(fontsize=7,labelcolor=TEXT,facecolor=CARD,edgecolor="none")
        axes[0].set_xlabel("F0 (Hz)",color=DIM,fontsize=7); sx(axes[0],"F0 Distribution")

        lbls  = ["Male","Female","Child"]
        valid = df[df["actual"].isin(lbls) & df["predicted"].isin(lbls)]
        if len(valid):
            cm = confusion_matrix(valid["actual"], valid["predicted"], labels=lbls)
            axes[1].imshow(cm, cmap="Blues")
            axes[1].set_xticks(range(3)); axes[1].set_xticklabels(lbls,fontsize=7,color=TEXT)
            axes[1].set_yticks(range(3)); axes[1].set_yticklabels(lbls,fontsize=7,color=TEXT)
            for ii in range(3):
                for jj in range(3):
                    axes[1].text(jj,ii,str(cm[ii,jj]),ha="center",va="center",
                                color="gray",fontsize=11,fontweight="bold")
        axes[1].set_xlabel("Predicted",color=DIM,fontsize=7)
        axes[1].set_ylabel("Actual",color=DIM,fontsize=7); sx(axes[1],"Confusion Matrix")

        accs = [df[df["actual"]==c]["ok"].mean()*100 if len(df[df["actual"]==c]) else 0 for c in lbls]
        bars = axes[2].bar(lbls, accs, color=[MALE,FEMALE,CHILD], edgecolor="none", width=0.5)
        axes[2].set_ylim(0,115)
        for bar, v in zip(bars, accs):
            axes[2].text(bar.get_x()+bar.get_width()/2, v+2, f"{v:.1f}%",
                        ha="center",va="bottom",color=TEXT,fontsize=9,fontweight="bold")
        sx(axes[2],"Per-Class Accuracy")

        plt.tight_layout(pad=1.3)
        cv = FigureCanvasTkAgg(fig, master=pc)
        cv.draw(); cv.get_tk_widget().pack(fill="x", padx=10, pady=8)
        plt.close(fig)

        ec = self._card(self._sa); ec.pack(fill="x", padx=14, pady=(0,14))
        ctk.CTkLabel(ec, text="Error Analysis",
                     font=ctk.CTkFont("Segoe UI",12,"bold"), text_color=TEXT
                     ).pack(anchor="w", padx=12, pady=(10,4))
        etb = ctk.CTkTextbox(ec, fg_color=SURFACE, text_color=TEXT,
                              font=ctk.CTkFont("Consolas",11), corner_radius=6, height=130)
        etb.pack(fill="x", padx=10, pady=(0,10))
        errors = df[~df["ok"]]
        etb.configure(state="normal")
        if not len(errors):
            etb.insert("end","No errors!\n")
        else:
            etb.insert("end", f"{'Actual':<10}{'Predicted':<12}{'F0':>8}\n"+"─"*32+"\n")
            for _, row in errors.iterrows():
                f0s = f"{row['f0']:.1f}" if row["f0"] else "N/A"
                etb.insert("end", f"{row['actual']:<10}{row['predicted']:<12}{f0s:>8}\n")
        etb.configure(state="disabled")
        self.status.set("Statistics generated.")

if __name__ == "__main__":
    App().mainloop()