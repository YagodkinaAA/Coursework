"""Альтернативный метод спектрального анализа ВСР: периодограмма Ломба — Скаргла.

Метод Уэлча (hrv_analysis.py) требует равномерного ряда, поэтому NN-интервалы
предварительно интерполируются кубическим сплайном с частотой 4 Гц.
Периодограмма Ломба — Скаргла оценивает спектр непосредственно по
неравномерному ряду NN-интервалов, без интерполяции; пропуски на месте
исключенных артефактов не заполняются искусственными значениями.

Скрипт рассчитывает мощности VLF, LF, HF и отношение LF/HF обоими методами
для всей записи и для 5-минутных фрагментов и сравнивает результаты.

Метод Уэлча здесь повторяет настройки hrv_analysis.py: окно 256 с. Для
5-минутного фрагмента (300 с) это одно окно, поэтому последние ~44 с фрагмента
в оценку Уэлча не попадают, а края дополнительно ослабляются окном Хэннинга.
Периодограмма Ломба — Скаргла использует весь фрагмент с одинаковым весом.

Запуск (из папки analysis):
    python lomb_scargle.py [results/rr_intervals.csv] [results]
"""
import sys, os, json
import numpy as np
from scipy import signal, interpolate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

RR_CSV = sys.argv[1] if len(sys.argv) > 1 else "results/rr_intervals.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"
os.makedirs(OUT, exist_ok=True)

BANDS = {"VLF": (0.0033, 0.04), "LF": (0.04, 0.15), "HF": (0.15, 0.40)}
F_MAX = 0.5      # верхняя граница анализа, Гц (ниже частоты Найквиста ~0,54 Гц при ЧСС 65 уд/мин)
SEG_LEN = 300.0  # длительность фрагмента, с

# ---------- исходные данные: только нормальные (NN) интервалы ----------
d = np.genfromtxt(RR_CSV, delimiter=",", names=True)
ok = d["valid"] == 1
t_nn, nn = d["t_s"][ok], d["RR_ms"][ok]


def band_powers(f, p):
    res = {}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        res[name] = float(np.trapezoid(p[m], f[m]))
    res["TP"] = res["VLF"] + res["LF"] + res["HF"]
    res["LFHF"] = res["LF"] / res["HF"]
    res["LFnu"] = 100 * res["LF"] / (res["LF"] + res["HF"])
    res["HFnu"] = 100 * res["HF"] / (res["LF"] + res["HF"])
    mlf = (f >= 0.04) & (f < 0.15)
    mhf = (f >= 0.15) & (f < 0.40)
    res["peakLF"] = float(f[mlf][np.argmax(p[mlf])])
    res["peakHF"] = float(f[mhf][np.argmax(p[mhf])])
    return res


def psd_lomb(t, x, df=0.0005):
    """Периодограмма Ломба — Скаргла в мс²/Гц.

    Ряд центрируется и освобождается от линейного тренда. Нормировка по
    равенству Парсеваля: площадь под спектром в диапазоне 0–F_MAX равна
    дисперсии ряда, что делает мощности сопоставимыми с методом Уэлча.
    """
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    f = np.arange(df, F_MAX + df / 2, df)
    p = signal.lombscargle(t, x, 2 * np.pi * f)
    p *= np.var(x) / np.trapezoid(p, f)
    return f, p


def psd_welch(t, x, fr=4.0, win_s=256.0):
    """Метод Уэлча с параметрами hrv_analysis.py (сплайн 4 Гц, окно Хэннинга 256 с, перекрытие 50 %)."""
    ti = np.arange(t[0], t[-1], 1 / fr)
    xi = signal.detrend(interpolate.CubicSpline(t, x)(ti), type="linear")
    nper = min(len(xi), int(win_s * fr))
    f, p = signal.welch(xi, fs=fr, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant")
    m = f <= F_MAX
    return f[m], p[m]


# ---------- вся запись ----------
fL, pL = psd_lomb(t_nn, nn)
fW, pW = psd_welch(t_nn, nn)
whole = {"lomb": band_powers(fL, pL), "welch": band_powers(fW, pW)}

# ---------- 5-минутные фрагменты ----------
segs = []
for s0 in np.arange(0, t_nn[-1] - SEG_LEN + 1, SEG_LEN):
    m = (t_nn >= s0) & (t_nn < s0 + SEG_LEN)
    if m.sum() < 100:
        continue
    # для 5-минутного фрагмента шаг сетки частот 1/(2T) ≈ 0,0017 Гц
    L = band_powers(*psd_lomb(t_nn[m], nn[m], df=1 / (2 * SEG_LEN)))
    W = band_powers(*psd_welch(t_nn[m], nn[m]))
    segs.append({"start_min": float(s0 / 60), "lomb": L, "welch": W})


def agreement(key):
    a = np.array([s["lomb"][key] for s in segs])
    b = np.array([s["welch"][key] for s in segs])
    rel = 100 * (a - b) / b
    return {"mean_lomb": float(a.mean()), "mean_welch": float(b.mean()),
            "mean_rel_diff_pct": float(rel.mean()), "r": float(np.corrcoef(a, b)[0, 1])}


summary = {k: agreement(k) for k in ("LF", "HF", "LFHF", "LFnu")}

with open(os.path.join(OUT, "lomb_scargle.json"), "w", encoding="utf-8") as fh:
    json.dump({"whole_record": whole, "segments": segs, "segment_agreement": summary},
              fh, ensure_ascii=False, indent=2)

with open(os.path.join(OUT, "ls_vs_welch_segments.csv"), "w", encoding="utf-8") as fh:
    fh.write("start_min,LF_lomb,LF_welch,HF_lomb,HF_welch,LFHF_lomb,LFHF_welch\n")
    for s in segs:
        fh.write(f"{s['start_min']:.0f},{s['lomb']['LF']:.1f},{s['welch']['LF']:.1f},"
                 f"{s['lomb']['HF']:.1f},{s['welch']['HF']:.1f},"
                 f"{s['lomb']['LFHF']:.3f},{s['welch']['LFHF']:.3f}\n")

# ---------- рисунки ----------
colors = {"VLF": "C2", "LF": "C0", "HF": "C3"}

# Рис. 8. Спектры всей записи двумя методами
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for a, (f, p, title) in zip(ax, [(fW, pW, "Метод Уэлча (интерполяция 4 Гц)"),
                                 (fL, pL, "Периодограмма Ломба — Скаргла (без интерполяции)")]):
    a.semilogy(f, p, "k", lw=0.8)
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f <= hi)
        a.fill_between(f[m], p[m], 1, color=colors[name], alpha=0.4, label=name)
    a.set_ylim(10, max(pW.max(), pL.max()) * 2)
    a.set_title(title, fontsize=10)
    a.set_ylabel("СПМ, мс²/Гц (лог. шкала)")
    a.set_xlim(0, F_MAX)
    a.grid(alpha=0.3)
    a.legend(loc="upper right")
ax[1].set_xlabel("Частота, Гц")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig8_ls_vs_welch_spectrum.png"), dpi=200)
plt.close(fig)

# Рис. 9. Сравнение по 5-минутным фрагментам
x = np.array([s["start_min"] + SEG_LEN / 120 for s in segs])
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, key, lab in zip(ax, ("LF", "HF", "LFHF"), ("LF, мс²", "HF, мс²", "LF/HF")):
    a.plot(x, [s["welch"][key] for s in segs], "o-", label="Уэлч")
    a.plot(x, [s["lomb"][key] for s in segs], "s--", label="Ломб — Скаргл")
    a.set_xlabel("Время, мин")
    a.set_ylabel(lab)
    a.set_title(f"{lab}: r = {summary[key]['r']:.2f}", fontsize=10)
    a.grid(alpha=0.3)
ax[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig9_ls_vs_welch_segments.png"), dpi=200)
plt.close(fig)

# ---------- вывод в консоль ----------
print("Вся запись:")
print(f"{'':10}{'Уэлч':>12}{'Ломб-Скаргл':>14}")
for k in ("VLF", "LF", "HF", "TP", "LFHF", "LFnu", "HFnu", "peakLF", "peakHF"):
    print(f"{k:10}{whole['welch'][k]:12.3f}{whole['lomb'][k]:14.3f}")
print("\n5-минутные фрагменты (среднее; средняя относительная разница; корреляция):")
for k, v in summary.items():
    print(f"{k:6} Уэлч {v['mean_welch']:9.2f}  Л-С {v['mean_lomb']:9.2f}  "
          f"разница {v['mean_rel_diff_pct']:+6.1f} %  r = {v['r']:.2f}")
