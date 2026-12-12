"""Анализ вариабельности сердечного ритма (ВСР) по каналу ЭКГ файла rcms.csv.

Запуск: python hrv_analysis.py <путь к csv> <папка для результатов>
"""
import sys, json, os
import numpy as np
from scipy import signal, interpolate
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

src = sys.argv[1]
out = sys.argv[2]
os.makedirs(out, exist_ok=True)

d = np.loadtxt(src, delimiter=",", skiprows=1)
t, ecg, base1 = d[:, 0], d[:, 3], d[:, 2]
fs = 1.0 / np.median(np.diff(t))
dur = t[-1] - t[0]

# ---------- 1. Предобработка ЭКГ ----------
b, a = signal.butter(3, [5 / (fs / 2), 30 / (fs / 2)], btype="band")
ecg_f = signal.filtfilt(b, a, ecg)
bl_b, bl_a = signal.butter(2, 0.5 / (fs / 2), btype="high")
ecg_bl = signal.filtfilt(bl_b, bl_a, ecg)  # для рисунков (удалён дрейф изолинии)

# ---------- 2. Детекция R-зубцов (по Пан–Томпкинсу) ----------
der = np.gradient(ecg_f)
sq = der ** 2
win = int(0.12 * fs)
mwi = np.convolve(sq, np.ones(win) / win, mode="same")
# адаптивный порог: скользящий 90-й перцентиль в окне 10 с
seg = int(10 * fs)
thr = np.zeros_like(mwi)
for i in range(0, len(mwi), seg):
    thr[i:i + seg] = 0.35 * np.percentile(mwi[i:i + seg], 98)
cand, _ = signal.find_peaks(mwi, height=thr, distance=int(0.3 * fs))
# уточнение положения R по максимуму исходной (отфильтрованной от дрейфа) ЭКГ
r = []
sw = int(0.08 * fs)
for c in cand:
    lo, hi = max(0, c - sw), min(len(ecg), c + sw)
    r.append(lo + np.argmax(ecg_bl[lo:hi]))
r = np.unique(np.array(r))
r = r[np.insert(np.diff(r) > int(0.3 * fs), 0, True)]
rt = t[r]
# Канал ЭКГ фактически оцифрован с частотой fs/4 = 50 Гц и линейно интерполирован до 200 Гц
# (вторая разность ненулевая лишь в каждом 4-м отсчёте). Определяем фазу узлов и уточняем
# положение R кубическим сплайном по истинным узлам (шаг 1 мс).
d2 = np.abs(np.diff(ecg[:200000], 2)) > 1e-4
phase_rate = [d2[p::4].mean() for p in range(4)]
ph = (int(np.argmax(phase_rate)) + 1) % 4
knots = np.arange(ph, len(ecg), 4)
fs_eff = fs / 4
spl = interpolate.CubicSpline(t[knots], ecg_bl[knots])
rt_ref = []
for k in r:
    tg = np.arange(t[k] - 0.03, t[k] + 0.03, 0.001)
    rt_ref.append(tg[np.argmax(spl(tg))])
rt = np.array(rt_ref)

rr = np.diff(rt) * 1000.0  # мс
rr_t = rt[1:]

# ---------- 3. Фильтрация артефактов RR ----------
valid = (rr > 300) & (rr < 2000)
med = signal.medfilt(rr, 11)
valid &= np.abs(rr - med) < 0.20 * med
n_art = int((~valid).sum())
nn = rr[valid]
nn_t = rr_t[valid]
# для последовательных показателей используем только пары соседних валидных интервалов
pair = valid[1:] & valid[:-1]
diff_nn = np.diff(rr)[pair]


def time_domain(nn, dnn):
    mean = nn.mean()
    sdnn = nn.std(ddof=1)
    rmssd = np.sqrt(np.mean(dnn ** 2))
    nn50 = int((np.abs(dnn) > 50).sum())
    return dict(meanNN=mean, HR=60000 / mean, SDNN=sdnn, RMSSD=rmssd,
                SDSD=dnn.std(ddof=1), NN50=nn50, pNN50=100 * nn50 / len(dnn),
                CV=100 * sdnn / mean, minNN=nn.min(), maxNN=nn.max(),
                HRmin=60000 / nn.max(), HRmax=60000 / nn.min())


def baevsky(nn):
    bins = np.arange(np.floor(nn.min() / 50) * 50, nn.max() + 50, 50)
    h, e = np.histogram(nn, bins=bins)
    k = np.argmax(h)
    Mo = (e[k] + e[k + 1]) / 2 / 1000  # с
    AMo = 100 * h[k] / len(nn)
    dX = (np.percentile(nn, 99.5) - np.percentile(nn, 0.5)) / 1000  # с, устойчивый вариационный размах
    SI = AMo / (2 * Mo * dX)
    # триангулярный индекс (бин 7.8125 мс)
    h2, _ = np.histogram(nn, bins=np.arange(nn.min(), nn.max() + 7.8125, 7.8125))
    tri = len(nn) / h2.max()
    return dict(Mo=Mo * 1000, AMo=AMo, dX=dX * 1000, SI=SI, IVR=AMo / dX,
                VPR=1 / (Mo * dX), PAPR=AMo / Mo, TRI=tri)


def freq_domain(nn_t, nn, fr=4.0):
    ti = np.arange(nn_t[0], nn_t[-1], 1 / fr)
    f_int = interpolate.CubicSpline(nn_t, nn)
    x = f_int(ti)
    x = signal.detrend(x, type="linear")
    nper = int(min(len(x), 256 * fr / 4 * 4))  # окно 256 с
    f, p = signal.welch(x, fs=fr, window="hann", nperseg=min(len(x), int(256 * fr)),
                        noverlap=min(len(x), int(256 * fr)) // 2, detrend="constant")
    def band(lo, hi):
        m = (f >= lo) & (f < hi)
        return np.trapezoid(p[m], f[m])
    vlf, lf, hf = band(0.0033, 0.04), band(0.04, 0.15), band(0.15, 0.40)
    tp = vlf + lf + hf
    mlf = (f >= 0.04) & (f < 0.15)
    mhf = (f >= 0.15) & (f < 0.40)
    return dict(VLF=vlf, LF=lf, HF=hf, TP=tp, LFHF=lf / hf,
                LFnu=100 * lf / (lf + hf), HFnu=100 * hf / (lf + hf),
                VLFpct=100 * vlf / tp, LFpct=100 * lf / tp, HFpct=100 * hf / tp,
                peakLF=f[mlf][np.argmax(p[mlf])], peakHF=f[mhf][np.argmax(p[mhf])],
                IC=(vlf + lf) / hf), (f, p)


def nonlinear(nn):
    x1, x2 = nn[:-1], nn[1:]
    sd1 = np.sqrt(np.var(x2 - x1, ddof=1) / 2)
    sd2 = np.sqrt(np.var(x2 + x1, ddof=1) / 2)
    return dict(SD1=sd1, SD2=sd2, SD2SD1=sd2 / sd1, S=np.pi * sd1 * sd2)


def sampen(x, m=2, rr_=0.2):
    x = np.asarray(x, float)
    r_ = rr_ * x.std()
    N = len(x)
    def phi(mm):
        X = np.array([x[i:i + mm] for i in range(N - m)])
        c = 0
        for i in range(len(X) - 1):
            c += np.sum(np.max(np.abs(X[i + 1:] - X[i]), axis=1) <= r_)
        return c
    B, A = phi(m), phi(m + 1)
    return -np.log(A / B)


def dfa(x, scales):
    y = np.cumsum(x - x.mean())
    F = []
    for s in scales:
        n = len(y) // s
        rms = []
        for i in range(n):
            seg_ = y[i * s:(i + 1) * s]
            k = np.arange(s)
            c = np.polyfit(k, seg_, 1)
            rms.append(np.sqrt(np.mean((seg_ - np.polyval(c, k)) ** 2)))
        F.append(np.mean(rms))
    return np.polyfit(np.log(scales), np.log(F), 1)[0]


# ---------- 4. Дыхание по базовому импедансу (BASE_1) ----------
bb, ba = signal.butter(2, [0.05 / (fs / 2), 0.7 / (fs / 2)], btype="band")
resp = signal.filtfilt(bb, ba, base1)
# частота дыхания в скользящем окне 60 с
def resp_rate(x, fs_, win_s=60):
    out_ = []
    n = int(win_s * fs_)
    for i in range(0, len(x) - n, n):
        seg_ = x[i:i + n] - x[i:i + n].mean()
        f_, p_ = signal.welch(seg_, fs=fs_, nperseg=n)
        m = (f_ > 0.08) & (f_ < 0.7)
        out_.append((t[i + n // 2], 60 * f_[m][np.argmax(p_[m])], seg_.std()))
    return np.array(out_)
rrate = resp_rate(resp, fs)

# эпизоды задержки дыхания: малая амплитуда дыхательной волны (окно 4 с)
env_w = int(4 * fs)
amp = np.array([resp[i:i + env_w].std() for i in range(0, len(resp) - env_w, int(fs))])
amp_t = t[np.arange(0, len(resp) - env_w, int(fs)) + env_w // 2]
med_amp = np.median(amp)
apnea = amp < 0.25 * med_amp
events = []
i = 0
while i < len(apnea):
    if apnea[i]:
        j = i
        while j < len(apnea) and apnea[j]:
            j += 1
        if j - i >= 10:
            events.append((amp_t[i], amp_t[j - 1]))
        i = j
    else:
        i += 1

# ---------- 5. Расчёт: вся запись и 5-минутные фрагменты ----------
res = {"fs": fs, "fs_eff": fs_eff, "phase_rate": phase_rate, "duration_s": dur, "n_R": int(len(rt)), "n_RR": int(len(rr)),
       "n_artifacts": n_art, "pct_artifacts": 100 * n_art / len(rr)}
res["time"] = time_domain(nn, diff_nn)
res["baevsky"] = baevsky(nn)
res["freq"], (F, P) = freq_domain(nn_t, nn)
res["nonlin"] = nonlinear(nn)
# SampEn и DFA на первых 5 минутах фона (ограничение по времени расчёта) и на всей записи для DFA
sel = nn[(nn_t > 0) & (nn_t <= 300)]
res["nonlin"]["SampEn_5min"] = sampen(sel)
res["nonlin"]["DFA_a1"] = dfa(nn, np.arange(4, 17))
res["nonlin"]["DFA_a2"] = dfa(nn, np.arange(16, 65, 4))
res["resp_rate_median"] = float(np.median(rrate[:, 1]))
res["breath_holds"] = [(float(a_), float(b_)) for a_, b_ in events]

segs = []
for s0 in np.arange(0, dur - 299, 300):
    m = (nn_t >= s0) & (nn_t < s0 + 300)
    mp = pair & (rr_t[1:] >= s0) & (rr_t[1:] < s0 + 300)
    if m.sum() < 100:
        continue
    td = time_domain(nn[m], np.diff(rr)[mp])
    fd, _ = freq_domain(nn_t[m], nn[m])
    bv = baevsky(nn[m])
    rrm = rrate[(rrate[:, 0] >= s0) & (rrate[:, 0] < s0 + 300), 1]
    segs.append(dict(start=float(s0), **{k: td[k] for k in ("meanNN", "HR", "SDNN", "RMSSD", "pNN50")},
                     **{k: fd[k] for k in ("LF", "HF", "VLF", "TP", "LFHF")}, SI=bv["SI"],
                     resp=float(np.median(rrm)) if len(rrm) else float("nan")))
res["segments"] = segs

# реакция на пробы с задержкой дыхания
holds = []
for a_, b_ in events:
    pre = nn[(nn_t >= a_ - 30) & (nn_t < a_)]
    dur_ = nn[(nn_t >= a_) & (nn_t <= b_)]
    post = nn[(nn_t > b_) & (nn_t <= b_ + 30)]
    lvl_pre = np.median(base1[(t > a_ - 40) & (t < a_ - 5)])
    lvl_hold = np.median(base1[(t > a_ + 2) & (t < b_ - 2)])
    kind = "вдох" if lvl_hold - lvl_pre > 0.2 else "выдох"
    if len(pre) and len(dur_) and len(post):
        holds.append(dict(start=a_, end=b_, len=b_ - a_, kind=kind, dZ=float(lvl_hold - lvl_pre), pre=float(pre.mean()), during=float(dur_.mean()),
                          dmin=float(dur_.min()), dmax=float(dur_.max()), post=float(post.mean())))
res["hold_tests"] = holds

with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=lambda v: v if isinstance(v, str) else float(v))
np.savetxt(os.path.join(out, "rr_intervals.csv"), np.c_[rr_t, rr, valid.astype(int)],
           delimiter=",", header="t_s,RR_ms,valid", comments="", fmt=["%.3f", "%.1f", "%d"])

# ---------- 6. Рисунки ----------
def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)

# Рис 1. Фрагмент ЭКГ с R-зубцами
t0 = 100
m = (t >= t0) & (t < t0 + 10)
fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
ax[0].plot(t[m], ecg[m] * 1000, "k", lw=0.8)
ax[0].set_ylabel("ЭКГ (исх.), мВ")
ax[1].plot(t[m], ecg_bl[m] * 1000, "k", lw=0.8)
rm = (t[r] >= t0) & (t[r] < t0 + 10)
ax[1].plot(t[r][rm], ecg_bl[r][rm] * 1000, "o", mfc="none", mec="C3", ms=7, label="R-зубцы")
ax[1].set_ylabel("ЭКГ (фильтр.), мВ"); ax[1].set_xlabel("Время, с"); ax[1].legend(loc="upper right")
for a in ax: a.grid(alpha=0.3)
save(fig, "fig1_ecg_rpeaks.png")

# Рис 2. Ритмограмма + дыхание + задержки
fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(rr_t / 60, rr, ".", ms=1.5, color="0.7", label="отбракованные")
ax[0].plot(nn_t / 60, nn, "-", lw=0.5, color="k", label="NN-интервалы")
ax[0].set_ylabel("RR, мс"); ax[0].set_ylim(nn.min() - 50, nn.max() + 50); ax[0].legend(loc="upper right", fontsize=8)
ax[1].plot(rrate[:, 0] / 60, rrate[:, 1], "C0")
ax[1].set_ylabel("ЧД, дых/мин"); ax[1].set_xlabel("Время, мин")
for a_, b_ in events:
    for a in ax: a.axvspan(a_ / 60, b_ / 60, color="C1", alpha=0.3)
for a in ax: a.grid(alpha=0.3)
save(fig, "fig2_rhythmogram.png")

# Рис 3. Гистограмма
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(nn, bins=np.arange(nn.min() // 50 * 50, nn.max() + 50, 50), color="0.6", edgecolor="k")
ax.axvline(res["baevsky"]["Mo"], color="C3", ls="--", label=f"Mo = {res['baevsky']['Mo']:.0f} мс")
ax.set_xlabel("NN-интервал, мс"); ax.set_ylabel("Количество"); ax.legend(); ax.grid(alpha=0.3)
save(fig, "fig3_histogram.png")

# Рис 4. Спектр
fig, ax = plt.subplots(figsize=(8, 4))
mm = F <= 0.5
ax.plot(F[mm], P[mm], "k", lw=1)
for lo, hi, c, lab in [(0.0033, 0.04, "C2", "VLF"), (0.04, 0.15, "C0", "LF"), (0.15, 0.4, "C3", "HF")]:
    mb = (F >= lo) & (F <= hi)
    ax.fill_between(F[mb], P[mb], color=c, alpha=0.4, label=lab)
ax.set_xlabel("Частота, Гц"); ax.set_ylabel("СПМ, мс²/Гц"); ax.legend(); ax.grid(alpha=0.3)
save(fig, "fig4_spectrum.png")

# Рис 5. Скаттерграмма
fig, ax = plt.subplots(figsize=(5.5, 5.5))
x1, x2 = rr[:-1][pair], rr[1:][pair]
ax.plot(x1, x2, ".", ms=2, color="k", alpha=0.4)
lim = [nn.min() - 30, nn.max() + 30]
ax.plot(lim, lim, "C3--", lw=0.8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("RRₙ, мс"); ax.set_ylabel("RRₙ₊₁, мс"); ax.set_aspect("equal"); ax.grid(alpha=0.3)
save(fig, "fig5_poincare.png")

# Рис 6. Динамика показателей по 5-мин фрагментам
S = segs
xs = np.array([s["start"] / 60 + 2.5 for s in S])
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
ax[0].plot(xs, [s["HR"] for s in S], "o-k"); ax[0].set_ylabel("ЧСС, уд/мин")
ax[1].plot(xs, [s["SDNN"] for s in S], "o-", label="SDNN"); ax[1].plot(xs, [s["RMSSD"] for s in S], "s-", label="RMSSD")
ax[1].set_ylabel("мс"); ax[1].legend(fontsize=8)
ax[2].plot(xs, [s["LFHF"] for s in S], "o-C3"); ax[2].set_ylabel("LF/HF"); ax[2].set_xlabel("Время, мин")
for a in ax:
    a.grid(alpha=0.3)
    for a_, b_ in events: a.axvspan(a_ / 60, b_ / 60, color="C1", alpha=0.3)
save(fig, "fig6_trend.png")

# Рис 7. Пробы с задержкой дыхания
if holds:
    n = len(holds)
    fig, axs = plt.subplots(n, 1, figsize=(9, 1.9 * n), squeeze=False)
    for a, h in zip(axs[:, 0], holds):
        m = (nn_t >= h["start"] - 60) & (nn_t <= h["end"] + 60)
        a.plot(nn_t[m] - h["start"], nn[m], "k.-", ms=3, lw=0.7)
        a.axvspan(0, h["end"] - h["start"], color="C1", alpha=0.3)
        a.set_ylabel("RR, мс"); a.grid(alpha=0.3)
        a.set_title(f"Задержка дыхания на {h['kind']}е, начало {h['start']/60:.1f} мин, длительность {h['len']:.0f} с", fontsize=9)
    axs[-1, 0].set_xlabel("Время от начала задержки, с")
    save(fig, "fig7_breath_holds.png")

print(res["hold_tests"])
print("segments:")
for s in segs:
    print({k: round(v, 2) for k, v in s.items()})
