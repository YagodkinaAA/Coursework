"""Сравнение порогового детектора с экспортом Пана — Томпкинса."""

import argparse
import csv
from pathlib import Path

import numpy as np


WINDOW_SECONDS = 300


def detect_threshold(ecg, fs):
    """Положительные локальные максимумы с адаптивным порогом."""
    half_width = round(0.10 * fs)
    width = 2 * half_width + 1
    padded = np.pad(ecg, half_width, mode="edge")
    integral = np.r_[0.0, np.cumsum(padded)]
    filtered = ecg - (integral[width:] - integral[:-width]) / width
    peaks = np.flatnonzero(
        (filtered[1:-1] > filtered[:-2]) & (filtered[1:-1] >= filtered[2:])
    ) + 1

    candidates = []
    block_size = round(10 * fs)
    for start in range(0, ecg.size, block_size):
        block = filtered[start:start + block_size]
        center = np.median(block)
        noise_floor = 5 * np.median(np.abs(block - center))
        peak_floor = 0.50 * (np.percentile(block, 99) - center)
        left, right = peaks.searchsorted([start, start + block_size])
        local = peaks[left:right]
        candidates.extend(local[filtered[local] > center + max(noise_floor, peak_floor)])

    candidates = np.asarray(candidates, dtype=int)
    blocked = np.zeros(ecg.size, dtype=bool)
    distance = round(0.25 * fs)
    selected = []
    for peak in candidates[np.argsort(filtered[candidates], kind="stable")[::-1]]:
        if not blocked[peak]:
            selected.append(peak)
            blocked[max(0, peak - distance + 1):peak + distance] = True
    return np.sort(np.asarray(selected, dtype=int))


def match_peaks(baseline, alternative, tolerance):
    """Сопоставить хронологически и один к одному с заданным допуском."""
    i = j = 0
    while i < len(baseline) and j < len(alternative):
        first, second = baseline[i], alternative[j]
        if abs(first - second) <= tolerance + 1e-12:
            yield first, second
            i += 1
            j += 1
        elif first < second:
            yield first, None
            i += 1
        else:
            yield None, second
            j += 1
    yield from ((peak, None) for peak in baseline[i:])
    yield from ((None, peak) for peak in alternative[j:])


def accepted_rr(rr):
    if not rr.size:
        return np.zeros(0, dtype=bool)
    neighbors = np.lib.stride_tricks.sliding_window_view(np.pad(rr, 5, mode="edge"), 11)
    median = np.median(neighbors, axis=1)
    return (rr > 300) & (rr < 2000) & (np.abs(rr - median) < 0.20 * median)


def window_metrics(peaks, start, end, rr=None, accepted=None):
    if rr is None:
        rr = np.diff(peaks) * 1000
        accepted = accepted_rr(rr)
    # Относим интервал к окну по времени второго пика, как в hrv_analysis.py.
    in_window = (peaks[1:] >= start) & (peaks[1:] < end)
    keep = in_window & accepted
    nn = rr[keep]
    differences = np.diff(rr)[keep[:-1] & keep[1:]]
    sdnn = float(nn.std(ddof=1)) if nn.size >= 2 else None
    rmssd = float(np.sqrt(np.mean(differences ** 2))) if differences.size else None
    return int(in_window.sum()), int(keep.sum()), sdnn, rmssd


def load_columns(path, names):
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
        return np.loadtxt(source, delimiter=",", usecols=[header.index(name) for name in names],
                          unpack=True, ndmin=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ecg", type=Path, help="CSV с колонками TIME_s и ECG_V")
    parser.add_argument("pan_tompkins_rr", type=Path, help="rr_intervals.csv из hrv_analysis.py")
    parser.add_argument("out", type=Path, help="папка результатов сравнения")
    args = parser.parse_args()
    try:
        time, ecg = load_columns(args.ecg, ("TIME_s", "ECG_V"))
        ends, baseline_rr = load_columns(args.pan_tompkins_rr, ("t_s", "RR_ms"))
        if time.size < 3 or not (np.isfinite(time).all() and np.isfinite(ecg).all()):
            raise ValueError("ЭКГ должна содержать хотя бы три конечных отсчёта")
        steps = np.diff(time)
        step = float(np.median(steps))
        if not 0.001 <= step <= 0.01 or not np.allclose(steps, step, rtol=0.001):
            raise ValueError("ожидается равномерная временная сетка ЭКГ 100–1000 Гц")
        if not ends.size or not (np.isfinite(ends).all() and np.isfinite(baseline_rr).all()):
            raise ValueError("экспорт Пана — Томпкинса должен содержать конечные значения")
        if np.any(baseline_rr <= 0) or not np.allclose(
            np.diff(ends) * 1000, baseline_rr[1:], rtol=0, atol=1.1
        ):
            raise ValueError("длительности RR не согласуются с временами Пана — Томпкинса")
        baseline = np.r_[ends[0] - baseline_rr[0] / 1000, ends]
        if baseline[0] < time[0] - step or baseline[-1] > time[-1] + step:
            raise ValueError("метки Пана — Томпкинса выходят за границы записи")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    alternative = time[detect_threshold(ecg, 1 / step)]
    args.out.mkdir(parents=True, exist_ok=True)
    offsets = []
    with (args.out / "r_peak_matches.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["pan_tompkins_s", "threshold_s", "threshold_minus_pan_ms"])
        for pan, threshold in match_peaks(baseline, alternative, 0.050):
            delta = None if pan is None or threshold is None else round((threshold - pan) * 1000, 3)
            writer.writerow([pan, threshold, delta])
            if delta is not None:
                offsets.append(delta)

    with (args.out / "hrv_detector_comparison.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["start_s", "end_s", "detector", "rr_count", "accepted_count",
                         "sdnn_ms", "rmssd_ms"])
        count = int((time[-1] - time[0]) // WINDOW_SECONDS)
        for label, peaks, rr in (("pan_tompkins", baseline, baseline_rr),
                                 ("threshold", alternative, np.diff(alternative) * 1000)):
            accepted = accepted_rr(rr)
            for index in range(count):
                start = time[0] + index * WINDOW_SECONDS
                end = start + WINDOW_SECONDS
                writer.writerow([start, end, label, *window_metrics(peaks, start, end, rr, accepted)])

    matched = len(offsets)
    print(f"Пан — Томпкинс: {baseline.size}; пороговый: {alternative.size}; совпали: {matched}")
    print(f"Только Пан — Томпкинс: {baseline.size - matched}; "
          f"только пороговый: {alternative.size - matched}")
    if matched:
        errors = np.abs(offsets)
        print(f"Медиана |Δt|: {np.median(errors):.1f} мс; 95-й перцентиль: "
              f"{np.percentile(errors, 95):.1f} мс")
    print(f"Результаты: {args.out}")


if __name__ == "__main__":
    main()
