"""FFT-only voice analysis: pitch, harmonic ladder and a "togetherness" score.

Usage: analyze.py <vocal.wav> <out_prefix>
Togetherness = how much louder the sound is on the overtones than between them, in dB.
"""
import json
import sys

import numpy as np
import soundfile as sf

WIN = 4096
NFFT = 8192
HOP = 1024
F_MIN, F_MAX = 80.0, 800.0
COMB_TOP = 4000.0
COMB_DECAY = 0.97
COMB_NORM = 6.0
BAND_TOP = 5000.0
PERIODS = 8
SAMPLES_PER_PERIOD = 256
WARP_NFFT = 8192
BINS_PER_HARM = WARP_NFFT / PERIODS / SAMPLES_PER_PERIOD * PERIODS  # 4x padding, 8 cycles
ON_HARM = 0.25  # Hann main lobe half-width in overtone units
OFF_HARM = 0.375
JUMP_COST = 0.012  # per 20-cent candidate step
RUNGS = np.arange(0.5, 8.5, 0.02)


def spectra(x, sr):
    n = 1 + max(0, (len(x) - WIN)) // HOP
    frames = np.stack([x[i * HOP : i * HOP + WIN] for i in range(n) if i * HOP + WIN <= len(x)])
    power = np.abs(np.fft.rfft(frames * np.hanning(WIN), NFFT)) ** 2
    return power, np.fft.rfftfreq(NFFT, 1 / sr), np.sqrt((frames**2).mean(1))


def comb(S, freqs, f0s):
    """Harmonic sum minus the sum halfway between harmonics, for each frame and candidate f0."""
    res = freqs[1]
    score = np.zeros((S.shape[0], len(f0s)))
    for k, f0 in enumerate(f0s):
        # count every overtone up to COMB_TOP: a too-high f0 misses most of the real peaks
        n = np.arange(1, int(COMB_TOP / f0) + 1)
        h = (n * f0 / res).round().astype(int)
        m = ((n - 0.5) * f0 / res).round().astype(int)
        score[:, k] = (S[:, h] - S[:, m]) @ (COMB_DECAY**n)
    return score / COMB_NORM


def track_pitch(power, freqs, rms):
    S = np.sqrt(power)
    S = S / (S.max(1, keepdims=True) + 1e-12)
    f0s = F_MIN * 2 ** (np.arange(0, 1200 * np.log2(F_MAX / F_MIN), 20) / 1200)
    sal = comb(S, freqs, f0s)
    # Viterbi: prefer strong combs and penalize pitch jumps
    idx = np.arange(len(f0s))
    trans = JUMP_COST * np.minimum(np.abs(idx[:, None] - idx[None, :]), 60)
    back = np.zeros(sal.shape, dtype=np.int32)
    cost = sal[0].copy()
    for t in range(1, len(sal)):
        cand = cost[None, :] - trans
        back[t] = cand.argmax(1)
        cost = cand.max(1) + sal[t]
    path = np.zeros(len(sal), dtype=int)
    path[-1] = cost.argmax()
    for t in range(len(sal) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    salience = sal[np.arange(len(sal)), path]
    # refine to 2-cent steps around the chosen path
    f0 = f0s[path]
    for t in range(len(f0)):
        fine = f0[t] * 2 ** (np.arange(-20, 21, 2) / 1200)
        f0[t] = fine[comb(S[t : t + 1], freqs, fine).argmax()]
    loud = 20 * np.log10(rms + 1e-9)
    voiced = (loud > np.percentile(loud, 95) - 35) & (salience > 0.08)
    return f0, voiced, salience


def warped_spectra(x, sr, times, f0, voiced):
    """Yield (frame, power) with audio resampled so pitch is constant across PERIODS cycles.

    Vibrato stops smearing the overtones, and overtone h always lands on bin h * BINS_PER_HARM.
    """
    n = np.arange(len(x))
    known = np.flatnonzero(voiced)
    inst = np.interp(n / sr, times[known], f0[known])
    phase = np.cumsum(inst) / sr
    grid = np.linspace(-PERIODS / 2, PERIODS / 2, PERIODS * SAMPLES_PER_PERIOD, endpoint=False)
    hann = np.hanning(len(grid))
    for t in known:
        center = int(times[t] * sr)
        pos = np.interp(phase[center] + grid, phase, n)
        yield t, np.abs(np.fft.rfft(np.interp(pos, n, x) * hann, WARP_NFFT)) ** 2


def voice_maps(x, sr, times, f0, voiced):
    """Togetherness: harmonic energy over between-harmonic energy, up to BAND_TOP."""
    together = np.full(len(f0), np.nan)
    img = np.full((len(RUNGS), len(f0)), np.nan)
    bins = np.arange(WARP_NFFT // 2 + 1) / BINS_PER_HARM
    dist = np.abs(bins - np.round(bins))
    on = dist <= ON_HARM
    off = dist >= OFF_HARM
    for t, power in warped_spectra(x, sr, times, f0, voiced):
        band = (bins >= 0.5) & (bins <= min(BAND_TOP / f0[t], SAMPLES_PER_PERIOD / 2 - 1))
        together[t] = 10 * np.log10((power[band & on].mean() + 1e-12) / (power[band & off].mean() + 1e-12))
        db = 10 * np.log10(np.interp(RUNGS, bins, power) + 1e-12)
        img[:, t] = db - db.max()
    return together, img


def analyze(x, sr):
    power, freqs, rms = spectra(x, sr)
    f0, voiced, salience = track_pitch(power, freqs, rms)
    times = (np.arange(len(f0)) * HOP + WIN / 2) / sr
    together, img = voice_maps(x, sr, times, f0, voiced)
    return {
        "times": times,
        "f0": f0,
        "voiced": voiced,
        "salience": salience,
        "together_db": together,
        "ladder": img,
    }

def best_window(voiced, seconds, sr):
    n = int(seconds * sr / HOP)
    return int(np.convolve(voiced, np.ones(n), "valid").argmax()), n


def plot(r, sr, png, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start, n = best_window(r["voiced"], 20, sr)
    t = r["times"]
    win = slice(start, start + n)
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), height_ratios=[3, 1.2, 1.2], constrained_layout=True)
    im = ax[0].imshow(r["ladder"][:, win], origin="lower", aspect="auto", cmap="magma", vmin=-50, vmax=0,
                      extent=[t[start], t[start + n - 1], RUNGS[0], RUNGS[-1]], interpolation="nearest")
    ax[0].set_ylabel("Overtone number")
    ax[0].set_yticks(range(1, 9))
    ax[0].set_title(f"{title}: harmonic ladder (densest 20 s). Crisp rows = together, haze = not")
    fig.colorbar(im, ax=ax[0], label="dB below loudest overtone")
    f = np.where(r["voiced"], r["f0"], np.nan)
    ax[1].plot(t[win], f[win], lw=1, color="#c97a2b")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Pitch (Hz)")
    ax[1].set_xlim(t[start], t[start + n - 1])
    ax[1].set_xlabel("Seconds")
    ax[2].plot(t, r["together_db"], lw=0.5, color="#c97a2b")
    ax[2].axvspan(t[start], t[start + n - 1], color="0.85")
    ax[2].set_ylabel("Togetherness (dB)")
    ax[2].set_xlabel("Seconds (whole track)")
    ax[2].set_xlim(t[0], t[-1])
    fig.savefig(png, dpi=130)


def summary(r):
    db = r["together_db"][r["voiced"]]
    db = db[np.isfinite(db)]
    f = r["f0"][r["voiced"]]
    return {
        "voiced_seconds": round(float(r["voiced"].sum() * HOP / 44100), 1),
        "together_db_median": round(float(np.median(db)), 1),
        "together_db_p10": round(float(np.percentile(db, 10)), 1),
        "together_db_p90": round(float(np.percentile(db, 90)), 1),
        "f0_median_hz": round(float(np.median(f)), 1),
        "f0_p5_hz": round(float(np.percentile(f, 5)), 1),
        "f0_p95_hz": round(float(np.percentile(f, 95)), 1),
    }


def main(path, prefix):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    if sr != 44100:
        sys.exit(f"expected 44100 Hz, got {sr}")
    r = analyze(x.mean(1), sr)
    np.savez_compressed(prefix + ".npz", **r)
    plot(r, sr, prefix + ".png", prefix.replace("\\", "/").split("/")[-1])
    s = summary(r)
    with open(prefix + ".json", "w") as fh:
        json.dump(s, fh, indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
