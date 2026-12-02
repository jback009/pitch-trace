"""Check the analyzer on synthetic voices with known answers, and try raw FFT comparison."""
import numpy as np

from analyze import analyze

SR = 44100
rng = np.random.default_rng(0)


def voice(f0, seconds=3.0, formants=(700, 1200, 2600), vibrato=0.0, noise=0.0):
    t = np.arange(int(seconds * SR)) / SR
    inst = f0 * (1 + vibrato * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(inst) / SR
    x = np.zeros_like(t)
    for h in range(1, 40):
        f = h * inst
        amp = sum(np.exp(-(((f - c) / 180) ** 2)) for c in formants) + 0.05 / h
        x += amp * np.sin(h * phase) * (f < SR / 2)
    x /= np.abs(x).max()
    if noise:
        x = x + noise * rng.standard_normal(len(x))
    return x / np.abs(x).max() * 0.5


def fft_similarity(a, b):
    A = np.abs(np.fft.rfft(a * np.hanning(len(a))))
    B = np.abs(np.fft.rfft(b * np.hanning(len(b))))
    return float(A @ B / np.linalg.norm(A) / np.linalg.norm(B))


def check_pitch():
    for f0 in (98.0, 146.8, 220.0, 440.0, 659.3):
        r = analyze(voice(f0), SR)
        cents = 1200 * np.log2(r["f0"][r["voiced"]] / f0)
        print(f"pitch {f0:6.1f} Hz: median error {np.median(cents):+6.1f} cents, worst {np.abs(cents).max():6.1f}, voiced {r['voiced'].mean():.0%}")
        assert abs(np.median(cents)) < 10 and np.mean(np.abs(cents) < 50) > 0.98


def check_togetherness():
    print("togetherness at 220 Hz (median dB):")
    last = None
    for noise in (0.0, 0.01, 0.03, 0.1, 0.3):
        r = analyze(voice(220.0, noise=noise), SR)
        db = float(np.nanmedian(r["together_db"]))
        print(f"  noise {noise:4.2f}: {db:5.1f} dB")
        assert last is None or db < last
        last = db
    by_pitch = []
    for f0 in (110.0, 220.0, 440.0):
        r = analyze(voice(f0, noise=0.03), SR)
        by_pitch.append(float(np.nanmedian(r["together_db"])))
        print(f"  same noise at {f0:5.1f} Hz: {by_pitch[-1]:5.1f} dB")
    assert max(by_pitch) - min(by_pitch) < 6
    by_vibrato = []
    for v in (0.0, 0.01, 0.03):
        r = analyze(voice(220.0, vibrato=v), SR)
        by_vibrato.append(float(np.nanmedian(r["together_db"])))
        print(f"  clean, vibrato +-{v:.0%}: {by_vibrato[-1]:5.1f} dB")
    assert max(by_vibrato) - min(by_vibrato) < 3


def compare_raw_fft():
    ref = voice(220.0)
    cases = {
        "identical": ref,
        "same note, different vowel": voice(220.0, formants=(300, 2300, 3000)),
        "same note with vibrato": voice(220.0, vibrato=0.01),
        "20 cents sharp": voice(220.0 * 2 ** (20 / 1200)),
        "1 semitone sharp": voice(220.0 * 2 ** (1 / 12)),
        "right note, octave down": voice(110.0),
        "same note, 0.1 s late": np.roll(ref, int(0.1 * SR)),
    }
    print("raw FFT similarity to a 220 Hz reference (1 = identical):")
    for name, x in cases.items():
        print(f"  {name:28s} {fft_similarity(ref, x):.2f}")


if __name__ == "__main__":
    check_pitch()
    check_togetherness()
    compare_raw_fft()
    print("ok")
