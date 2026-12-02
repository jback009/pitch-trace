"""Live voice view: your spectrum against the original's, while the song plays.

Usage: live.py [--ref out/viva_vocals] [--song "...mp3"] [--mic NAME] [--start SEC]
Wear headphones, or the mic hears the song and the comparison is meaningless.
Keys: 1/2/3 = overlay, side by side, difference; space = pause; left/right = skip 5 s.

Top panel: overtones. Thin spikes = together, wide humps = spread.
Bottom panel: how much of each frequency you have; the pale shape is the original.
"""
import argparse
import os
import threading
import time
import tkinter as tk

import numpy as np
import sounddevice as sd
import soundfile as sf

from analyze import (BAND_TOP, BINS_PER_HARM, COMB_DECAY, COMB_NORM, COMB_TOP, F_MAX, F_MIN, OFF_HARM, ON_HARM,
                     PERIODS, RUNGS, SAMPLES_PER_PERIOD, WARP_NFFT)

SR = 44100
BLOCK = 256
ENV_WIN = 2048
ENV_HOP = 256
LADDER_HOP = 1024
MIN_BAND_HZ = 200.0  # wider than the gap between overtones, so pitch differences do not read as missing energy
ENV_TOP = 15.0  # dB above the frame average shown at the top of the frequency panel
PITCH_WIN = 4096
PITCH_NFFT = 8192
WARP_SPAN = 8192
RING = 65536
N_BANDS = 40
BAND_LO, BAND_HI = 80.0, 8000.0
SILENCE_DB = -50.0
SONG = r"C:\Users\jonat\Downloads\Viva La Vida.mp3"
HERE = os.path.dirname(os.path.abspath(__file__))
EDGES = BAND_LO * (BAND_HI / BAND_LO) ** (np.arange(N_BANDS + 1) / N_BANDS)
CENTERS = np.sqrt(EDGES[:-1] * EDGES[1:])


def band_matrix():
    freqs = np.fft.rfftfreq(ENV_WIN, 1 / SR)
    m = np.zeros((N_BANDS, len(freqs)), dtype=np.float32)
    for b in range(N_BANDS):
        half = max(CENTERS[b] * (2 ** (1 / 6) - 1), MIN_BAND_HZ / 2)
        hit = np.abs(freqs - CENTERS[b]) <= half
        m[b, hit] = 1 / hit.sum()
    return m


BANDS = band_matrix()
HANN_ENV = np.hanning(ENV_WIN)


def envelope(frame):
    """Band levels in dB, relative to the frame's own average, so loudness doesn't count."""
    power = np.abs(np.fft.rfft(frame * HANN_ENV)) ** 2
    bands = BANDS @ power
    return 10 * np.log10(bands + 1e-12) - 10 * np.log10(bands.mean() + 1e-12)


class Reference:
    """Per-moment envelope, overtone ladder and togetherness of the original vocal."""

    def __init__(self, prefix):
        cache = prefix + "_live.npz"
        if not os.path.exists(cache):
            self._build(prefix, cache)
        d = np.load(cache)
        self.env, self.env_on = d["env"], d["env_on"]
        self.ladder, self.voiced, self.together = d["ladder"], d["voiced"], d["together"]
        self.f0 = d["f0"]

    @staticmethod
    def _build(prefix, cache):
        a = np.load(prefix + ".npz")
        x, _ = sf.read(prefix + ".wav", dtype="float64", always_2d=True)
        x = x.mean(1)
        n = (len(x) - ENV_WIN) // ENV_HOP
        env = np.zeros((n, N_BANDS), dtype=np.float32)
        rms = np.zeros(n)
        for i in range(n):
            frame = x[i * ENV_HOP : i * ENV_HOP + ENV_WIN]
            env[i] = envelope(frame)
            rms[i] = np.sqrt((frame**2).mean())
        loud = 20 * np.log10(rms + 1e-9)
        np.savez_compressed(cache, env=env, env_on=loud > np.percentile(loud, 95) - 35,
                            ladder=a["ladder"].astype(np.float16), voiced=a["voiced"],
                            together=a["together_db"].astype(np.float32), f0=a["f0"].astype(np.float32))

    def at(self, env_seconds, ladder_seconds):
        """Reference frames centered on these times in the song."""
        i = int(np.clip(round((env_seconds * SR - ENV_WIN / 2) / ENV_HOP), 0, len(self.env) - 1))
        j = int(np.clip(round((ladder_seconds * SR - PITCH_WIN / 2) / LADDER_HOP), 0, len(self.voiced) - 1))
        return {
            "env": self.env[i] if self.env_on[i] else None,
            "ladder": self.ladder[:, j] if self.voiced[j] else None,
            "together": float(self.together[j]) if self.voiced[j] else None,
            "f0": float(self.f0[j]) if self.voiced[j] else None,
        }


class Engine:
    """Turns the newest mic samples into pitch, overtone ladder, togetherness and envelope."""

    def __init__(self):
        self.ring = np.zeros(RING, dtype=np.float32)
        self.written = 0
        self.lock = threading.Lock()
        self.hist_n = np.zeros(64)
        self.hist_f0 = np.full(64, 200.0)
        self.last_f0 = None
        self.hann_pitch = np.hanning(PITCH_WIN)
        self.freq_res = SR / PITCH_NFFT
        f0s = F_MIN * 2 ** (np.arange(0, 1200 * np.log2(F_MAX / F_MIN), 20) / 1200)
        self.f0s = f0s
        self.combs = [self._comb_idx(f) for f in f0s]
        self.grid = np.linspace(0, PERIODS, PERIODS * SAMPLES_PER_PERIOD, endpoint=False)
        self.hann_warp = np.hanning(len(self.grid))
        bins = np.arange(WARP_NFFT // 2 + 1) / BINS_PER_HARM
        self.bins = bins
        dist = np.abs(bins - np.round(bins))
        self.on, self.off = dist <= ON_HARM, dist >= OFF_HARM

    def _comb_idx(self, f0):
        n = np.arange(1, int(COMB_TOP / f0) + 1)
        return ((n * f0 / self.freq_res).round().astype(int), ((n - 0.5) * f0 / self.freq_res).round().astype(int),
                COMB_DECAY**n)

    def write(self, block):
        with self.lock:
            i = self.written % RING
            k = min(len(block), RING - i)
            self.ring[i : i + k] = block[:k]
            self.ring[: len(block) - k] = block[k:]
            self.written += len(block)

    def latest(self, n):
        with self.lock:
            end = self.written
            return np.roll(self.ring, -(end % RING))[-n:].astype(np.float64), end

    def _pitch(self, x):
        S = np.abs(np.fft.rfft(x * self.hann_pitch, PITCH_NFFT))
        S = S / (S.max() + 1e-12)
        score = np.array([(S[h] - S[m]) @ w for h, m, w in self.combs]) / COMB_NORM
        if self.last_f0:  # stay on the current note unless another is clearly stronger
            score = score - 0.012 * np.minimum(np.abs(1200 * np.log2(self.f0s / self.last_f0)) / 20, 60)
        k = int(score.argmax())
        best, salience = self.f0s[k], score[k]
        fine = best * 2 ** (np.arange(-20, 21, 2) / 1200)
        fine_scores = [(S[h] - S[m]) @ w for h, m, w in (self._comb_idx(f) for f in fine)]
        return fine[int(np.argmax(fine_scores))], salience

    def compute(self):
        x, end = self.latest(WARP_SPAN)
        tail = x[-ENV_WIN:]
        rms = np.sqrt((tail**2).mean())
        out = {"env": None, "ladder": None, "together": None, "f0": None, "level": 20 * np.log10(rms + 1e-9), "end": end, "ladder_lag": PITCH_WIN / 2 / SR}
        if out["level"] < SILENCE_DB:
            self.last_f0 = None
            return out
        out["env"] = envelope(tail)
        f0, salience = self._pitch(x[-PITCH_WIN:])
        if salience <= 0.08:
            self.last_f0 = None
            return out
        self.last_f0 = f0
        center = end - PITCH_WIN // 2  # the pitch estimate describes the middle of its window
        self.hist_f0 = np.r_[self.hist_f0[1:], f0]
        # stretch the newest cycles to constant pitch, exactly as analyze.py does for the original
        n = np.arange(end - WARP_SPAN, end, dtype=np.float64)
        phase = np.cumsum(np.interp(n, self.hist_n, self.hist_f0)) / SR
        pos = np.interp(phase[center - end - 1] - PERIODS + self.grid, phase, n - n[0])
        warped = np.interp(pos, np.arange(WARP_SPAN), x)
        power = np.abs(np.fft.rfft(warped * self.hann_warp, WARP_NFFT)) ** 2
        band = (self.bins >= 0.5) & (self.bins <= min(BAND_TOP / f0, SAMPLES_PER_PERIOD / 2 - 1))
        out["together"] = 10 * np.log10((power[band & self.on].mean() + 1e-12) / (power[band & self.off].mean() + 1e-12))
        db = 10 * np.log10(np.interp(RUNGS, self.bins, power) + 1e-12)
        out["ladder"] = db - db.max()
        out["f0"] = f0
        out["ladder_lag"] = (PITCH_WIN / 2 + PERIODS / 2 * SR / f0) / SR
        return out


class Player:
    """Plays the song through the default output and reports the position being heard."""

    def __init__(self, song, start):
        self.audio, sr = sf.read(song, dtype="float32", always_2d=True)
        if sr != SR:
            raise SystemExit(f"expected {SR} Hz, got {sr}")
        self.pos = int(start * SR)
        self.paused = False
        device = sd.query_hostapis(wasapi_index())["default_output_device"]
        self.stream = sd.OutputStream(device=device, samplerate=SR, channels=2, blocksize=BLOCK, latency="low",
                                      callback=self._cb, **wasapi_opts())

    def _cb(self, out, frames, _time, _status):
        out.fill(0)
        if not self.paused:
            chunk = self.audio[self.pos : self.pos + frames]
            out[: len(chunk)] = chunk
            self.pos += frames

    def seconds(self):
        return max(0.0, self.pos / SR - self.stream.latency)

    def skip(self, s):
        self.pos = int(np.clip(self.pos + s * SR, 0, len(self.audio) - 1))


def wasapi_index():
    for i, api in enumerate(sd.query_hostapis()):
        if "WASAPI" in api["name"]:
            return i
    raise SystemExit("WASAPI not found")


def wasapi_opts():
    return {"extra_settings": sd.WasapiSettings(auto_convert=True)}


def find_mic(name):
    api = wasapi_index()
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d["max_input_channels"] > 0 and name.lower() in d["name"].lower():
            return i
    raise SystemExit(f"no input device matching {name!r}")


def color_for(diff):
    return "#4caf50" if abs(diff) < 3 else ("#e0584f" if diff > 0 else "#4f8fe0")


class DemoPlayer:
    """Silently feeds the original vocal in as if it were the mic, for checking the display."""

    def __init__(self, engine, prefix, start):
        self.audio = sf.read(prefix + ".wav", dtype="float32", always_2d=True)[0].mean(1)
        self.start = time.perf_counter() - start
        self.engine, self.pos, self.paused = engine, int(start * SR), False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            target = int((time.perf_counter() - self.start) * SR)
            if target > self.pos:
                self.engine.write(self.audio[self.pos : target])
                self.pos = target
            time.sleep(BLOCK / SR)

    def seconds(self):
        return self.pos / SR

    def skip(self, s):
        pass


class View:
    W, H = 1040, 660
    L, R = 60, 1020
    LADDER = (50, 270)
    ENV = (320, 640)
    MODES = ("Overlay", "Side by side", "Difference")
    DIFF_RANGE = 20.0  # dB at full bar height
    LADDER_DIFF_RANGE = 30.0

    def __init__(self, root, engine, ref, player, shots=None):
        self.root, self.engine, self.ref, self.player = root, engine, ref, player
        self.c = c = tk.Canvas(root, width=self.W, height=self.H, bg="#15171c", highlightthickness=0)
        c.pack()
        self.smooth_env = np.full(N_BANDS, -40.0)
        self.smooth_ladder = np.full(len(RUNGS), -60.0)
        self.frame_ms = 0.0
        self.ticks = 0
        root.title("Pitch Trace live")
        self.ref_ladder = c.create_polygon(0, 0, 0, 0, fill="#4a4f5c", outline="")
        self.ref_env = c.create_polygon(0, 0, 0, 0, fill="#59606e", outline="")
        self.you_env = c.create_polygon(0, 0, 0, 0, fill="#c97a2b", outline="")
        self.ref_top = c.create_line(0, 0, 0, 0, fill="#c5cad4", width=1)
        self.you_ladder = c.create_line(0, 0, 0, 0, fill="#f2a154", width=2)
        self.bars = [c.create_rectangle(0, 0, 0, 0, outline="", fill="#4caf50") for _ in range(N_BANDS)]
        self.readout = c.create_text(self.R, 16, anchor="e", fill="#edeff3", font=("Consolas", 12), text="")
        self.buttons = []
        for i, name in enumerate(self.MODES):
            b = c.create_text(self.L + i * 115, 16, anchor="w", font=("Segoe UI", 11), text=f"{i + 1} {name}")
            c.tag_bind(b, "<Button-1>", lambda _e, m=i: self.set_mode(m))
            root.bind(str(i + 1), lambda _e, m=i: self.set_mode(m))
            self.buttons.append(b)
        root.bind("<space>", lambda _e: self._pause())
        root.bind("<Left>", lambda _e: player.skip(-5))
        root.bind("<Right>", lambda _e: player.skip(5))
        self.set_mode(0)
        self.tick()
        if shots:
            self._schedule_shots(shots)

    def _pause(self):
        self.player.paused = not self.player.paused

    def set_mode(self, mode):
        self.mode = mode
        for i, b in enumerate(self.buttons):
            self.c.itemconfigure(b, fill="#f2a154" if i == mode else "#6c7280")
        mid = (self.L + self.R) / 2
        self.you_span = (self.L, mid - 10) if mode == 1 else (self.L, self.R)
        self.ref_span = (mid + 10, self.R) if mode == 1 else (self.L, self.R)
        self._draw_grid()

    def _draw_grid(self):
        c = self.c
        c.delete("grid")
        spans = [self.you_span, self.ref_span] if self.mode == 1 else [self.you_span]
        for span in spans:
            for h in range(1, 9):
                x = self._lx(h, span)
                c.create_line(x, self.LADDER[0], x, self.LADDER[1], fill="#2c2f38", tags="grid")
                c.create_text(x, self.LADDER[1] + 11, fill="#6c7280", text=str(h), tags="grid")
            for f in (100, 500, 1000, 2000, 4000, 8000) if self.mode == 1 else (100, 200, 500, 1000, 2000, 4000, 8000):
                x = self._ex(f, span)
                c.create_line(x, self.ENV[0], x, self.ENV[1], fill="#2c2f38", tags="grid")
                c.create_text(x, self.ENV[1] + 10, fill="#6c7280", text=f"{f}", tags="grid")
        top = ("OVERTONES: thin spikes = together, wide humps = spread",
               "OVERTONES: thin spikes = together, wide humps = spread. Left = you, right = original",
               "OVERTONES: above the line = stronger than the original, below = weaker")[self.mode]
        low = ("FREQUENCIES (Hz): pale showing above orange = what you're missing",
               "FREQUENCIES (Hz): left = you, right = original",
               "FREQUENCIES (Hz): red = too much, blue = too little, green = within 3 dB")[self.mode]
        c.create_text(self.L, self.LADDER[0] - 12, anchor="w", fill="#a7adb8", text=top, tags="grid")
        c.create_text(self.L, self.ENV[0] - 12, anchor="w", fill="#a7adb8", text=low, tags="grid")
        if self.mode == 2:
            for box in (self.LADDER, self.ENV):
                y = sum(box) / 2
                c.create_line(self.L, y, self.R, y, fill="#6c7280", tags="grid")
        c.tag_lower("grid")

    def _lx(self, harmonic, span):
        return span[0] + (harmonic - RUNGS[0]) / (RUNGS[-1] - RUNGS[0]) * (span[1] - span[0])

    def _ex(self, f, span):
        return span[0] + np.log(f / BAND_LO) / np.log(BAND_HI / BAND_LO) * (span[1] - span[0])

    @staticmethod
    def _y(db, box, floor):
        return box[1] - np.clip((db - floor) / -floor, 0, 1) * (box[1] - box[0])

    @staticmethod
    def _pts(xs, ys):
        pts = np.empty(len(xs) * 2)
        pts[0::2], pts[1::2] = xs, ys
        return pts.tolist()

    def _fill(self, xs, db, box, floor):
        return [xs[0], box[1]] + self._pts(xs, self._y(db, box, floor)) + [xs[-1], box[1]]

    def _hide(self, *items):
        for item in items:
            self.c.coords(item, 0, 0, 0, 0)

    def tick(self):
        t0 = time.perf_counter()
        now = self.engine.compute()
        played = self.player.seconds()
        ref = self.ref.at(played - ENV_WIN / 2 / SR, played - now["ladder_lag"])
        rl = None if ref["ladder"] is None else np.asarray(ref["ladder"], dtype=float)[::2]
        re = None if ref["env"] is None else np.asarray(ref["env"], dtype=float)
        a = 0.5
        ladder = now["ladder"] if now["ladder"] is not None else np.full(len(RUNGS), -60.0)
        env = now["env"] if now["env"] is not None else np.full(N_BANDS, -40.0)
        self.smooth_ladder += a * (ladder - self.smooth_ladder)
        self.smooth_env += a * (env - self.smooth_env)
        if self.mode == 2:
            self._draw_difference(now, rl, re)
        else:
            self._draw_shapes(rl, re)
        you = "--" if now["together"] is None else f"{now['together']:4.1f}"
        them = "--" if ref["together"] is None else f"{ref['together']:4.1f}"
        pitch = "--" if now["f0"] is None else f"{now['f0']:.0f} Hz"
        self.frame_ms += 0.1 * ((time.perf_counter() - t0) * 1000 - self.frame_ms)
        self.ticks += 1
        self.c.itemconfigure(self.readout, text=f"together: you {you} / orig {them} dB | {pitch} | {self.frame_ms:.0f} ms")
        self.root.after(max(1, 16 - int((time.perf_counter() - t0) * 1000)), self.tick)

    def _draw_shapes(self, rl, re):
        c = self.c
        for bar in self.bars:
            c.coords(bar, 0, 0, 0, 0)
        c.coords(self.you_ladder, *self._pts(self._lx(RUNGS, self.you_span)[::2], self._y(self.smooth_ladder[::2], self.LADDER, -60)))
        c.coords(self.you_env, *self._fill(self._ex(CENTERS, self.you_span), self.smooth_env - ENV_TOP, self.ENV, -40 - ENV_TOP))
        if rl is None:
            self._hide(self.ref_ladder)
        else:
            c.coords(self.ref_ladder, *self._fill(self._lx(RUNGS, self.ref_span)[::2], rl, self.LADDER, -60))
        if re is None:
            self._hide(self.ref_env, self.ref_top)
        else:
            xs = self._ex(CENTERS, self.ref_span)
            c.coords(self.ref_env, *self._fill(xs, re - ENV_TOP, self.ENV, -40 - ENV_TOP))
            c.coords(self.ref_top, *self._pts(xs, self._y(re - ENV_TOP, self.ENV, -40 - ENV_TOP)))

    def _draw_difference(self, now, rl, re):
        c = self.c
        self._hide(self.ref_ladder, self.ref_env, self.ref_top, self.you_env)
        if rl is None or now["ladder"] is None:
            self._hide(self.you_ladder)
        else:
            mid, half = sum(self.LADDER) / 2, (self.LADDER[1] - self.LADDER[0]) / 2
            ys = mid - np.clip((self.smooth_ladder[::2] - rl) / self.LADDER_DIFF_RANGE, -1, 1) * half
            c.coords(self.you_ladder, *self._pts(self._lx(RUNGS, self.you_span)[::2], ys))
        mid, half = sum(self.ENV) / 2, (self.ENV[1] - self.ENV[0]) / 2
        step = (self.R - self.L) / N_BANDS
        for b, bar in enumerate(self.bars):
            if re is None or now["env"] is None:
                c.coords(bar, 0, 0, 0, 0)
                continue
            diff = self.smooth_env[b] - re[b]
            y = mid - np.clip(diff / self.DIFF_RANGE, -1, 1) * half
            c.coords(bar, self.L + b * step + 1, min(mid, y), self.L + (b + 1) * step - 1, max(mid, y))
            c.itemconfigure(bar, fill=color_for(diff))

    def _schedule_shots(self, folder):
        from PIL import ImageGrab

        started = time.perf_counter()

        def grab(mode):
            self.root.update()
            box = (self.c.winfo_rootx(), self.c.winfo_rooty(), self.c.winfo_rootx() + self.W, self.c.winfo_rooty() + self.H)
            ImageGrab.grab(box).save(os.path.join(folder, f"mode{mode + 1}.png"))
            if mode + 1 < len(self.MODES):
                self.set_mode(mode + 1)
                self.root.after(1500, grab, mode + 1)
            else:
                print(f"{self.ticks / (time.perf_counter() - started):.0f} updates/s, last compute {self.frame_ms:.1f} ms")
                self.root.destroy()

        self.root.attributes("-topmost", True)
        self.root.after(2000, grab, 0)


def bench(prefix, seconds, start):
    """Feed the original vocal in as if it were the mic: timing plus a known right answer."""
    engine = Engine()
    ref = Reference(prefix)
    x, _ = sf.read(prefix + ".wav", dtype="float32", always_2d=True)
    x = x.mean(1)
    pos = int(start * SR)
    times, diffs, offline, live = [], [], [], []
    for _ in range(int(seconds * SR / 735)):  # one update per 60 Hz frame
        engine.write(x[pos : pos + 735])
        pos += 735
        t0 = time.perf_counter()
        now = engine.compute()
        times.append((time.perf_counter() - t0) * 1000)
        r = ref.at(pos / SR - ENV_WIN / 2 / SR, pos / SR - now["ladder_lag"])
        if now["env"] is not None and r["env"] is not None:
            diffs.append(np.abs(now["env"] - r["env"]).mean())
        if now["together"] is not None and r["together"] is not None:
            live.append(now["together"])
            offline.append(r["together"])
    t = np.array(times)
    print(f"compute: median {np.median(t):.1f} ms, p99 {np.percentile(t, 99):.1f} ms, max {t.max():.1f} ms")
    print(f"delay from audio: {(ENV_WIN / 2 + BLOCK) / SR * 1000:.0f} ms envelope, {(PITCH_WIN / 2 + BLOCK) / SR * 1000:.0f} ms pitch, plus compute and a 16 ms screen frame")
    print(f"self-match envelope error: {np.mean(diffs):.2f} dB (0 = perfect)")
    print(f"together: live median {np.median(live):.1f} dB, offline median {np.median(offline):.1f} dB, frames {len(live)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=os.path.join(HERE, "out", "viva_vocals"))
    ap.add_argument("--song", default=SONG)
    ap.add_argument("--mic", default="USB Audio Device")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--demo", action="store_true", help="silent: use the original vocal as the mic")
    ap.add_argument("--shots", help="with --demo: save a screenshot of each mode here, then exit")
    ap.add_argument("--bench", type=float, default=0.0, help="no audio devices: time this many seconds of the vocal")
    args = ap.parse_args()
    if args.bench:
        bench(args.ref, args.bench, args.start)
        return
    engine = Engine()
    ref = Reference(args.ref)
    root = tk.Tk()
    if args.demo:
        View(root, engine, ref, DemoPlayer(engine, args.ref, args.start), args.shots)
        root.mainloop()
        return
    player = Player(args.song, args.start)
    mic = sd.InputStream(device=find_mic(args.mic), samplerate=SR, channels=1, blocksize=BLOCK, latency="low",
                         dtype="float32", callback=lambda d, *_: engine.write(d[:, 0].copy()), **wasapi_opts())
    View(root, engine, ref, player)
    with mic, player.stream:
        root.mainloop()


if __name__ == "__main__":
    main()
