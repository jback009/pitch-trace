"""Live voice shape: your voice against the original's, while the song plays.

Usage: live.py [--song NAME] [--mic NAME]      (or just double-click Live.bat)
Wear headphones, or the mic hears the song and the comparison is meaningless.
Controls at the top: pick a song, Add song... (separates the vocal automatically), play/pause,
restart, skip 5 s, and a slider to jump anywhere. Songs live in songs/ (see songs.py).
Keys: 1/2/3 = overlay, side by side, difference; s = show/hide overtone spikes;
o = "Octave = match" on/off (off: an octave away is blue, not green); [ and ] = pitch tolerance -/+ 5 cents (also the slider, 10-150);
space = play/pause; left/right = skip 5 s.

Top: scrolling spectrograms, you on the left, the original on the right (newest at the right edge).
Brightness = how much of that frequency there is. The stripes are overtones; the bright regions
they pass through are the humps.
Middle: pitch over the last 4 s, his line white, yours green within the tolerance of his note,
blue within the harmony tolerance of a 3rd, 4th, 5th or 6th away from him (any octave), orange
otherwise. Readouts: typical miss in cents (100 = a semitone) and % of the last 10 s of singing
together that was green. Blue is only a color for now. Same YIN pitch method on both sides.
Bottom: mouth shape right now. Thin lines = overtone spikes. Thick line / filled shape = the humps
(the spectral envelope), which set vowel and tone and do not depend on which note you sing.
"""
import argparse
import collections
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
import sounddevice as sd
import soundfile as sf
from PIL import Image, ImageDraw, ImageTk

import songs

SR = 44100
BLOCK = 256
HOP = 735  # one spectrogram column per 1/60 s
WIN = 2048
NFFT = 4096
F_LO, F_HI = 80.0, 8000.0
NB = 200  # display frequency bins, log spaced
LIFTER = int(0.0015 * SR)  # envelope ignores detail finer than ~670 Hz, so overtones up to that pitch don't ripple it
TRUE_ENV_ITERS = 12  # envelope rides the tops of the overtones instead of the valleys between them
HISTORY_S = 4.0
COLS = int(HISTORY_S * SR / HOP)
RING = 1 << 16
SILENCE_DB = -50.0
SHAPE_AVG = 5  # columns averaged for the bottom panel (~80 ms)
GAP_LO, GAP_HI = 150.0, 5000.0
SPEC_LO, SPEC_HI = -25.0, 20.0  # dB relative to the envelope average, mapped to dark..bright
HERE = songs.HERE  # next to Pitch Trace.exe when packaged
APP_ID = "PitchTrace.Live"  # taskbar identity, shared with the shortcut from make_shortcut.py
DB = 20 / np.log(10)

FREQS = np.fft.rfftfreq(NFFT, 1 / SR)
EDGES = F_LO * (F_HI / F_LO) ** (np.arange(NB + 1) / NB)
CENTERS = np.sqrt(EDGES[:-1] * EDGES[1:])
_STARTS = np.searchsorted(FREQS, EDGES[:-1])
_STOP = int(np.searchsorted(FREQS, EDGES[-1]))
_POOL_IDX = np.append(_STARTS, _STOP)
_HAS_BINS = np.diff(_POOL_IDX) > 0  # display bins wide enough to contain an FFT bin
_J = np.searchsorted(FREQS, CENTERS) - 1
_W = (CENTERS - FREQS[_J]) / (FREQS[1] - FREQS[0])
_LIFT = np.zeros(NFFT)
_LIFT[:LIFTER] = 1
_LIFT[NFFT - LIFTER + 1 :] = 1
HANN = np.hanning(WIN)
GAP_MASK = (CENTERS >= GAP_LO) & (CENTERS <= GAP_HI)


def _smooth(log_mag):
    return np.fft.rfft(np.fft.irfft(log_mag, NFFT) * _LIFT, NFFT).real


def _at_centers(a):
    return a[:, _J] * (1 - _W) + a[:, _J + 1] * _W


def shapes(frames):
    """(n, WIN) audio -> (spikes, envelope, level): (n, NB) dB relative to the envelope's average, level in dBFS."""
    level = 10 * np.log10((frames**2).mean(1) + 1e-12)
    log_mag = np.log(np.abs(np.fft.rfft(frames * HANN, NFFT)) + 1e-9)
    env = _smooth(log_mag)
    for _ in range(TRUE_ENV_ITERS):
        env = _smooth(np.maximum(log_mag, env))
    pooled = np.maximum.reduceat(log_mag[:, : _STOP + 1], _POOL_IDX, axis=1)[:, :-1]
    spikes = np.where(_HAS_BINS, pooled, _at_centers(log_mag)) * DB
    env = _at_centers(env) * DB
    offset = env.mean(1, keepdims=True)
    return (spikes - offset).astype(np.float32), (env - offset).astype(np.float32), level


YIN_W = 1400  # samples compared at each lag
TAU_MIN = int(SR / 1000)  # highest pitch considered: 1000 Hz
TAU_MAX = int(SR / 75)  # lowest: 75 Hz (YIN_W + TAU_MAX must fit in WIN)
YIN_THRESH = 0.2


def yin(frames):
    """YIN pitch (de Cheveigne & Kawahara, 2002) of the newest samples of each frame: Hz, NaN when unpitched.

    Picks the shortest repeat length that fits well, which is what keeps it from jumping down an octave.
    """
    x = frames[:, -(YIN_W + TAU_MAX) :]
    n = 4096
    acf = np.fft.irfft(np.conj(np.fft.rfft(x[:, :YIN_W], n)) * np.fft.rfft(x, n), n)[:, : TAU_MAX + 1]
    cs = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x**2, axis=1)], axis=1)
    taus = np.arange(TAU_MAX + 1)
    d = cs[:, YIN_W : YIN_W + 1] + (cs[:, taus + YIN_W] - cs[:, taus]) - 2 * acf
    d[:, 0] = 0
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / (np.cumsum(d[:, 1:], axis=1) + 1e-12)
    dip = (cmnd[:, 1:-1] < YIN_THRESH) & (cmnd[:, 1:-1] <= cmnd[:, 2:]) & (taus[1:-1] >= TAU_MIN)
    found = dip.any(1)
    tau = dip.argmax(1) + 1
    rows = np.arange(len(x))
    c0, c1, c2 = cmnd[rows, tau - 1], cmnd[rows, tau], cmnd[rows, tau + 1]
    denom = c0 - 2 * c1 + c2
    shift = np.where(denom > 0, 0.5 * (c0 - c2) / np.where(denom > 0, denom, 1), 0)
    f0 = SR / (tau + np.clip(shift, -0.5, 0.5))
    return np.where(found, f0, np.nan).astype(np.float32)


def cents_off(you, him, fold):
    """Signed cents from his pitch to yours; with fold, octaves don't count (an octave off = 0)."""
    err = 1200 * np.log2(you / him)
    return ((err + 600) % 1200) - 600 if fold else err


HARMONY = (300, 400, 500)  # folded into one octave: minor 3rd / major 6th, major 3rd / minor 6th, 4th / 5th


def in_harmony(you, him, tol, octave=False):
    """True where you are within tol cents of a consonant interval (3rd, 4th, 5th, 6th, any octave) from him.
    With octave, whole octaves away also count (used when octaves are not counted as a match)."""
    d = np.abs(cents_off(you, him, True))
    return np.min([np.abs(d - h) for h in HARMONY + ((0,) if octave else ())], axis=0) <= tol


class Reference:
    """Spectrogram columns, envelopes and pitch of the original vocal; column i ends at song sample i * HOP."""

    def __init__(self, prefix):
        cache = prefix + "_shape.npz"
        if os.path.exists(cache) and "f0" not in np.load(cache).files:
            os.remove(cache)  # made before pitch was added
        if not os.path.exists(cache):
            print("building reference (one time, ~15 s)...")
            self._build(prefix, cache)
        d = np.load(cache)
        self.spec, self.env, self.on, self.f0 = d["spec"], d["env"], d["on"], d["f0"]

    @staticmethod
    def _build(prefix, cache):
        x, sr = sf.read(prefix + ".wav", dtype="float64", always_2d=True)
        if sr != SR:
            raise SystemExit(f"expected {SR} Hz, got {sr}")
        x = np.r_[np.zeros(WIN), x.mean(1)]
        n = (len(x) - WIN) // HOP + 1
        frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
        spec = np.zeros((n, NB), np.float16)
        env = np.zeros((n, NB), np.float16)
        f0 = np.zeros(n, np.float32)
        level = np.zeros(n)
        for i in range(0, n, 256):
            s, e, lv = shapes(frames[i : i + 256])
            spec[i : i + 256], env[i : i + 256], level[i : i + 256] = s, e, lv
            f0[i : i + 256] = yin(frames[i : i + 256])
        on = level > max(np.percentile(level, 95) - 35, SILENCE_DB)
        f0[~on] = np.nan
        np.savez_compressed(cache, spec=spec, env=env, on=on, f0=f0)

    def window(self, end_idx, n):
        """Columns end_idx-n+1 .. end_idx; out-of-range or silent columns are marked off (pitch NaN)."""
        idx = np.arange(end_idx - n + 1, end_idx + 1)
        ok = (idx >= 0) & (idx < len(self.on))
        safe = np.clip(idx, 0, len(self.on) - 1)
        return (self.spec[safe].astype(np.float32), self.env[safe].astype(np.float32), self.on[safe] & ok,
                np.where(ok, self.f0[safe], np.nan))

    def pitch_range(self):
        """Display range for the pitch panel: his range, plus an octave below and a bit above."""
        f = self.f0[np.isfinite(self.f0)]
        if len(f) < 10:
            return 70.0, 800.0
        return max(55.0, np.percentile(f, 2) / 2.1), min(1400.0, np.percentile(f, 98) * 1.35)


class Engine:
    """Turns mic samples into spectrogram columns, one per HOP, kept for the last HISTORY_S seconds."""

    def __init__(self):
        self.ring = np.zeros(RING, dtype=np.float32)
        self.written = 0
        self.done = None
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        """Forget the scrolling history (on song change)."""
        self.spec = np.zeros((COLS, NB), np.float32)
        self.env = np.zeros((COLS, NB), np.float32)
        self.on = np.zeros(COLS, bool)
        self.f0 = np.full(COLS, np.nan, np.float32)

    def write(self, block):
        with self.lock:
            i = self.written % RING
            k = min(len(block), RING - i)
            self.ring[i : i + k] = block[:k]
            self.ring[: len(block) - k] = block[k:]
            self.written += len(block)

    def _snapshot(self):
        with self.lock:
            end = self.written
            return np.roll(self.ring, -(end % RING)).astype(np.float64), end

    def update(self):
        """Add every column whose audio has fully arrived. Returns how many were added."""
        x, end = self._snapshot()
        if self.done is None:
            self.done = end - end % HOP
            return 0
        k = (end - self.done) // HOP
        if k <= 0:
            return 0
        if k > COLS:  # fell far behind: skip ahead
            self.done += (k - COLS) * HOP
            k = COLS
        ends = self.done + HOP * np.arange(1, k + 1) - (end - RING)  # positions in the snapshot
        frames = np.stack([x[e - WIN : e] for e in ends])
        s, e, level = shapes(frames)
        on = level > SILENCE_DB
        self.spec = np.r_[self.spec[k:], s]
        self.env = np.r_[self.env[k:], e]
        self.on = np.r_[self.on[k:], on]
        self.f0 = np.r_[self.f0[k:], np.where(on, yin(frames), np.nan)].astype(np.float32)
        self.done += k * HOP
        return k


def average_shape(spec, env, on):
    """Mean spikes and envelope over the 'on' columns, or None if too few."""
    if on.sum() < 2:
        return None
    return spec[on].mean(0), env[on].mean(0)


class Player:
    """Plays the current song and reports the position being heard.

    Demo mode plays nothing aloud and instead feeds the song's vocal to the engine as if it were the mic.
    """

    def __init__(self, engine=None, demo=False):
        self.audio = np.zeros((0, 2), np.float32)
        self.vocal = None  # mono vocal fed to the engine in demo mode
        self.sung = None  # stereo separated vocal, subtracted from the song when the singer is muted
        self.mute_singer = False
        self.sung_path = None
        self.pos = 0
        self.playing = False
        self.engine, self.demo = engine, demo
        device = sd.query_hostapis(wasapi_index())["default_output_device"]
        self.stream = sd.OutputStream(device=device, samplerate=SR, channels=2, blocksize=BLOCK, latency="low",
                                      callback=self._cb, **wasapi_opts())

    def load(self, song_wav, vocal_wav=None):
        audio, sr = sf.read(song_wav, dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"expected {SR} Hz, got {sr}")
        self.playing = False
        self.audio, self.vocal, self.sung, self.sung_path, self.pos = audio, None, None, None, 0
        self.load_vocal(vocal_wav)

    def load_vocal(self, vocal_wav):
        """Load the separated vocal (if it exists yet) for muting the singer, and for demo mode."""
        if not (vocal_wav and os.path.exists(vocal_wav)):
            return
        sung = sf.read(vocal_wav, dtype="float32", always_2d=True)[0][: len(self.audio), :2]
        if sung.shape[1] == 1:
            sung = np.repeat(sung, 2, axis=1)
        self.vocal = sung.mean(1) if self.demo else None
        self.sung, self.sung_path = sung, vocal_wav

    def _cb(self, out, frames, _time, _status):
        out.fill(0)
        if not self.playing:
            return
        pos = self.pos
        if self.demo:
            if self.vocal is not None:
                self.engine.write(self.vocal[pos : pos + frames])
        else:
            chunk = self.audio[pos : pos + frames]
            out[: len(chunk)] = chunk
            sung = self.sung
            if self.mute_singer and sung is not None:  # instrumental = the song minus the separated vocal
                s = sung[pos : pos + len(chunk)]
                out[: len(s)] -= s
        self.pos = pos + frames
        if self.pos >= len(self.audio):
            self.pos, self.playing = len(self.audio), False

    @property
    def duration(self):
        return len(self.audio) / SR

    def seconds(self):
        return max(0.0, self.pos / SR - (self.stream.latency if self.playing else 0.0))

    def seek(self, s):
        self.pos = int(np.clip(s, 0, self.duration) * SR)

    def skip(self, s):
        self.seek(self.pos / SR + s)

    def toggle(self):
        if not self.playing and self.pos >= len(self.audio):
            self.pos = 0  # pressing play at the end starts over
        self.playing = not self.playing and len(self.audio) > 0


def wasapi_index():
    for i, api in enumerate(sd.query_hostapis()):
        if "WASAPI" in api["name"]:
            return i
    raise SystemExit("WASAPI not found")


def wasapi_opts():
    return {"extra_settings": sd.WasapiSettings(auto_convert=True)}


def find_mic(name):
    """The input whose name contains `name`; otherwise Windows' default mic (e.g. on a friend's PC)."""
    api = wasapi_index()
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d["max_input_channels"] > 0 and name.lower() in d["name"].lower():
            return i
    default = sd.query_hostapis(api)["default_input_device"]
    if default < 0:
        raise SystemExit("no microphone found")
    print(f"no mic named {name!r}; using the default: {sd.query_devices(default)['name']}")
    return default


class Recorder:
    """Records the mic while the song plays, lined up with what you heard, then mixes it into the song."""

    RESYNC = SR // 10  # re-anchor only if the song jumped (seek) by more than 0.1 s

    def __init__(self, player):
        self.player = player
        self.active = False
        self.blocks = []
        self.in_latency = 0.0
        self.voice_db = 0.0  # your voice in the saved take, relative to the automatic level
        self.next = None  # where the next mic block goes, while a run is continuous

    def start(self):
        self.blocks = []
        self.next = None
        self.active = True

    def feed(self, block):
        """Called from the mic callback. The first block of a run is placed at the song position you were hearing;
        the rest follow end to end. (Placing every block by the player position left 256-sample holes and
        overlaps, because that position moves in output-sized jumps: it made the voice sound raspy.)"""
        p = self.player
        if not (self.active and p.playing):
            self.next = None  # paused: start a new run when playback resumes
            return
        heard = p.pos - int((p.stream.latency + self.in_latency) * SR) - len(block)
        if self.next is None or abs(heard - self.next) > self.RESYNC:
            self.next = heard
        self.blocks.append((self.next, block.copy()))
        self.next += len(block)

    def seconds(self):
        return sum(len(b) for _, b in self.blocks) / SR

    def stop(self, song):
        """Stop and save '<song> <time>.wav': the instrumental (song minus the singer) plus you. Returns its path or None."""
        self.active = False
        blocks, self.blocks = self.blocks, []
        if not blocks:
            return None
        audio = self.player.audio
        start = max(0, min(p for p, _ in blocks))
        end = min(len(audio), max(p + len(b) for p, b in blocks))
        if end - start < SR // 2:
            return None
        voice = np.zeros(end - start, np.float32)
        for p, b in blocks:
            a, z = max(p, start), min(p + len(b), end)
            if z > a:
                voice[a - start : z - start] = b[a - p : z - p]
        song_part = audio[start:end]
        try:  # instrumental = the song minus the singer's separated vocal
            sung, _ = sf.read(songs.reference_prefix(song) + ".wav", dtype="float32", always_2d=True,
                              start=start, stop=end)
            song_part = song_part[: len(sung)] - sung[:, :2]
            voice = voice[: len(sung)]
        except Exception:
            pass  # no vocal file: fall back to the full song
        loud = np.abs(voice) > 0.01
        v_rms = np.sqrt((voice[loud] ** 2).mean()) if loud.any() else 0.0
        s_rms = np.sqrt((song_part**2).mean())
        gain = np.clip(1.2 * s_rms / v_rms, 0.5, 30) if v_rms > 0 else 1.0  # voice a little above the song
        gain *= 10 ** (self.voice_db / 20)  # the Voice slider next to Record
        mix = song_part + (voice * gain)[:, None]
        mix *= min(1.0, 0.98 / max(np.abs(mix).max(), 1e-9))
        folder = os.path.join(HERE, "recordings")
        os.makedirs(folder, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H-%M-%S")
        mix_path = os.path.join(folder, f"{song} {stamp}.wav")
        sf.write(mix_path, mix, SR)
        return mix_path


def color_for(diff):
    return "#4caf50" if abs(diff) < 3 else ("#e0584f" if diff > 0 else "#4f8fe0")


def magma_lut():
    from matplotlib import colormaps

    return (colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


class View:
    W, H = 1240, 760
    L, R = 60, 1020
    TUNER = (1050, 1220)  # x span of the tuner column
    MID = 540
    SPEC = (60, 220)
    PITCH = (266, 456)
    SHAPE = (502, 722)
    MODES = ("Overlay", "Side by side", "Difference")
    TOL_MIN, TOL_MAX, TOL_DEFAULT = 10, 150, 50  # cents; 50 suits a trained singer, 100-150 a beginner
    HARM_MIN, HARM_MAX, HARM_DEFAULT = 10, 100, 25  # above 50 the harmony windows overlap; very forgiving
    SCORE_COLS = 600  # easy score covers the last 10 s of singing together
    FLOOR, TOP = -30.0, 22.0  # dB range of the shape panel
    DIFF_RANGE = 15.0
    NBARS = 50
    BG = (21, 23, 28)

    def __init__(self, root, engine, player, song=None, shots=None, recorder=None):
        self.root, self.engine, self.player, self.recorder = root, engine, player, recorder
        self.ref, self.song, self.busy = None, None, False
        self.jobs = queue.Queue()
        root.configure(bg="#15171c")
        self._build_controls()
        self.c = c = tk.Canvas(root, width=self.W, height=self.H, bg="#15171c", highlightthickness=0)
        c.pack()
        self.lut = magma_lut()
        self.show_spikes = True
        self.gap = None
        self.scores = collections.deque(maxlen=self.SCORE_COLS)  # (within tolerance?, |cents|) per column sung together
        self.prange = (70.0, 800.0)
        self.frame_ms = 0.0
        self.ticks = 0
        root.title("Pitch Trace live")
        self.spans_spec = ((self.L, self.MID - 10), (self.MID + 10, self.R))
        self.imgs = [c.create_image(s[0], self.SPEC[0], anchor="nw") for s in self.spans_spec]
        self.photos = [None, None, None]
        self.pitch_img = c.create_image(self.L, self.PITCH[0], anchor="nw")
        self.pitch_readout = c.create_text(self.R, self.PITCH[0] - 12, anchor="e", fill="#edeff3",
                                           font=("Consolas", 11), text="")
        self.shape_readout = c.create_text(self.R, self.SHAPE[0] - 12, anchor="e", fill="#edeff3",
                                           font=("Consolas", 11), text="")
        self._build_tuner()
        self.ref_fill = c.create_polygon(0, 0, 0, 0, fill="#59606e", outline="")
        self.you_fill = c.create_polygon(0, 0, 0, 0, fill="#c97a2b", outline="")
        self.ref_spk = c.create_line(0, 0, 0, 0, fill="#9aa0ac", width=1)
        self.you_spk = c.create_line(0, 0, 0, 0, fill="#a86a2c", width=1)
        self.you_env = c.create_line(0, 0, 0, 0, fill="#f2a154", width=3, smooth=True)
        self.bars = [c.create_rectangle(0, 0, 0, 0, outline="", fill="#4caf50") for _ in range(self.NBARS)]
        self.readout = c.create_text(self.R, 16, anchor="e", fill="#edeff3", font=("Consolas", 12), text="")
        self.buttons = []
        for i, name in enumerate(self.MODES):
            b = c.create_text(self.L + i * 115, 16, anchor="w", font=("Segoe UI", 11), text=f"{i + 1} {name}")
            c.tag_bind(b, "<Button-1>", lambda _e, m=i: self.set_mode(m))
            root.bind(str(i + 1), lambda _e, m=i: self.set_mode(m))
            self.buttons.append(b)
        root.bind("s", lambda _e: self._toggle_spikes())
        root.bind("o", lambda _e: self._toggle_fold())
        root.bind("m", lambda _e: self._toggle_mute())
        root.bind("[", lambda _e: self._step_tol(-1))
        root.bind("]", lambda _e: self._step_tol(1))
        root.bind("<space>", lambda _e: self._pause())
        root.bind("<Left>", lambda _e: player.skip(-5))
        root.bind("<Right>", lambda _e: player.skip(5))
        self._draw_spec_grid()
        self._draw_pitch_grid()
        self.set_mode(0)
        self._refresh_songs(song)
        self.tick()
        if shots:
            self._schedule_shots(shots)

    # ---- controls -------------------------------------------------------------------------------

    def _build_controls(self):
        bg, fg, dim = "#15171c", "#edeff3", "#a7adb8"
        btn = dict(bg="#2c2f38", fg=fg, activebackground="#3a3e4a", activeforeground=fg, relief="flat",
                   padx=10, pady=3, font=("Segoe UI", 10), takefocus=0, cursor="hand2")
        row1 = tk.Frame(self.root, bg=bg, padx=self.L - 4, pady=6)
        row1.pack(fill="x")
        tk.Label(row1, text="Song", bg=bg, fg=dim, font=("Segoe UI", 10)).pack(side="left")
        self.picker = ttk.Combobox(row1, state="readonly", width=30, font=("Segoe UI", 10))
        self.picker.pack(side="left", padx=(6, 8))
        self.picker.bind("<<ComboboxSelected>>", lambda _e: self._pick())
        self.add_btn = tk.Button(row1, text="Add song...", command=self._add_song, **btn)
        self.add_btn.pack(side="left")
        self.lead_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row1, text="Lead only", variable=self.lead_var, command=self._lead_changed,
                       bg=bg, fg=fg, selectcolor="#2c2f38", activebackground=bg, activeforeground=fg,
                       font=("Segoe UI", 10), takefocus=0, cursor="hand2").pack(side="left", padx=(10, 0))
        def slider(label, lo, hi, start, command):
            tk.Label(row1, text="c", bg=bg, fg=dim, font=("Segoe UI", 10)).pack(side="right")
            s = tk.Scale(row1, from_=lo, to=hi, resolution=5, orient="horizontal", length=130, showvalue=1,
                         command=command, bg=bg, fg=fg, troughcolor="#2c2f38", activebackground="#f2a154",
                         highlightthickness=0, bd=0, sliderlength=14, takefocus=0, font=("Consolas", 9))
            s.set(start)
            s.pack(side="right", padx=(0, 2))
            tk.Label(row1, text=label, bg=bg, fg=dim, font=("Segoe UI", 10)).pack(side="right", padx=(12, 4))
            return s

        self.tol, self.harm_tol = self.TOL_DEFAULT, self.HARM_DEFAULT
        self.harm_slider = slider("Harmony ±", self.HARM_MIN, self.HARM_MAX, self.HARM_DEFAULT, self._set_harm)
        self.tol_slider = slider("Match ±", self.TOL_MIN, self.TOL_MAX, self.TOL_DEFAULT, self._set_tol)
        self.fold = True
        self.fold_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row1, text="Octave = match", variable=self.fold_var, command=self._fold_changed,
                       bg=bg, fg=fg, selectcolor="#2c2f38", activebackground=bg, activeforeground=fg,
                       font=("Segoe UI", 10), takefocus=0, cursor="hand2").pack(side="right", padx=(12, 0))
        self.status = tk.Label(row1, text="", bg=bg, fg="#f2a154", font=("Segoe UI", 10))
        self.status.pack(side="left", padx=12)

        row2 = tk.Frame(self.root, bg=bg, padx=self.L - 4, pady=2)
        row2.pack(fill="x")
        tk.Button(row2, text="|<", command=lambda: self.player.seek(0), **btn).pack(side="left")
        tk.Button(row2, text="<< 5s", command=lambda: self.player.skip(-5), **btn).pack(side="left", padx=(4, 0))
        self.play_btn = tk.Button(row2, text="Play", width=6, command=self._pause, **btn)
        self.play_btn.pack(side="left", padx=4)
        tk.Button(row2, text="5s >>", command=lambda: self.player.skip(5), **btn).pack(side="left")
        self.mute_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row2, text="Mute singer", variable=self.mute_var, command=self._mute_changed,
                       bg=bg, fg=fg, selectcolor="#2c2f38", activebackground=bg, activeforeground=fg,
                       font=("Segoe UI", 10), takefocus=0, cursor="hand2").pack(side="left", padx=(10, 0))
        tk.Button(row2, text="Recordings", command=self._open_recordings, **btn).pack(side="right")
        self.rec_btn = tk.Button(row2, text="Record", width=11, command=self._toggle_record, **btn)
        self.rec_btn.pack(side="right", padx=(8, 4))
        tk.Label(row2, text="dB", bg=bg, fg=dim, font=("Segoe UI", 10)).pack(side="right")
        self.voice_slider = tk.Scale(
            row2, from_=-12, to=30, resolution=1, orient="horizontal", length=140, showvalue=1,
            command=self._set_voice_db, bg=bg, fg=fg, troughcolor="#2c2f38", activebackground="#f2a154",
            highlightthickness=0, bd=0, sliderlength=14, takefocus=0, font=("Consolas", 9))
        self.voice_slider.set(0)
        self.voice_slider.pack(side="right", padx=(0, 2))
        tk.Label(row2, text="Voice", bg=bg, fg=dim, font=("Segoe UI", 10)).pack(side="right", padx=(8, 4))
        self.clock = tk.Label(row2, text="0:00 / 0:00", bg=bg, fg=fg, font=("Consolas", 11), width=13)
        self.clock.pack(side="left", padx=8)
        self.dragging = False
        self.seek = tk.Scale(row2, from_=0, to=1, orient="horizontal", resolution=0.1, showvalue=0, bg=bg,
                             troughcolor="#2c2f38", activebackground="#f2a154", highlightthickness=0, bd=0,
                             sliderlength=14, takefocus=0, length=80)  # small minimum; it stretches to fill
        self.seek.pack(side="left", fill="x", expand=True)
        self.seek.bind("<ButtonPress-1>", lambda _e: setattr(self, "dragging", True))
        self.seek.bind("<ButtonRelease-1>", self._seek_release)

    def _toggle_mute(self):
        self.mute_var.set(not self.mute_var.get())
        self._mute_changed()

    def _mute_changed(self):
        self.player.mute_singer = self.mute_var.get()
        if self.player.mute_singer and self.player.sung is None and self.song:
            self.status.configure(text="The singer can be muted once the vocal has been separated")

    def _lead_changed(self):
        """Compare against the lead singer only (backing vocals stay in the instrumental), or the full vocal."""
        on = self.lead_var.get()
        if self.busy and not on and self.song and songs.uses_lead(self.song):  # unticked during the split: stop it
            songs.set_use_lead(self.song, False)
            if songs.cancel_lead():
                self.status.configure(text="Cancelling Lead only...")
            else:  # the split already finished and the lead is being analyzed: let that finish
                songs.set_use_lead(self.song, True)
                self.lead_var.set(True)
                self.status.configure(text="Almost done: untick again in a moment")
            return
        if not self.song or self.busy:
            self.lead_var.set(not on)
            self.status.configure(text="Wait for the current song to finish preparing" if self.busy else "")
            return
        if on and not songs.lead_available():
            self.lead_var.set(False)
            self.status.configure(text="Lead only is not installed: run SetupLead.bat once")
            return
        songs.set_use_lead(self.song, on)
        self._load(self.song)

    def _seek_release(self, _e):
        self.player.seek(self.seek.get())
        self.dragging = False

    def _refresh_songs(self, select=None):
        names = songs.list_songs()
        self.picker["values"] = names
        if not names:
            self.status.configure(text="No songs yet: click Add song...")
            return
        name = select if select in names else (self.song if self.song in names else names[0])
        self.picker.set(name)
        if name != self.song:
            self._load(name)

    def _pick(self):
        self.c.focus_set()  # keep arrow keys and space for the player, not the list
        if self.picker.get() != self.song:
            self._load(self.picker.get())

    def _load(self, name):
        if self.busy:
            self.picker.set(self.song or "")
            self.status.configure(text="Wait for the current song to finish preparing")
            return
        self._stop_recording()  # save a take before switching songs
        self.player.playing = False
        self.song, self.ref = name, None
        self.lead_var.set(songs.uses_lead(name))
        self.engine.clear()
        self.scores.clear()
        try:
            self.player.load(songs.song_path(name), songs.reference_prefix(name) + ".wav")
        except Exception as exc:  # unreadable file: say so instead of crashing
            self.status.configure(text=f"Could not load {name}: {exc}")
            return
        self.seek.configure(to=max(self.player.duration, 0.1))
        self._run_job(name, None)

    def _add_song(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            title="Add a song", filetypes=[("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a *.aiff"), ("All files", "*.*")])
        if path:
            self.player.playing = False
            self._run_job(None, path)

    def _run_job(self, name, new_path):
        """In the background: import (if new), separate vocals (if needed), analyze; then hand the result back."""
        self.busy = True
        self.add_btn.configure(state="disabled")

        def work():
            try:
                n = name
                if new_path:
                    self.jobs.put(("status", f"Importing {os.path.basename(new_path)}..."))
                    n = songs.import_song(new_path)
                if not songs.is_ready(n):
                    self.jobs.put(("status", f"Separating the vocal from {n} (about 1 min per 4 min of song)..."))
                    songs.separate(n)
                note = ""
                if songs.uses_lead(n) and not songs.has_lead(n):
                    self.jobs.put(("status", f"Splitting the lead singer of {n} from the backing vocals "
                                             "(a few minutes; the first time also downloads the model)..."))
                    try:
                        songs.separate_lead(n)
                    except Exception as exc:  # keep the song usable with the full vocal
                        songs.set_use_lead(n, False)
                        note = str(exc) if "cancelled" in str(exc) else f"{exc}. Using the full vocal."
                prefix = songs.reference_prefix(n)
                if not os.path.exists(prefix + "_shape.npz"):
                    self.jobs.put(("status", f"Analyzing the vocal of {n}..."))
                self.jobs.put(("done", n, Reference(prefix), bool(new_path), note))
            except Exception as exc:
                self.jobs.put(("error", str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def _poll_jobs(self):
        while not self.jobs.empty():
            msg = self.jobs.get()
            if msg[0] == "status":
                self.status.configure(text=msg[1])
                continue
            self.busy = False
            self.add_btn.configure(state="normal")
            if msg[0] == "error":
                self.status.configure(text=msg[1])
            elif msg[3]:  # a newly added song: switch to it
                self.status.configure(text="")
                self._refresh_songs(msg[1])
            elif msg[1] == self.song:
                self.ref = msg[2]
                self.prange = self.ref.pitch_range()
                self._draw_pitch_grid()
                self.scores.clear()
                want = songs.reference_prefix(self.song) + ".wav"
                if self.player.sung_path != want:  # vocal just separated or split: use it for muting (and demo)
                    self.player.load_vocal(want)
                self.lead_var.set(songs.uses_lead(self.song))
                self.status.configure(text=msg[4])

    def _update_controls(self):
        p = self.player
        self.play_btn.configure(text="Pause" if p.playing else "Play")
        if self.recorder is not None and self.recorder.active:
            s = int(self.recorder.seconds())
            self.rec_btn.configure(text=f"Stop rec {s // 60}:{s % 60:02d}", bg="#8a2b2b")
        else:
            self.rec_btn.configure(text="Record", bg="#2c2f38")
        t, d = p.seconds(), p.duration
        self.clock.configure(text=f"{int(t) // 60}:{int(t) % 60:02d} / {int(d) // 60}:{int(d) % 60:02d}")
        if not self.dragging:
            self.seek.set(t)

    def _pause(self):
        self.player.toggle()

    def _set_voice_db(self, value):
        if self.recorder is not None:  # applied when the take is saved, so it can be changed mid-take
            self.recorder.voice_db = float(value)

    def _toggle_spikes(self):
        self.show_spikes = not self.show_spikes

    def _toggle_fold(self):
        self.fold_var.set(not self.fold_var.get())
        self._fold_changed()

    def _fold_changed(self):
        self.fold = self.fold_var.get()
        self.scores.clear()

    def _step_tol(self, step):
        self.tol_slider.set(int(np.clip(self.tol + 5 * step, self.TOL_MIN, self.TOL_MAX)))

    # ---- tuner -----------------------------------------------------------------------------------

    def _build_tuner(self):
        c = self.c
        x0, x1 = self.TUNER
        mid = (x0 + x1) / 2
        c.create_rectangle(x0, self.SPEC[0] - 20, x1, self.SHAPE[1], outline="#2c2f38")
        c.create_text(mid, self.SPEC[0], fill="#a7adb8", text="TUNER (your mic)")
        self.t_note = c.create_text(mid, self.SPEC[0] + 70, fill="#edeff3", font=("Segoe UI", 44, "bold"), text="--")
        self.t_hz = c.create_text(mid, self.SPEC[0] + 125, fill="#a7adb8", font=("Consolas", 12), text="")
        y, self.t_y = self.SPEC[0] + 180, self.SPEC[0] + 180
        self.t_x = (x0 + 12, x1 - 12)
        span = self.t_x[1] - self.t_x[0]
        c.create_rectangle(mid - span * 0.1, y - 14, mid + span * 0.1, y + 14, fill="#1f3a24", outline="")  # ±10 c
        c.create_line(self.t_x[0], y, self.t_x[1], y, fill="#4a4f5c", width=2)
        for cents in (-50, -25, 0, 25, 50):
            x = mid + cents / 50 * span / 2
            c.create_line(x, y - (14 if cents == 0 else 8), x, y + (14 if cents == 0 else 8), fill="#6c7280")
        c.create_text(self.t_x[0], y + 26, anchor="w", fill="#6c7280", text="flat")
        c.create_text(self.t_x[1], y + 26, anchor="e", fill="#6c7280", text="sharp")
        self.t_needle = c.create_line(0, 0, 0, 0, fill="#f2a154", width=4)
        self.t_cents = c.create_text(mid, y + 50, fill="#edeff3", font=("Consolas", 12), text="")

    def _draw_tuner(self, f0):
        recent = f0[-4:]
        recent = recent[np.isfinite(recent)]
        c = self.c
        if len(f0) == 0 or not np.isfinite(f0[-1]) or len(recent) < 2:
            c.itemconfigure(self.t_note, text="--", fill="#6c7280")
            c.itemconfigure(self.t_hz, text="")
            c.itemconfigure(self.t_cents, text="")
            c.coords(self.t_needle, 0, 0, 0, 0)
            return
        f = float(np.median(recent))
        exact = 69 + 12 * np.log2(f / 440)
        midi = int(round(exact))
        cents = (exact - midi) * 100
        good = abs(cents) <= 10
        c.itemconfigure(self.t_note, text=f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}", fill="#4caf50" if good else "#edeff3")
        c.itemconfigure(self.t_hz, text=f"{f:.1f} Hz")
        word = "in tune" if good else ("sharp" if cents > 0 else "flat")
        c.itemconfigure(self.t_cents, text=f"{cents:+.0f} c  {word}")
        mid = sum(self.t_x) / 2
        x = mid + cents / 50 * (self.t_x[1] - self.t_x[0]) / 2
        c.coords(self.t_needle, x, self.t_y - 18, x, self.t_y + 18)
        c.itemconfigure(self.t_needle, fill="#4caf50" if good else "#f2a154")

    # ---- recording -------------------------------------------------------------------------------

    def _toggle_record(self):
        if self.recorder is None:
            self.status.configure(text="Recording needs the mic (not available in demo mode)")
            return
        if self.recorder.active:
            self._stop_recording()
        else:
            self.recorder.start()
            if not self.player.playing:
                self.player.toggle()
            self.status.configure(text="Recording. Press Stop rec to save.")

    def _stop_recording(self):
        if self.recorder is None or not self.recorder.active:
            return
        path = self.recorder.stop(self.song or "song")
        self.status.configure(text=f"Saved {os.path.basename(path)} (Recordings button opens the folder)"
                              if path else "Nothing recorded (the song has to be playing)")

    def _open_recordings(self):
        folder = os.path.join(HERE, "recordings")
        os.makedirs(folder, exist_ok=True)
        os.startfile(folder)

    def _set_harm(self, value):
        self.harm_tol = int(float(value))

    def _set_tol(self, value):
        tol = int(float(value))
        if tol != self.tol:
            self.tol = tol
            self.scores.clear()

    def _py(self, f):
        """y of pitch f inside the pitch image."""
        lo, hi = self.prange
        h = self.PITCH[1] - self.PITCH[0]
        return h - np.log(f / lo) / np.log(hi / lo) * h

    def _draw_pitch_grid(self):
        """Note lines for the current song's range (C and G labeled)."""
        c = self.c
        c.delete("pgrid")
        c.create_text(self.L, self.PITCH[0] - 12, anchor="w", fill="#a7adb8", tags="pgrid",
                      text="PITCH: white = singer | you: green = match, blue = harmony, orange = off")
        lo, hi = self.prange
        self.pitch_lines = []
        names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
        for midi in range(int(np.ceil(69 + 12 * np.log2(lo / 440))), int(69 + 12 * np.log2(hi / 440)) + 1):
            if midi % 12 not in (0, 7):
                continue
            y = float(self._py(440 * 2 ** ((midi - 69) / 12)))
            self.pitch_lines.append((y, midi % 12 == 0))
            c.create_text(self.L - 6, self.PITCH[0] + y, anchor="e", fill="#6c7280", tags="pgrid",
                          text=f"{names[midi % 12]}{midi // 12 - 1}")

    def _pitch_image(self, you, him):
        w, h = self.R - self.L, self.PITCH[1] - self.PITCH[0]
        img = Image.new("RGB", (w, h), self.BG)
        d = ImageDraw.Draw(img)
        for y, strong in getattr(self, "pitch_lines", []):
            d.line([(0, y), (w, y)], fill=(52, 56, 66) if strong else (36, 39, 47))
        colw = w / COLS
        xs = (np.arange(COLS) + 0.5) * colw
        ok = np.abs(cents_off(you, him, self.fold)) <= self.tol
        harm = ~ok & in_harmony(you, him, self.harm_tol, octave=not self.fold)
        state = np.where(ok, 2, np.where(harm, 1, 0))
        palette = ((242, 161, 84), (79, 143, 224), (76, 175, 80))  # off, harmony, match
        for f, colors in ((him, None), (you, state)):
            y = self._py(f)
            for i in range(COLS - 1):
                if np.isfinite(f[i]) and np.isfinite(f[i + 1]) and abs(np.log2(f[i + 1] / f[i])) < 0.25:
                    fill = (205, 210, 218) if colors is None else palette[colors[i + 1]]
                    d.line([(xs[i], y[i]), (xs[i + 1], y[i + 1])], fill=fill, width=2 if colors is None else 3)
        self.photos[2] = ImageTk.PhotoImage(img)
        self.c.itemconfigure(self.pitch_img, image=self.photos[2])

    def _score(self, you, him, new):
        """Add the newest columns where both of you have a pitch; return the readout text."""
        for i in range(COLS - new, COLS):
            if np.isfinite(you[i]) and np.isfinite(him[i]):
                err = abs(float(cents_off(you[i], him[i], self.fold)))
                self.scores.append((err <= self.tol, err))
        octave = "octaves ok" if self.fold else "exact octave"
        if len(self.scores) < 30:
            return f"matched --  (sing along) | {octave}"
        hits = np.mean([s[0] for s in self.scores]) * 100
        miss = np.median([s[1] for s in list(self.scores)[-120:]])
        return f"matched {hits:3.0f}% of last 10 s | typical miss {miss:3.0f} c | {octave}"

    def set_mode(self, mode):
        self.mode = mode
        for i, b in enumerate(self.buttons):
            self.c.itemconfigure(b, fill="#f2a154" if i == mode else "#6c7280")
        self.you_span = (self.L, self.MID - 10) if mode == 1 else (self.L, self.R)
        self.ref_span = (self.MID + 10, self.R) if mode == 1 else (self.L, self.R)
        self._draw_shape_grid()

    def _fy(self, f):
        """y of frequency f in the spectrograms."""
        top, bot = self.SPEC
        return bot - np.log(f / F_LO) / np.log(F_HI / F_LO) * (bot - top)

    def _draw_spec_grid(self):
        c = self.c
        c.create_text(self.L, self.SPEC[0] - 12, anchor="w", fill="#a7adb8", tags="sgrid",
                      text="YOU (last 4 s, newest at right)")
        c.create_text(self.MID + 10, self.SPEC[0] - 12, anchor="w", fill="#a7adb8", tags="sgrid",
                      text="ORIGINAL (same moments)")
        for f, label in ((100, "100"), (250, "250"), (500, "500"), (1000, "1k"), (2000, "2k"), (4000, "4k"), (8000, "8k")):
            y = self._fy(f)
            c.create_text(self.L - 6, y, anchor="e", fill="#6c7280", text=label, tags="sgrid")
            c.create_text(self.MID + 4, y, anchor="center", fill="#6c7280", text="-", tags="sgrid")

    def _draw_shape_grid(self):
        c = self.c
        c.delete("grid")
        spans = [self.you_span, self.ref_span] if self.mode == 1 else [self.you_span]
        for span in spans:
            for f in (100, 500, 1000, 2000, 4000, 8000) if self.mode == 1 else (100, 200, 500, 1000, 2000, 4000, 8000):
                x = self._ex(f, span)
                c.create_line(x, self.SHAPE[0], x, self.SHAPE[1], fill="#2c2f38", tags="grid")
                c.create_text(x, self.SHAPE[1] + 10, fill="#6c7280", text=f"{f}", tags="grid")
        text = ("MOUTH SHAPE now (Hz): orange = your humps, gray = singer's, thin = spikes (s)",
                "MOUTH SHAPE now (Hz): left = you, right = original",
                "MOUTH SHAPE now (Hz): red = too much, blue = too little, green = within 3 dB")[self.mode]
        c.create_text(self.L, self.SHAPE[0] - 12, anchor="w", fill="#a7adb8", text=text, tags="grid")
        if self.mode == 2:
            y = sum(self.SHAPE) / 2
            c.create_line(self.L, y, self.R, y, fill="#6c7280", tags="grid")
        c.tag_lower("grid")

    def _ex(self, f, span):
        return span[0] + np.log(f / F_LO) / np.log(F_HI / F_LO) * (span[1] - span[0])

    def _y(self, db):
        top, bot = self.SHAPE
        return bot - np.clip((db - self.FLOOR) / (self.TOP - self.FLOOR), 0, 1) * (bot - top)

    @staticmethod
    def _pts(xs, ys):
        pts = np.empty(len(xs) * 2)
        pts[0::2], pts[1::2] = xs, ys
        return pts.tolist()

    def _fill(self, xs, db):
        return [xs[0], self.SHAPE[1]] + self._pts(xs, self._y(db)) + [xs[-1], self.SHAPE[1]]

    def _hide(self, *items):
        for item in items:
            self.c.coords(item, 0, 0, 0, 0)

    def _spectrogram(self, spec, on, i):
        span = self.spans_spec[i]
        v = np.clip((spec - SPEC_LO) / (SPEC_HI - SPEC_LO), 0, 1)
        rgb = self.lut[(v * 255).astype(np.uint8)]  # (cols, NB, 3)
        rgb[~on] = self.BG
        img = Image.fromarray(np.ascontiguousarray(rgb.transpose(1, 0, 2)[::-1]))
        img = img.resize((span[1] - span[0], self.SPEC[1] - self.SPEC[0]), Image.BILINEAR)
        self.photos[i] = ImageTk.PhotoImage(img)
        self.c.itemconfigure(self.imgs[i], image=self.photos[i])

    def tick(self):
        t0 = time.perf_counter()
        self._poll_jobs()
        self._update_controls()
        eng = self.engine
        new = eng.update()
        if self.ref is None:
            r_spec, r_env, r_on, r_f0 = eng.spec * 0, eng.env * 0, np.zeros(COLS, bool), np.full(COLS, np.nan)
        else:
            r_spec, r_env, r_on, r_f0 = self.ref.window(int(round(self.player.seconds() * SR / HOP)), COLS)
        self._spectrogram(eng.spec, eng.on, 0)
        self._spectrogram(r_spec, r_on, 1)
        self._pitch_image(eng.f0, r_f0)
        self._draw_tuner(eng.f0)
        self.c.itemconfigure(self.pitch_readout, text=self._score(eng.f0, r_f0, new if self.player.playing else 0))
        you = average_shape(eng.spec[-SHAPE_AVG:], eng.env[-SHAPE_AVG:], eng.on[-SHAPE_AVG:])
        ref = average_shape(r_spec[-SHAPE_AVG:], r_env[-SHAPE_AVG:], r_on[-SHAPE_AVG:])
        if self.mode == 2:
            self._draw_difference(you, ref)
        else:
            self._draw_shapes(you, ref)
        if you is not None and ref is not None:
            g = float(np.abs(you[1] - ref[1])[GAP_MASK].mean())
            self.gap = g if self.gap is None else self.gap + 0.1 * (g - self.gap)
            gap = f"shape gap {self.gap:4.1f} dB (0 = same shape)"
        else:
            gap = "shape gap  --  (sing along)"
        self.frame_ms += 0.1 * ((time.perf_counter() - t0) * 1000 - self.frame_ms)
        self.ticks += 1
        self.c.itemconfigure(self.shape_readout, text=gap)
        self.c.itemconfigure(self.readout, text=f"{self.frame_ms:.0f} ms")
        self.root.after(max(1, 16 - int((time.perf_counter() - t0) * 1000)), self.tick)

    def _draw_shapes(self, you, ref):
        c = self.c
        for bar in self.bars:
            c.coords(bar, 0, 0, 0, 0)
        if ref is None:
            self._hide(self.ref_fill, self.ref_spk)
        else:
            xs = self._ex(CENTERS, self.ref_span)
            c.coords(self.ref_fill, *self._fill(xs, ref[1]))
            if self.show_spikes:
                c.coords(self.ref_spk, *self._pts(xs, self._y(ref[0])))
            else:
                self._hide(self.ref_spk)
        if you is None:
            self._hide(self.you_fill, self.you_env, self.you_spk)
            return
        xs = self._ex(CENTERS, self.you_span)
        if self.mode == 1:
            c.coords(self.you_fill, *self._fill(xs, you[1]))
            self._hide(self.you_env)
        else:
            self._hide(self.you_fill)
            c.coords(self.you_env, *self._pts(xs, self._y(you[1])))
        if self.show_spikes:
            c.coords(self.you_spk, *self._pts(xs, self._y(you[0])))
        else:
            self._hide(self.you_spk)
        c.tag_raise(self.you_spk)
        c.tag_raise(self.you_env)

    def _draw_difference(self, you, ref):
        c = self.c
        self._hide(self.ref_fill, self.ref_spk, self.you_fill, self.you_env, self.you_spk)
        mid, half = sum(self.SHAPE) / 2, (self.SHAPE[1] - self.SHAPE[0]) / 2
        step = (self.R - self.L) / self.NBARS
        if you is None or ref is None:
            for bar in self.bars:
                c.coords(bar, 0, 0, 0, 0)
            return
        diff = (you[1] - ref[1]).reshape(self.NBARS, -1).mean(1)
        for b, bar in enumerate(self.bars):
            y = mid - np.clip(diff[b] / self.DIFF_RANGE, -1, 1) * half
            c.coords(bar, self.L + b * step + 1, min(mid, y), self.L + (b + 1) * step - 1, max(mid, y))
            c.itemconfigure(bar, fill=color_for(diff[b]))

    def _schedule_shots(self, folder):
        from PIL import ImageGrab

        os.makedirs(folder, exist_ok=True)
        started = time.perf_counter()

        def grab(mode):
            self.root.update()
            r = self.root
            box = (r.winfo_rootx(), r.winfo_rooty(), r.winfo_rootx() + r.winfo_width(), r.winfo_rooty() + r.winfo_height())
            ImageGrab.grab(box).save(os.path.join(folder, f"mode{mode + 1}.png"))
            if mode + 1 < len(self.MODES):
                self.set_mode(mode + 1)
                self.root.after(1500, grab, mode + 1)
            else:
                print(f"{self.ticks / (time.perf_counter() - started):.0f} updates/s, last frame {self.frame_ms:.1f} ms")
                self.root.destroy()

        self.root.attributes("-topmost", True)
        self.root.after(5000, grab, 0)


def bench(prefix, seconds, start):
    """Feed the original vocal in as if it were the mic: timing plus a known right answer (gap should be ~0)."""
    engine = Engine()
    ref = Reference(prefix)
    x, _ = sf.read(prefix + ".wav", dtype="float32", always_2d=True)
    x = x.mean(1)
    pos = max(int(start * SR) // HOP, 3) * HOP
    engine.written = engine.done = pos - 3 * HOP  # mic sample count == song position, so columns line up exactly
    engine.write(x[pos - 3 * HOP : pos])  # 3 hops > WIN: the first compared frame is all real audio
    engine.update()
    times, gaps, cents = [], [], []
    for _ in range(int(seconds * SR / HOP)):
        engine.write(x[pos : pos + HOP])
        pos += HOP
        t0 = time.perf_counter()
        engine.update()
        times.append((time.perf_counter() - t0) * 1000)
        r_spec, r_env, r_on, r_f0 = ref.window(pos // HOP, SHAPE_AVG)
        you = average_shape(engine.spec[-SHAPE_AVG:], engine.env[-SHAPE_AVG:], engine.on[-SHAPE_AVG:])
        them = average_shape(r_spec, r_env, r_on)
        if you is not None and them is not None:
            gaps.append(np.abs(you[1] - them[1])[GAP_MASK].mean())
        if np.isfinite(engine.f0[-1]) and np.isfinite(r_f0[-1]):
            cents.append(abs(cents_off(engine.f0[-1], r_f0[-1], False)))
    t = np.array(times)
    print(f"column compute: median {np.median(t):.2f} ms, p99 {np.percentile(t, 99):.2f} ms, max {t.max():.2f} ms")
    print(f"self-match shape gap: median {np.median(gaps):.2f} dB over {len(gaps)} frames (0 = perfect)")
    print(f"self-match pitch: median {np.median(cents):.1f} cents off over {len(cents)} frames (0 = perfect)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", help="song name to open first (a folder name under songs/)")
    ap.add_argument("--mic", default="USB Audio Device")
    ap.add_argument("--start", type=float, default=0.0, help="with --shots or --bench: where to start, in seconds")
    ap.add_argument("--demo", action="store_true", help="silent: use the song's own vocal as the mic")
    ap.add_argument("--shots", help="with --demo: play, save a screenshot of each mode here, then exit")
    ap.add_argument("--bench", type=float, default=0.0, help="no audio devices: time this many seconds of the vocal")
    args = ap.parse_args()
    if args.bench:
        names = songs.list_songs()
        bench(songs.vocals_prefix(args.song if args.song in names else names[0]), args.bench, args.start)
        return
    if sys.stderr is None:  # started with pythonw (the pinned shortcut): keep messages and errors in a log
        sys.stdout = sys.stderr = open(os.path.join(HERE, "live.log"), "w", buffering=1, encoding="utf-8")
    if os.name == "nt":  # group the window with the pinned shortcut (see make_shortcut.py)
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    engine = Engine()
    root = tk.Tk()
    icon = os.path.join(HERE, "pitch-trace.ico")
    if os.path.exists(icon):
        root.iconbitmap(default=icon)
    player = Player(engine, demo=args.demo)
    recorder = None if args.demo else Recorder(player)
    view = View(root, engine, player, args.song, args.shots, recorder)
    if args.shots:
        def start_when_ready():
            if view.ref is None or player.vocal is None:
                root.after(200, start_when_ready)
                return
            player.seek(args.start)
            player.playing = True

        start_when_ready()
    if args.demo:
        with player.stream:
            root.mainloop()
        return
    def on_mic(data, *_):
        block = data[:, 0].copy()
        engine.write(block)
        recorder.feed(block)

    mic = sd.InputStream(device=find_mic(args.mic), samplerate=SR, channels=1, blocksize=BLOCK, latency="low",
                         dtype="float32", callback=on_mic, **wasapi_opts())
    recorder.in_latency = mic.latency
    with mic, player.stream:
        root.mainloop()
    if recorder.active:  # closing the window mid-take still saves it
        print("saved", recorder.stop(view.song or "song"))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--separate":  # packaged exe: vocal separation in a child process
        import separate

        separate.main(sys.argv[2], sys.argv[3])
    elif songs.FROZEN:  # no console in the packaged app: show errors in a box instead of vanishing
        try:
            main()
        except Exception:
            import traceback
            from tkinter import messagebox

            messagebox.showerror("Pitch Trace", traceback.format_exc())
    else:
        main()
