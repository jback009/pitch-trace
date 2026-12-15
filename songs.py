"""Song library: one folder per song under songs/.

songs/<Name>/song.wav            the full song, 44.1 kHz (what plays in your headphones)
songs/<Name>/vocals.wav          the vocal pulled out by Demucs (what you are compared against)
songs/<Name>/vocals_shape.npz    cached analysis of the vocal (rebuilt automatically if deleted)
songs/<Name>/lead.wav            optional: only the lead singer, split from vocals.wav by a karaoke model
songs/<Name>/use_lead            present = "Lead only" is on for this song: compare against lead.wav, and
                                 keep the backing vocals in the instrumental

Add songs with the "Add song" button in the app, or from a terminal:  songs.py add "C:\\path\\to\\song.mp3"
"""
import os
import shutil
import subprocess
import sys
from math import gcd

import numpy as np
import soundfile as sf

FROZEN = getattr(sys, "frozen", False)  # running as the packaged Pitch Trace.exe
HERE = os.path.dirname(sys.executable if FROZEN else os.path.abspath(__file__))
ROOT = os.path.join(HERE, "songs")
SR = 44100
PYTHON = os.path.join(HERE, ".venv", "Scripts", "python.exe")
# The packaged exe separates by running itself with --separate (see live.py main).
SEPARATE_CMD = [sys.executable, "--separate"] if FROZEN else [PYTHON, os.path.join(HERE, "separate.py")]
# The lead/backing split runs in its own environment (SetupLead.bat makes it).
LEAD_PYTHON = os.path.join(HERE, ".venv-lead", "Scripts", "python.exe")
LEAD_CMD = [LEAD_PYTHON, os.path.join(HERE, "separate_lead.py")]


def folder(name):
    return os.path.join(ROOT, name)


def song_path(name):
    return os.path.join(folder(name), "song.wav")


def vocals_prefix(name):
    return os.path.join(folder(name), "vocals")


def lead_prefix(name):
    return os.path.join(folder(name), "lead")


def lead_available():
    return not FROZEN and os.path.exists(LEAD_PYTHON)


def has_lead(name):
    return os.path.exists(lead_prefix(name) + ".wav")


def uses_lead(name):
    return os.path.exists(os.path.join(folder(name), "use_lead"))


def set_use_lead(name, on):
    flag = os.path.join(folder(name), "use_lead")
    if on:
        open(flag, "w").close()
    elif os.path.exists(flag):
        os.remove(flag)


def reference_prefix(name):
    """The vocal you are compared against and that is removed when muting or recording."""
    return lead_prefix(name) if uses_lead(name) and has_lead(name) else vocals_prefix(name)


def is_ready(name):
    return os.path.exists(vocals_prefix(name) + ".wav")


def list_songs():
    if not os.path.isdir(ROOT):
        return []
    return sorted(n for n in os.listdir(ROOT) if os.path.exists(song_path(n)))


def _safe_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    name = "".join(ch for ch in stem if ch not in '<>:"/\\|?*').strip() or "Song"
    base, k = name, 2
    while os.path.exists(folder(name)):
        name, k = f"{base} ({k})", k + 1
    return name


def import_song(path):
    """Copy a song file into the library as 44.1 kHz WAV. Returns the song's name."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if sr != SR:
        from scipy.signal import resample_poly

        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
    name = _safe_name(path)
    os.makedirs(folder(name))
    sf.write(song_path(name), np.clip(x, -1, 1), SR)
    return name


def separate(name, log=None):
    """Run Demucs on the song (about 45 s for a 4-minute song on this PC). Raises on failure."""
    out = vocals_prefix(name) + ".wav"
    tmp = out + ".part.wav"
    with open(os.path.join(folder(name), "separate.log"), "w", encoding="utf-8") as fh:
        p = subprocess.run(SEPARATE_CMD + [song_path(name), tmp], stdout=fh,
                           stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode != 0 or not os.path.exists(tmp):
        raise RuntimeError(f"separation failed, see {os.path.join(folder(name), 'separate.log')}")
    os.replace(tmp, out)


def separate_lead(name):
    """Split vocals.wav into lead and backing; keep the lead as lead.wav (a few minutes). Raises on failure."""
    if not lead_available():
        raise RuntimeError("Lead only is not installed: run SetupLead.bat once")
    out = lead_prefix(name) + ".wav"
    tmp = out + ".part.wav"
    log = os.path.join(folder(name), "separate_lead.log")
    global _lead_proc, _lead_cancelled
    _lead_cancelled = False
    with open(log, "w", encoding="utf-8") as fh:
        _lead_proc = subprocess.Popen(LEAD_CMD + [vocals_prefix(name) + ".wav", tmp], stdout=fh,
                                      stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        code = _lead_proc.wait()
        _lead_proc = None
    if _lead_cancelled:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError("Lead only cancelled")
    if code != 0 or not os.path.exists(tmp):
        raise RuntimeError(f"lead split failed, see {log}")
    os.replace(tmp, out)


_lead_proc = None
_lead_cancelled = False


def cancel_lead():
    """Stop a lead split that is running. Returns True if one was running."""
    global _lead_cancelled
    p = _lead_proc
    if p is None or p.poll() is not None:
        return False
    _lead_cancelled = True
    p.kill()
    return True


def remove(name):
    shutil.rmtree(folder(name))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        n = import_song(sys.argv[2])
        print("imported as", n, "- separating vocals...")
        separate(n)
        print("ready:", n)
    else:
        print(__doc__)
        print("songs:", ", ".join(list_songs()) or "(none)")
