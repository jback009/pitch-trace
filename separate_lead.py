"""Split a separated vocal into lead and backing with a karaoke model, keeping the lead.

Usage: separate_lead.py <vocals.wav> <lead.wav>
Runs in its own environment (.venv-lead, made by SetupLead.bat), because audio-separator
does not install alongside the app's packages. The model (~900 MB) is downloaded into models/
the first time.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(sys.executable)  # .venv-lead/Scripts holds a private ffmpeg.exe
os.environ["PATH"] = SCRIPTS + os.pathsep + os.environ.get("PATH", "")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from audio_separator.separator import Separator  # noqa: E402

MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"


def main(vocals, out):
    ref, sr = sf.read(vocals, dtype="float32", always_2d=True)
    with tempfile.TemporaryDirectory() as tmp:
        sep = Separator(model_file_dir=os.path.join(HERE, "models"), output_dir=tmp, output_format="WAV")
        sep.load_model(model_filename=MODEL)
        files = sep.separate(vocals)
        lead = next(f for f in files if "(vocals)" in os.path.basename(f).lower())
        x, xsr = sf.read(os.path.join(tmp, os.path.basename(lead)), dtype="float32", always_2d=True)
    if xsr != sr:
        sys.exit(f"model wrote {xsr} Hz, expected {sr}")
    x = x[: len(ref)]
    if len(x) < len(ref):  # keep it sample-aligned with the song
        x = np.pad(x, ((0, len(ref) - len(x)), (0, 0)))
    sf.write(out, np.clip(x, -1, 1), sr)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
