"""Pull the vocal stem out of a song with Demucs (CPU). Usage: separate.py <song> <out.wav>"""
import sys

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model


def main(song, out):
    audio, sr = sf.read(song, dtype="float32", always_2d=True)
    model = get_model("htdemucs")
    if sr != model.samplerate:
        sys.exit(f"expected {model.samplerate} Hz, got {sr}")
    wav = torch.from_numpy(audio.T)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    with torch.no_grad():
        stems = apply_model(model, ((wav - mean) / std)[None], device="cpu", shifts=1, overlap=0.25, progress=True)[0]
    vocals = stems[model.sources.index("vocals")] * std + mean
    sf.write(out, np.clip(vocals.numpy().T, -1, 1), sr)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
