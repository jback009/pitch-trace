# Pitch Trace: notes for Claude

Sing-along app: plays a song, compares the user's mic to the original singer's separated vocal
live (pitch via YIN, vowel shape via true envelope), and records takes. Windows, Python 3.14,
Tkinter. User-facing docs: README.md. Internals: HOW_IT_WORKS.md. Keep both up to date when
behavior changes.

## Layout

- `live.py`: the app (analysis, comparison, display, controls, recording). Start: `Live.bat`.
- `songs.py`: song library. `songs/<Name>/` holds `song.wav`, `vocals.wav` (Demucs),
  `vocals_shape.npz` (cached analysis), and optionally `lead.wav`, `lead_shape.npz`, `use_lead`.
- `separate.py`: Demucs `htdemucs`, runs in `.venv` (made by `Setup.bat`).
- `separate_lead.py`: lead/backing split with the karaoke model
  `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` (audio-separator). Runs in its own
  env `.venv-lead` (made by `SetupLead.bat`), model in `models/`.
- `live_ladder.py`, `analyze.py`: old versions, not used by the app.

## Things that are easy to get wrong

- audio-separator does not install normally on Python 3.14: it is installed with `--no-deps`,
  without `diffq-fixed` (won't build, not needed), and with beartype 0.23.1 instead of its
  pinned <0.19 (the old one can't load the RoFormer model). It needs ffmpeg: a private copy from
  imageio-ffmpeg lives in `.venv-lead/Scripts/ffmpeg.exe`. See `requirements-lead.txt`.
- `songs.reference_prefix(name)` decides which vocal a song uses (lead or full). Use it, not
  `vocals_prefix`, for anything that compares against, mutes, or subtracts the singer.
- The lead split is slow (~4-5 min per minute of song on this CPU). It must stay opt-in per
  song, never automatic, and unticking must cancel it (`songs.cancel_lead`).
- `vocals.wav` is never overwritten by the lead feature.
- Headphones are assumed; the mic is matched by name ("USB Audio Device") with Windows default
  as fallback.

## State (2026-12-15)

- Lead only works on songs with a clear soloist (tested on a Viva La Vida clip). It fails on
  songs where everyone sings equally (No Cock Like Horse Cock: the lead came out nearly silent).
- Not yet tried on Looking at Me, the song the user actually wanted it for.
- Idea not built: a newer vocal model (RoFormer) instead of Demucs for songs whose processed
  vocals Demucs drops. Get Jinxed was checked and turned out fine.
- Changes from 2026-12-15 are not committed to git yet.

## What the user wants next

<!-- Write requests and context here, newest first. -->
