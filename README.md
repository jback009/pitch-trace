# Pitch Trace

Sing along to a song and see, live, how your voice compares to the original singer's.
For what happens under the hood, see [HOW_IT_WORKS.md](HOW_IT_WORKS.md).

## Technical highlights

- **Vocal separation:** [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs`) isolates the singer from any song, so you're compared against the original vocal.
- **Lead vs backing (optional):** for songs with a backing choir, a Mel-Band RoFormer karaoke model (via [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)) splits the lead singer from the backing vocals, per song.
- **Pitch tracking:** I implemented YIN (de Cheveigné & Kawahara, 2002) from the paper in vectorized NumPy. The same code runs on your mic and on the reference vocal, so any quirks of the method cancel out in the comparison.
- **Pitch scoring:** each moment is labeled a match, a harmony (3rd, 4th, 5th, or 6th in any octave), or a miss, measured in cents.
- **Vowel shape:** the spectral envelope (formants) is extracted with the true-envelope method (iterative cepstral smoothing), so you can see whether you *sound* like the singer, independent of the note.
- **Real time:** 60 analysis frames per second from mic to screen, with output and input latency compensation so the comparison and recorded takes stay aligned with playback.

**Stack:** Python, NumPy, sounddevice, Tkinter, Demucs (PyTorch), audio-separator (optional).

## Setup (once)

1. Install Python 3.14 from https://www.python.org/downloads/ and tick **Add python.exe to PATH**.
2. Double-click **Setup.bat**. It downloads about 1 GB of packages and can take a few minutes.
3. Double-click **Live.bat** to start.
4. **Wear headphones.** Otherwise the mic hears the song and the comparison is meaningless.

The first song you add also downloads the vocal-separation model (about 80 MB).

**Optional, for "Lead only":** double-click **SetupLead.bat** once. It makes a second Python
environment (`.venv-lead`, about 1 GB) for the lead/backing split. The first time you use Lead
only, it also downloads the karaoke model (about 900 MB) into `models`.

## Adding songs

Click **Add song...** and pick an audio file (mp3, wav, flac, ogg, m4a). The app pulls the vocal
out of the song automatically (about 1 minute per 4 minutes of song), then it appears in the
song list. Songs are kept in the `songs` folder.

## Songs with backing vocals: Lead only

If a song has a choir or backing singers, the separated vocal contains all of them, so the pitch
line jumps between voices and your score suffers. Tick **Lead only** (next to Add song...) for
that song:

- The first time, the app splits the lead singer from the backing vocals and saves the result.
  This is slow: about 4-5 minutes per minute of song. After that, switching is instant.
- You are then compared against the lead singer only. **Mute singer** and recordings remove only
  the lead, so the backing vocals stay in the music under you.
- The setting is remembered per song and is off by default. Untick it to go back to the full
  vocal; nothing is lost. Unticking while the split is running cancels it.
- It doesn't help when every voice is equal (a group singing together with no soloist): the model
  finds no lead and the result comes out nearly empty. Leave it off for those songs.

To listen to what was separated, open the song's folder in `songs`: `vocals.wav` is the full
vocal, and `lead.wav` (if made) is the lead singer only.

## What you see

- **Spectrograms (top):** the last 4 seconds of your voice (left) and the singer's (right).
  Bright stripes are overtones; the bright areas they pass through come from your mouth and
  throat shape.
- **Pitch (middle):** the singer's pitch in white and yours on top of it.
  - Green = on the singer's note (within the **Match ±** slider).
  - Blue = in harmony with it: a 3rd, 4th, 5th or 6th away, in any octave (within the
    **Harmony ±** slider).
  - Orange = off.
  - Readouts: % of the last 10 s you matched, and your typical miss in cents
    (100 cents = one semitone).
- **Mouth shape (bottom):** the "humps" of your voice against the singer's at this moment.
  They depend on vowel and throat shape, not on the note, so they show whether you *sound*
  like the singer. "Shape gap" is the average difference in dB; lower is closer.
- **Tuner (right):** your current note, its frequency, and how sharp or flat you are.

## Controls

| Control | What it does |
|---|---|
| Play / Pause, `|<`, `<< 5s`, `5s >>`, slider | Play, restart, skip, jump anywhere |
| Match ± slider | How close counts as on pitch (10–150; 50 for a trained singer, 100–150 for a beginner) |
| Harmony ± slider | How close counts as in harmony (10–100) |
| Record / Stop rec | Records you while the song plays and saves one file: the instrumental (original singer removed) plus your voice |
| Voice slider (next to Record) | How loud your voice is in the saved take, -12 to +30 dB around the automatic level (+6 dB is about twice as loud; +20 dB puts your voice far above the music) (applied when you stop, so you can change it mid-take) |
| Recordings | Opens the folder with your takes |
| Keys 1 / 2 / 3 | Mouth shape view: overlay, side by side, difference |
| Key s | Show or hide the overtone spikes |
| Lead only checkbox | For songs with backing vocals: compare against the lead singer only (see above) |
| Mute singer checkbox, key m | Plays the instrumental (the song minus the separated vocal) so you sing alone. You're still compared to the original vocal |
| Octave = match checkbox, key o | On: singing an octave up or down counts as on pitch (green). Off: it counts as harmony (blue) |
| Keys [ and ] | Match tolerance down or up by 5 cents |
| Space, Left, Right | Play/pause, skip back or forward 5 s |

## Notes

- The mic is picked by name ("USB Audio Device"); if there isn't one, Windows' default mic is
  used. To choose another: `Live.bat --mic "part of the mic's name"`.
- Songs with two singers: the separated vocal contains both, so the pitch line follows
  whichever is louder. Lead only may help, but on duets it can treat one singer as backing in
  some places and as lead in others.
- Heavily processed vocals (chopped, pitched, vocoded) may be treated as instruments and left
  out of the separated vocal.
- Songs are not included when this is shared. Use your own copies.
