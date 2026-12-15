# How Pitch Trace works

This explains what happens under the hood. For how to use the app, see README.md.

## The big picture

1. **Adding a song** (`songs.py`): the file is converted to 44.1 kHz stereo WAV and saved as
   `songs/<Name>/song.wav`.
2. **Separating the vocal** (`separate.py`): Demucs (the `htdemucs` model, run on the CPU) splits
   the song into vocals, drums, bass and other. Only the vocal is kept, as `vocals.wav`. This is
   the one part that uses someone else's machine-learning model.
   - **Lead only (optional, per song):** for songs with heavy backing vocals, ticking "Lead only"
     runs a karaoke model (Mel-Band RoFormer, via `audio-separator`, in its own environment
     `.venv-lead`) on `vocals.wav` once and saves just the lead singer as `lead.wav`. That song is
     then compared against `lead.wav`, and muting or recording removes only the lead, so the backing
     vocals stay in the instrumental. `vocals.wav` is never changed; untick to go back. Takes about
     4-5 min per minute of song on this CPU. Songs where every voice is equal (a group singing
     together, no clear soloist) can come out nearly empty; leave Lead only off for those.
3. **Analyzing the vocal** (`live.py`, `Reference`): the vocal is cut into short overlapping
   slices and each slice is measured (below). The results are cached in `vocals_shape.npz`, so
   this happens only once per song.
4. **Live** (`live.py`, `Engine`): your mic is measured with exactly the same code, slice by
   slice, as you sing. Each of your slices is compared with the singer's slice at the same
   moment in the song.

Using the same measurement code on both sides matters: any quirk of the method affects you and
the singer equally, so it cancels out in the comparison.

## Slices

Everything is measured on slices of 2048 samples (about 46 ms), taken every 735 samples
(1/60 of a second). So there are 60 measurements per second on each side, and the screen
shows the last 4 seconds (240 slices).

Each slice is multiplied by a Hann window (a smooth fade in and out) before it is analyzed,
which stops the sharp edges of the slice from showing up as fake frequencies.

## Spectrogram (top panels)

For each slice, an FFT (Fast Fourier Transform) breaks the sound into how much of each
frequency it contains. Those amounts are converted to decibels and resampled onto 200 bins
spaced evenly on a log scale from 80 Hz to 8000 Hz, because hearing works on ratios: the step
from 100 to 200 Hz sounds as big as the step from 1000 to 2000 Hz.

Within each bin the loudest value is kept, so the narrow overtone peaks don't get averaged
away. Each column is drawn relative to its own average level, so a louder or quieter mic, or
singing louder, doesn't change the picture. Only the shape does.

## Mouth shape: the "humps" (bottom panel)

A sung note is a stack of overtones at whole multiples of the note's frequency (the thin
"spikes"). Your throat, mouth and lips act as a filter that makes some frequency regions louder
than others. That filter is the "humps", called the spectral envelope or formants. It sets the
vowel and the tone of the voice, and it barely changes when only the pitch changes. That is
why the humps stay put when you sing the same vowel higher or lower.

To get the humps from the spikes, the app uses the **true envelope** method:

1. Take the log of the spectrum.
2. Smooth it with a cepstral lifter: the log spectrum is itself Fourier-transformed, everything
   finer than about 1.5 ms (detail narrower than ~670 Hz) is thrown away, and it is transformed
   back. This removes the spike-to-spike ripple but keeps the broad humps.
3. Plain smoothing runs through the middle of the spikes, which would make the curve depend on
   how far apart the spikes are (the pitch). So the smoothing is repeated 12 times, each time
   lifting the spectrum up to the curve wherever the curve is higher. The result rides along
   the tops of the spikes.

**Shape gap** is the average distance, in dB, between your humps and the singer's from 150 Hz to
5000 Hz, averaged over the last ~80 ms and smoothed over time. Both curves are measured relative
to their own average, so overall loudness doesn't count. 0 means identical shapes.

## Pitch (middle panel and tuner)

Pitch uses **YIN** (de Cheveigné & Kawahara, 2002), written directly in the code:

1. For each possible repeat length (from 1/1000 s to 1/75 s), measure how different the sound
   is from itself shifted by that length. A sung note repeats every 1/frequency seconds, so the
   true period gives a near-zero difference.
2. Normalize those differences so that short shifts aren't unfairly favored.
3. Take the **shortest** shift whose normalized difference is below 0.2. Picking the shortest,
   rather than the overall best, is what keeps YIN from jumping down an octave: twice the true
   period also matches well, but it is longer.
4. Refine between samples with a parabola, and convert the period to Hz.

A slice gets no pitch if no shift is good enough (breath, noise, consonants) or if it is too
quiet.

On test tones from 82 to 880 Hz it found the right octave every time. On real recordings it
still makes occasional octave slips; the "Octave = match" checkbox (key `o`) makes those harmless.

### Comparing pitches

The distance between your pitch and the singer's is measured in **cents**: 1200 × log2(yours /
theirs). 100 cents is one semitone, 1200 is an octave.

- **Green (match):** the distance is within the Match ± slider. With "Octave = match" on, whole
  octaves are removed first, so singing an octave up or down counts.
- **Blue (harmony):** the distance, with octaves removed, is within the Harmony ± slider of
  300, 400 or 500 cents. Those cover the consonant intervals: a minor 3rd (300) or major 6th
  (900 = −300 after removing the octave), a major 3rd (400) or minor 6th (800), and a perfect
  4th (500) or perfect 5th (700). Intervals are equal-tempered. With "Octave = match" off, a
  whole number of octaves away (0 after removing octaves) also counts as harmony, so it shows blue
  instead of green.
- **Orange:** anything else.

The readouts:
- **Matched %:** the share of the last 10 s, counting only moments when you both have a pitch,
  that was green.
- **Typical miss:** the median distance in cents over the last ~2 s.

### Tuner

The tuner takes the median of your last 4 pitch readings (about 67 ms) to steady it, finds the
nearest equal-tempered note (A4 = 440 Hz), and shows how many cents sharp or flat you are. It
turns green within ±10 cents. It only listens to your mic.

## Timing

The song plays through Windows' WASAPI audio system in 256-sample blocks, and the player tracks
which sample it has sent. "Now" in the song is that position minus the output delay Windows
reports, which is what you are actually hearing. Your newest mic slice is compared with the
singer's slice at that moment.

## Recording

When recording starts (and again after a pause or seek), the first mic block is placed at the
song position you were hearing when you sang it: the position the player has reached, minus the
output delay (song to your ears) and the input delay (your voice to the program), both as
reported by Windows. Every block after that goes directly after the previous one. (Placing each
block by the player's position instead left tiny holes and overlaps, because that position moves
in jumps, and made the voice sound raspy.)

When you stop:
1. The blocks make up your voice track.
2. The instrumental is made by subtracting the singer's separated vocal (`vocals.wav`) from
   the song.
3. Your voice is scaled so that its loudness while singing is a little above the instrumental's,
   then raised or lowered by the "Voice" slider (in dB), added to it, and the result is scaled down if it would clip.
4. One file is saved in `recordings/`: `<song> <date time>.wav`.

If the reported delays are off on a particular PC, the voice can land slightly early or late in
the mix. Your own reaction time is not corrected for.

## Files

| File | What it is |
|---|---|
| `live.py` | The app: measurement, comparison, display, controls, recording |
| `songs.py` | The song library: import, vocal separation, folder layout |
| `separate.py` | Runs Demucs on one song |
| `separate_lead.py`, `SetupLead.bat`, `requirements-lead.txt` | The optional lead/backing split and its one-time setup |
| `share.py` | Builds the zip to send to someone (no songs, recordings or Python environment) |
| `Setup.bat`, `requirements.txt` | One-time install of Python packages |
| `Live.bat` | Starts the app |
| `songs/<Name>/` | `song.wav`, `vocals.wav`, `vocals_shape.npz` (cached analysis), `separate.log`; with Lead only also `lead.wav`, `lead_shape.npz`, `use_lead` |
| `recordings/` | Your takes |
| `live_ladder.py`, `analyze.py` | Older versions of the display and analysis, kept for reference; not used by the app |
