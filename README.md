# 🎹 HandChord Studio

Play chords with hand gestures, using image processing (MediaPipe) + machine learning (SVM / Random Forest) + a live synthesizer with a backing band.

![The HandChord Studio window: chord, piano, hand meters and clickable keys](docs/screenshot.png)

*Illustration with drawn hands; in the app you see your own camera picture.*

## Quick start

```bash
git clone https://github.com/aradrp/handchord-studio
cd handchord-studio
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Show your right hand to the camera: one finger plays C, two play F, three play G. Press `h` for help and `q` to quit. Python 3.11 or 3.12 is required.

## Features

- **Right hand:** gesture = chord, hand height = volume, **swipe = next/previous chord** (progression mode)
- **Left hand:** fingers = chord quality (plain / seventh / sus2 / sus4), **hand height = filter brightness**
- **Custom, trainable gestures** (collect your own dataset) - or no training at all with finger counting
- **Backing band:** synthesized drums + bass that follow the tempo and your chords (3 grooves, drum fills)
- **Beat sync:** chord changes land exactly on the beat
- **Smooth chords:** each chord uses the inversion closest to the previous one
- **Stereo sound** with reverb and a low-pass filter
- **Progression mode:** 6 preset progressions (pop, 50s, sad, canon, jazz ii-V-I, 12-bar blues)
- **Clear display:** amber = right hand, teal = left hand; on-screen piano, beat indicator, progression bar, clickable keys and a help screen (`h`)
- **Session export:** every performance is saved as CSV + standard MIDI file
- Arpeggio, 4 timbres, 12 keys, major/minor, stereo WAV recording, optional live MIDI output
- **Evaluation tools:** k-fold cross-validation, per-class recall, latency benchmark

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Main real-time application |
| `collect_data.py` | Collect a gesture dataset with the webcam |
| `train_model.py` | Train the model (SVM and Random Forest) |
| `evaluate_model.py` | Cross-validation, confusion matrix, latency benchmark |
| `config.py` | Gesture→chord mapping and all settings |
| `hand_features.py` | Landmark normalization, features, augmentation, finger counting |
| `classifiers.py` | ML classifier and rule-based classifier |
| `dynamic_gestures.py` | Swipe detection from the wrist trajectory |
| `progressions.py` | Preset chord progressions |
| `music.py` | Chord theory + polyphonic synthesizer |
| `backing.py` | Drums + bass generator (16-step grid) |
| `effects.py` | Reverb + low-pass filter |
| `engine.py` | Audio engine: shared clock, mixer, WAV recording |
| `session.py` | Performance log → CSV + MIDI file |
| `visuals.py` | On-screen display: chord, hand meters, piano, clickable keys, help |
| `midi_out.py` | Optional live MIDI output |
| `demo_offline.py` | Render `demo.wav` (full band) without a camera |
| `selftest.py`, `test_regressions.py` | Automated tests without a camera |

## Installation

The commands are in [Quick start](#quick-start). Python 3.11 or 3.12 is required by the pinned mediapipe and scikit-learn versions. Run every command inside the project folder (the one containing `app.py` and `requirements.txt`).

To check the installation without a camera or sound card:

```bash
python selftest.py                # chords, audio, training pipeline, app logic
python test_regressions.py        # fixed bugs, sound features, display
python demo_offline.py            # writes demo.wav so you can hear the band
```

> ⚠️ mediapipe is pinned to `0.10.21` on purpose: the app uses the legacy `mp.solutions` API, which newer releases may not have.

## Running

### With the included model (default)
```bash
python app.py
```
The repository contains a trained model, so all eight gestures work right away. If it confuses your gestures, [train it on yours](#train-your-own-gestures).

| Right hand | Chord (C major) |
|---|---|
| Fist | Silence |
| 1 finger | C (I) |
| 2 fingers | F (IV) |
| 3 fingers | G (V) |
| 4 fingers | Am (vi) |
| Open palm | Dm (ii) |
| Thumbs up | Em (iii) |
| Index + pinky | Bdim (vii) |

### Without a model
```bash
python app.py --rule-based
```
This only counts the extended fingers of the right hand, so thumbs up and index + pinky are not available.

### Left hand
| Left hand | Quality | Example on C |
|---|---|---|
| Fist / no hand | Plain | C |
| 1 finger | Seventh | Cmaj7 (on G it becomes G7) |
| 2 fingers | sus2 | Csus2 |
| 3 fingers | sus4 | Csus4 |

The thumb only counts when it is clearly stretched out, so a relaxed thumb does not change the chord.

Raise the left hand for a **bright** sound, lower it for a **darker** (filtered) sound.

### The screen
Each hand has a color: **amber** for everything the right hand controls (chord, volume) and **teal** for the left hand (chord quality, filter). In a chord name such as G7, the G comes from the right hand and the 7 from the left.

All keys and their current settings are shown at the bottom. You can also click them, which helps when the keyboard is set to a non-English layout. `h` opens a help screen with the chord of every gesture in the current key.

![Help screen with gestures and keys](docs/help.png)

### Progression mode (`p`)
Press `p`, then:
- any gesture except a fist = play the current chord of the progression (fist = mute)
- **swipe right / left** with the right hand = next / previous chord
- `n` = next preset progression

A swipe is a fast, mostly horizontal wrist movement (about 22% of the frame width in 0.35 s). A 0.7 s cooldown stops the hand's return movement from counting as a second swipe - return your hand a bit slower than the flick.

### Band and sound
| Key | What it does | At start |
|---|---|---|
| `d` / `b` | Drums / bass | off |
| `g` | Next groove: rock, disco, halftime | rock |
| `f` | **Drum fills:** a fill at the end of every 4 bars and a crash after it | off |
| `l` | **Beat sync:** while drums or bass play, a new chord waits for the next beat | off |
| `c` | **Smooth chords:** use the inversion closest to the previous chord; the bass keeps the root | off |
| `v` | Reverb | off |
| `w` | Stereo / mono | stereo |

With beat sync, the screen shows the waiting chord as "next G". Show the gesture slightly before the beat you want it on. A fist still mutes at once.

Try: `d`, `b`, `l`, `c`, `v`, then `p` and swipe through a 12-bar blues.

### All keys
| Key | Action | Key | Action |
|---|---|---|---|
| `q` | quit | `p` | progression mode |
| `k` | next key (circle of fifths) | `n` | next progression |
| `m` | major / minor | `d` | drums on/off |
| `[` `]` | octave | `b` | bass on/off |
| `a` | arpeggio | `g` | next groove |
| `t` | timbre | `v` | reverb on/off |
| `-` `=` | tempo | `s` | save session (CSV + MIDI) |
| `r` | record WAV | `l` | beat sync on/off |
| `c` | smooth chords on/off | `f` | drum fills on/off |
| `w` | stereo / mono | `h` | help screen |

Recordings go to `recordings/`, sessions to `sessions/` (also saved automatically when you quit).

### MIDI (optional)
```bash
pip install mido python-rtmidi
python app.py --list-midi
python app.py --midi --midi-port "IAC"        # or part of any port name
python app.py --midi --no-audio               # MIDI only, no built-in synth
```
macOS: IAC Driver · Windows: loopMIDI · Linux: a virtual port is created automatically. Live MIDI sends the chords only (no arpeggio, drums or bass); the exported session `.mid` contains the chords as well.

## Train your own gestures

```bash
python collect_data.py      # 1) record data with the webcam
python train_model.py       # 2) train and save the model
python evaluate_model.py    # 3) (optional) cross-validation + latency
python app.py               # 4) play; the new model is loaded automatically
```

In `collect_data.py`, `1..8` select a gesture, `SPACE` starts and stops recording, `d` deletes all samples of the selected gesture, and `q` or Ctrl+C saves and quits. The previous dataset is kept as `data/dataset.csv.bak`.

Record about 300 samples per gesture. **Move the hand closer and farther, tilt it and shift it while recording** so the model also works in positions it has not seen. Rename gestures or add your own in `config.py`.

## Settings

The most useful settings in `config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `GESTURE_DEGREES` | 8 gestures | Which gesture plays which chord |
| `VOTE_WINDOW`, `MIN_VOTES` | 7, 4 | A gesture needs 4 of the last 7 frames; lower = faster but less steady |
| `LEFT_THUMB_OPEN` | 1.4 | How far the left thumb must be stretched to count as a finger |
| `CHORD_GRID_BEATS` | 1 | Beat sync grid: 2 = half bar, 4 = bar |
| `FILL_EVERY_BARS` | 4 | How often a drum fill plays |
| `SWAP_HANDEDNESS` | `False` | Set to `True` if left and right are swapped |
| `BLOCK_SIZE` | 512 | Raise to 1024 if the audio crackles |

## How it works (for your project report)

```
Webcam → mirror flip → MediaPipe Hands (21 landmarks per hand)
   ├─ right hand → normalization → 78 features → SVM/RF → (gesture, confidence) → 7-frame voting
   │        ├→ wrist height → volume
   │        └→ wrist trajectory → SwipeDetector → next/previous chord (progression mode)
   └─ left hand  → finger counting (relaxed thumb ignored) → 7-frame voting → chord quality
                 → wrist height → filter brightness
gesture/progression + quality + key + mode → build_chord (diatonic theory)
        → AudioEngine: [ChordSynth + BackingBand] → low-pass → reverb → soft clip → speakers / WAV
        → SessionLog → CSV + MIDI      → optional live MIDI
```

**Normalization:** the wrist is moved to the origin, coordinates are divided by the wrist→middle-finger-base length (independent of camera distance and hand size), and the left hand is mirrored.

**Features (78-dimensional):** 63 coordinates + 10 fingertip-to-fingertip distances + 5 fingertip-to-wrist distances.

**Augmentation:** rotation ±25°, scale ±10%, Gaussian noise; applied to the training folds only and *after* the split (prevents data leakage).

**Dynamic gesture (swipe):** `|dx| ≥ 0.22` and `|dy| ≤ 0.6·|dx|` inside a 0.35 s window of wrist positions, plus a cooldown. It is rule-based on purpose (explainable, no extra training data); an LSTM or DTW model is the natural next step.

**Diatonic chords:** built by stacking thirds on a scale degree, so quality (maj/min/dim) and name come out of the scale automatically. `dom7` gives true dominant sevenths for the blues.

**Audio engine:** a single sample clock drives the arpeggiator, drums and bass, so everything stays in time, also when the tempo changes. With beat sync, a chord starts in the audio block that contains the beat (at most 12 ms early). Drums are synthesized (pitch-swept kick and toms, filtered-noise snare, hat and crash); the bass follows the chord root (C2-B2). The reverb is a Schroeder design (4 comb + 2 all-pass filters); with slightly different delays on the left and right; the filter is a biquad low-pass with the cutoff smoothed in the log domain. Each note has two detuned oscillators that are panned apart. The whole chain renders a 11.6 ms block in about 1 ms.

**Evaluation (`evaluate_model.py`):** k-fold cross-validation of SVM / Random Forest / k-NN where each fold is one continuous stretch of recording (neighbouring frames are near-duplicates, so shuffled folds would leak and overstate accuracy). Fewer folds hold out longer stretches and are a harder test: on the included dataset the SVM scores about 98% with `--folds 5` and about 90% with `--folds 3`, where whole hand poses are missing from training. It also reports per-class recall, a pooled confusion matrix (`models/cv_confusion_matrix.png`) and the per-hand classification latency.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open requirements file` | Your terminal is not in the project folder; `cd` into the folder that contains `requirements.txt` |
| Left and right are swapped | In `config.py` set `SWAP_HANDEDNESS = True` |
| Camera does not open | Use `--camera 1` (or 2) |
| Gestures get confused | Record more varied data; replace look-alike gestures (e.g. 3 vs 4 fingers) with distinct ones; check `confusion_matrix.png` |
| Chords change too slowly | Lower `MIN_VOTES` or `VOTE_WINDOW` in `config.py` (more responsive, less stable) |
| Swipes trigger by accident / not at all | Adjust `min_dx`, `window_s`, `cooldown_s` in `dynamic_gestures.py` |
| The left hand changes the chord by itself | Raise `LEFT_THUMB_OPEN` in `config.py` to 1.5; if a stretched thumb is missed, lower it to 1.3 |
| Audio crackles | Set `BLOCK_SIZE` to 1024; close heavy applications |
| `mp.solutions` error | The mediapipe version must be `0.10.21` (`pip install -r requirements.txt`) |
| sounddevice error on Linux | `sudo apt install libportaudio2` |

## More ideas
- LSTM / DTW for richer dynamic gestures (circle, zig-zag, two-hand pinch)
- More grooves, strumming/comping patterns
- Per-user calibration screen (reach, hand size, thresholds)
- User study: latency, accuracy under different lighting, several users, learning curve
