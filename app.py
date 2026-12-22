#!/usr/bin/env python3
"""
HandChord Studio - play chords with hand gestures.

Right hand : gesture = chord ; hand height = volume ; swipe = next/prev chord (progression mode)
Left hand  : fingers = chord quality (0 plain, 1 seventh, 2 sus2, 3 sus4) ; hand height = filter brightness

Keys:
  q quit            k next key        m major/minor      [ ] octave
  a arpeggio        t timbre          - =  tempo
  d drums           b bass            g groove           v reverb
  p progression mode                  n next progression
  r record WAV      s save session (CSV + MIDI)
  l beat sync: chords change on the beat while drums or bass play
  c smooth chords   f drum fills        w stereo/mono      h help
"""
import argparse
import datetime
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
import numpy as np

import config
from classifiers import load_classifier
from dynamic_gestures import SwipeDetector
from engine import AudioEngine
from hand_features import count_left_fingers, landmarks_to_array
from midi_out import MidiOut
from music import CIRCLE_OF_FIFTHS, build_chord, voice_lead
from progressions import ProgressionPlayer
from session import SessionLog
from visuals import LEFT_HAND, RIGHT_HAND, Hud


WINDOW = "HandChord Studio"
MIN_HUD_WIDTH = 960        # the on-screen text needs this much room


def window_closed(name):
    """True after the user closed the window with its X button."""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


class Stabilizer:
    """Majority voting over the last few frames so the output does not jitter."""

    def __init__(self, window, min_votes, initial=None):
        self.buf = deque(maxlen=window)
        self.min_votes = min_votes
        self.value = initial

    def update(self, x):
        self.buf.append(x)
        label, count = Counter(self.buf).most_common(1)[0]
        if count >= self.min_votes:
            self.value = label
        return self.value


class HandChordApp:
    def __init__(self, args):
        self.args = args
        self.classifier = load_classifier(args.model, args.rule_based)
        self.engine = AudioEngine()
        self.synth = self.engine.synth
        self.midi = MidiOut(args.midi_port, enable=args.midi or bool(args.midi_port))
        self.stab_gesture = Stabilizer(config.VOTE_WINDOW, config.MIN_VOTES)
        self.stab_quality = Stabilizer(config.VOTE_WINDOW, config.MIN_VOTES, initial=0)
        self.swipe = SwipeDetector()
        self.prog = ProgressionPlayer()
        self.prog_mode = False
        self.log = SessionLog()

        self.key_idx, self.mode, self.octave = 0, "major", 0
        self.sounding = None          # (degree, quality, tonic, mode, octave) or None
        self.chord = None             # the chord you hear
        self.queued = None            # beat sync: the chord that starts on the next beat
        self.smooth = False           # smooth chords: use the inversion closest to the last chord
        self._last_notes = None
        self.history = deque(maxlen=8)
        self.gesture, self.conf, self.quality = None, 0.0, "triad"
        self.volume, self.fps = 0.8, 0.0
        self.rec_path = None
        self._toast, self._toast_until = "", 0.0
        self.hud = Hud()
        self._last_t = 0.0

    # ------------------------------------------------------------------
    @property
    def tonic(self):
        return CIRCLE_OF_FIFTHS[self.key_idx % 12]

    def toast(self, text, seconds=1.6):
        self._toast, self._toast_until = text, time.perf_counter() + seconds

    @property
    def toast_text(self):
        return self._toast if time.perf_counter() < self._toast_until else ""

    def _detect(self, res):
        right = left = None
        if res.multi_hand_landmarks:
            for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                label = hd.classification[0].label
                if config.SWAP_HANDEDNESS:
                    label = "Left" if label == "Right" else "Right"
                pts = landmarks_to_array(lm.landmark)
                if label == "Right":
                    right = (pts, lm)
                else:
                    left = (pts, lm)
        return right, left

    def _update_state(self, right, left, now=None):
        now = time.perf_counter() if now is None else now
        self._last_t = now
        self._start_queued_chord(now)

        # --- right hand: gesture, volume, swipe ---
        swipe = None
        if right is None:
            raw = None
            self.conf = 0.0
            self.swipe.reset()
        else:
            label, self.conf = self.classifier.predict(right[0])
            raw = label if self.conf >= config.CONF_THRESHOLD else "unknown"
            y = right[0][0, 1]
            self.volume = float(np.clip(1.0 - (y - 0.2) * (0.8 / 0.65), 0.15, 1.0))
            swipe = self.swipe.update(now, right[0][0, 0], right[0][0, 1])
        self.gesture = self.stab_gesture.update(raw)
        self.engine.set_volume(self.volume)

        if swipe and self.prog_mode:
            self.prog.step(+1 if swipe == "right" else -1)
            self.toast(f"swipe {swipe}")

        # --- left hand: quality (fingers) and brightness (height) ---
        n = count_left_fingers(left[0]) if left is not None else 0
        q = self.stab_quality.update(n)
        left_quality = config.QUALITY_BY_LEFT_FINGERS.get(q, "triad")
        if left_quality != "triad":
            self.quality = left_quality
        elif self.prog_mode and self.prog.quality:
            self.quality = self.prog.quality
        else:
            self.quality = "triad"
        if left is None:
            self.engine.fx.set_brightness(None)
        else:
            self.engine.fx.set_brightness(1.0 - (left[0][0, 1] - 0.2) / 0.65)

        # --- which chord should sound? ---
        if self.gesture == "unknown":                 # low confidence: keep what is playing
            playing = self.sounding is not None
            gesture_degree = None if self.sounding is None else self.sounding[0]
        else:
            gesture_degree = config.GESTURE_DEGREES.get(self.gesture)
            playing = gesture_degree is not None
        if self.prog_mode:
            degree = self.prog.degree if playing else None
        else:
            degree = gesture_degree

        new = None if degree is None else (degree, self.quality, self.tonic, self.mode, self.octave)
        if new != self.sounding:
            self.sounding = new
            if new is None:
                self.chord = self.queued = None
                self.engine.set_chord([])
                self.midi.all_off()
                self.log.log(now, None)
            else:
                self.queued = build_chord(new[0], new[2], new[3], new[1], new[4])
                if self.smooth:
                    self.queued = voice_lead(self.queued, self._last_notes, self.octave)
                self.engine.set_chord(self.queued.notes)
                self._start_queued_chord(now)

    def _start_queued_chord(self, now):
        """Show, log and send the queued chord as soon as the audio engine plays it."""
        if self.queued is None or self.engine.chord_pending:
            return
        self.chord, self.queued = self.queued, None
        self._last_notes = self.chord.notes
        self.midi.set_notes(self.chord.notes, int(40 + 87 * self.volume))
        if not self.history or self.history[-1] != self.chord.name:
            self.history.append(self.chord.name)
        self.log.log(now, self.chord)

    # ------------------------------------------------------------------
    def progression_names(self):
        p = self.prog.progression
        return [build_chord(d, self.tonic, self.mode, p.quality or "triad").name for d in p.degrees]

    def _draw(self, frame):
        self.hud.draw(frame, self)

    def _on_mouse(self, event, x, y, flags, param):
        """The entries at the bottom of the window can be clicked instead of using the keyboard."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.hud.help:
            self.hud.help = False
            return
        key = self.hud.key_at(x, y)
        if key:
            self._handle_key(ord(key))

    def _handle_key(self, key):
        eng, band = self.engine, self.engine.backing
        key = ord(chr(key).lower())       # keys also work with Caps Lock on
        if key == ord("k"):
            self.key_idx += 1
        elif key == ord("m"):
            self.mode = "minor" if self.mode == "major" else "major"
        elif key == ord("a"):
            self.synth.arp = not self.synth.arp
        elif key == ord("t"):
            self.synth.cycle_timbre()
        elif key == ord("["):
            self.octave = max(-1, self.octave - 1)
        elif key == ord("]"):
            self.octave = min(1, self.octave + 1)
        elif key == ord("-"):
            eng.set_bpm(eng.bpm - 5)
        elif key == ord("="):
            eng.set_bpm(eng.bpm + 5)
        elif key == ord("d"):
            band.drums_on = not band.drums_on
        elif key == ord("b"):
            band.bass_on = not band.bass_on
        elif key == ord("g"):
            band.cycle_groove()
            self.toast(f"groove: {band.groove}")
        elif key == ord("l"):
            if self.args.no_audio:
                self.toast("beat sync needs sound (not --no-audio)")
            else:
                eng.beat_sync = not eng.beat_sync
                if not eng.beat_sync:
                    self.toast("beat sync OFF")
                elif band.drums_on or band.bass_on:
                    self.toast("beat sync ON")
                else:
                    self.toast("beat sync ON: start drums (d) or bass (b)")
        elif key == ord("h"):
            self.hud.help = not self.hud.help
        elif key == ord("c"):
            self.smooth = not self.smooth
            self.toast("smooth chords ON" if self.smooth else "smooth chords OFF")
        elif key == ord("f"):
            band.fills = not band.fills
            self.toast("drum fills OFF" if not band.fills else
                       "drum fills ON" if band.drums_on else "drum fills ON: start drums (d)")
        elif key == ord("w"):
            eng.stereo = not eng.stereo
            self.toast("stereo" if eng.stereo else "mono")
        elif key == ord("v"):
            eng.fx.toggle_reverb()
        elif key == ord("p"):
            self.prog_mode = not self.prog_mode
            self.toast("progression mode ON: swipe to change chord, fist = mute" if self.prog_mode
                       else "free mode")
        elif key == ord("n"):
            self.prog.next_progression()
            self.toast(self.prog.progression.name)
        elif key == ord("s"):
            self._save_session()
        elif key == ord("r"):
            if eng.recording:
                if eng.stop_recording(self.rec_path):
                    print(f"Recording saved: {self.rec_path}")
                    self.toast("recording saved")
            elif self.args.no_audio:
                self.toast("recording needs sound (not --no-audio)")
            else:
                config.REC_DIR.mkdir(exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                self.rec_path = config.REC_DIR / f"handchord_{stamp}.wav"
                eng.start_recording()

    def _save_session(self):
        if not len(self.log):
            self.toast("nothing to save yet")
            return
        config.SESSION_DIR.mkdir(exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        base = config.SESSION_DIR / f"session_{stamp}"
        end = self._last_t - self.log.t0
        self.log.export_csv(base.with_suffix(".csv"))
        self.log.export_midi(base.with_suffix(".mid"), bpm=self.engine.bpm, end_time=end)
        print(f"Session saved: {base}.csv / .mid  ({len(self.log)} chords)")
        self.toast("session saved (CSV + MIDI)")

    # ------------------------------------------------------------------
    def run(self):
        print("Classifier:", self.classifier.name)
        cap = cv2.VideoCapture(self.args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        if not cap.isOpened():
            raise SystemExit("Could not open the camera; try a different --camera index.")

        hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.6,
                                         min_tracking_confidence=0.5)
        drawer = mp.solutions.drawing_utils
        styles = [(drawer.DrawingSpec(color=c, thickness=-1, circle_radius=4),
                   drawer.DrawingSpec(color=c, thickness=2)) for c in (RIGHT_HAND, LEFT_HAND)]
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self._on_mouse)
        self.toast("Press H for help", 6)
        stream = None
        try:
            if not self.args.no_audio:
                import sounddevice as sd
                channels = min(2, sd.query_devices(kind="output")["max_output_channels"])
                stream = sd.OutputStream(samplerate=config.SAMPLE_RATE, channels=channels,
                                         blocksize=config.BLOCK_SIZE, dtype="float32",
                                         callback=self.engine.callback)
                stream.start()
            t_prev = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)    # mirrored -> Left/Right labels are correct
                res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                right, left = self._detect(res)
                for hand, style in zip((right, left), styles):
                    if hand is not None:
                        drawer.draw_landmarks(frame, hand[1], mp.solutions.hands.HAND_CONNECTIONS, *style)

                now = time.perf_counter()
                self._update_state(right, left, now)
                self.fps = 0.9 * self.fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now

                h, w = frame.shape[:2]
                if w < MIN_HUD_WIDTH:         # the camera may ignore the requested size
                    frame = cv2.resize(frame, (MIN_HUD_WIDTH, round(h * MIN_HUD_WIDTH / w)))
                self._draw(frame)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")) or window_closed(WINDOW):
                    break
                self._handle_key(key)
        finally:
            if stream:
                stream.stop()
                stream.close()
            self.midi.close()
            hands.close()
            cap.release()
            cv2.destroyAllWindows()
            if self.engine.recording:
                try:
                    if self.engine.stop_recording(self.rec_path):
                        print(f"Recording saved: {self.rec_path}")
                except OSError as e:
                    print(f"[!] Could not save the recording: {e}")
            if len(self.log):
                self._save_session()


def parse_args():
    ap = argparse.ArgumentParser(description="HandChord Studio")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=None, help="model path (default: models/gesture_model.joblib)")
    ap.add_argument("--rule-based", action="store_true", help="no model; just count fingers")
    ap.add_argument("--midi", action="store_true", help="enable MIDI output")
    ap.add_argument("--midi-port", default=None, help="part of the MIDI port name")
    ap.add_argument("--list-midi", action="store_true", help="list MIDI ports and exit")
    ap.add_argument("--no-audio", action="store_true", help="no built-in sound (MIDI only)")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.list_midi:
        print(MidiOut.list_ports() or "No MIDI ports found")
    else:
        HandChordApp(a).run()
