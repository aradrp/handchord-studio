"""
AudioEngine: one shared clock + mixer for synth, backing band and effects.
Also handles WAV recording of the final mix.
"""
import math
import threading
import wave

import numpy as np

import config
from backing import BackingBand
from effects import EffectsChain
from music import ChordSynth


class AudioEngine:
    def __init__(self, sr=config.SAMPLE_RATE):
        self.sr = sr
        self.synth = ChordSynth(sr)
        self.backing = BackingBand(sr)
        self.fx = EffectsChain(sr)
        self.bpm = config.DEFAULT_BPM
        self._beat = 0.0           # beats since the start (stays continuous when the tempo changes)
        self._rec = None
        self.stereo = True
        self._width = 1.0          # 1 = full stereo, 0 = mono; fades when `stereo` changes
        self.beat_sync = False     # new chords wait for the next beat while the band plays
        self._pending = None       # notes waiting for the beat
        self._chord_lock = threading.Lock()
        self.set_bpm(self.bpm)

    # --- control -------------------------------------------------------------
    def set_bpm(self, bpm):
        self.bpm = int(np.clip(bpm, 50, 200))
        self.synth.bpm = self.bpm

    def set_chord(self, notes):
        """Change the chord now, or on the next beat with beat sync. Silence never waits."""
        with self._chord_lock:
            if notes and self._waits_for_beat:
                self._pending = list(notes)
            else:
                self._pending = None
                self._apply_chord(notes)

    @property
    def chord_pending(self):
        return self._pending is not None

    @property
    def _waits_for_beat(self):
        return self.beat_sync and (self.backing.drums_on or self.backing.bass_on)

    def _apply_chord(self, notes):
        self.synth.set_chord(notes)
        self.backing.set_chord(notes)

    def set_volume(self, v):
        self.synth.set_volume(v)

    @property
    def beat(self):
        """Position inside the bar in beats (0.0 .. 4.0)."""
        return self._beat % 4.0

    @property
    def total_beats(self):
        return self._beat

    # --- recording -------------------------------------------------------------
    def start_recording(self):
        self._rec = []

    @property
    def recording(self):
        return self._rec is not None

    @property
    def recorded_seconds(self):
        return len(self._rec or ()) * config.BLOCK_SIZE / self.sr

    def stop_recording(self, path):
        data, self._rec = self._rec, None
        if not data:
            return False
        pcm = (np.clip(np.concatenate(data), -1, 1) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(self.sr)
            w.writeframes(pcm.tobytes())
        return True

    # --- audio thread ----------------------------------------------------------
    def render(self, frames):
        """Render the final mix of one block, shape (frames, 2)."""
        start = self._beat
        end = start + frames * self.bpm / (60.0 * self.sr)
        self._beat = end
        grid = config.CHORD_GRID_BEATS
        with self._chord_lock:
            if self._pending is not None and (
                    math.ceil(start / grid) * grid < end or not self._waits_for_beat):
                self._apply_chord(self._pending)
                self._pending = None
        mix = self.synth.render(frames, start) + self.backing.render(frames, start, end)[:, None]
        mix = self.fx.process(mix)
        width = float(self.stereo)
        middle = mix.mean(axis=1, keepdims=True)
        mix = middle + np.linspace(self._width, width, frames)[:, None] * (mix - middle)
        self._width = width
        block = np.tanh(mix).astype(np.float32)
        rec = self._rec            # local reference: the main thread may stop recording at any time
        if rec is not None:
            rec.append(block.copy())
        return block

    def callback(self, outdata, frames, time_info, status):
        block = self.render(frames)
        outdata[:] = block if outdata.shape[1] == 2 else block.mean(axis=1, keepdims=True)
