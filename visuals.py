"""
The on-screen display, drawn with OpenCV on top of the camera picture.

One idea runs through it: each hand has a color. Everything the right hand controls
(chord, volume) is amber, everything the left hand controls (chord quality, filter) is
teal. The strip at the bottom shows every key with its current setting; the entries can
also be clicked.
"""
import cv2
import numpy as np

import config
from music import NOTE_NAMES, build_chord, midi_name

# colors are BGR
INK = (38, 23, 30)
PAPER = (248, 238, 243)
MUTED = (190, 166, 176)
RIGHT_HAND = (56, 178, 255)
LEFT_HAND = (212, 199, 87)
RECORDING = (91, 84, 242)
FONT = cv2.FONT_HERSHEY_SIMPLEX

_WHITE_PCS = (0, 2, 4, 5, 7, 9, 11)
_HAS_BLACK_AFTER = (0, 2, 5, 7, 9)

GESTURE_NAMES = {"fist": "Fist", "one": "1 finger", "two": "2 fingers", "three": "3 fingers",
                 "four": "4 fingers", "open": "Open palm", "thumbs_up": "Thumbs up", "rock": "Index + pinky"}
QUALITY_NAMES = {"triad": "plain", "7th": "seventh", "sus2": "sus2", "sus4": "sus4", "dom7": "dominant 7"}

# keys (one character each) -> explanation; the help screen lists them in this order
HELP_KEYS = [
    ("k", "next key"), ("m", "major / minor"), ("[]", "octave down / up"), ("-=", "tempo"),
    ("t", "timbre"), ("g", "groove"), ("d", "drums"), ("b", "bass"), ("f", "drum fills"),
    ("v", "reverb"), ("a", "arpeggio"), ("l", "chords wait for the beat"), ("c", "smooth chord changes"),
    ("w", "stereo / mono"), ("p", "progression mode"), ("n", "next progression"),
    ("r", "record WAV"), ("s", "save session"), ("h", "this help"), ("q", "quit"),
]


def text_width(text, size, weight=1):
    return cv2.getTextSize(text, FONT, size, weight)[0][0]


def put_text(frame, text, x, y, size, color, weight=1, max_width=None):
    """Draw text with its baseline at y, shrunk to max_width if needed. Returns its width."""
    width = text_width(text, size, weight)
    if max_width is not None and width > max_width:
        size *= max_width / width
        while (width := text_width(text, size, weight)) > max_width:
            size *= 0.97
    cv2.putText(frame, text, (int(x), int(y)), FONT, size, color, weight, cv2.LINE_AA)
    return width


def panel(frame, x0, y0, x1, y1, opacity=0.74):
    area = frame[int(y0):int(y1), int(x0):int(x1)]
    cv2.addWeighted(area, 1 - opacity, np.full_like(area, INK), opacity, 0, area)


def draw_piano(frame, active, x, y, w, h, lo=24, hi=83):
    """Piano keyboard from MIDI note `lo` to `hi`; notes in `active` are highlighted."""
    active = set(active)
    whites = [n for n in range(lo, hi + 1) if n % 12 in _WHITE_PCS]
    kw = w / len(whites)
    for i, n in enumerate(whites):
        x0, x1 = int(x + i * kw), int(x + (i + 1) * kw)
        cv2.rectangle(frame, (x0, y), (x1 - 2, y + h), RIGHT_HAND if n in active else PAPER, -1)
    for i, n in enumerate(whites):
        if n % 12 in _HAS_BLACK_AFTER and n + 1 <= hi:
            x0, x1 = int(x + (i + 1) * kw - kw * 0.32), int(x + (i + 1) * kw + kw * 0.28)
            y1 = y + int(h * 0.62)
            cv2.rectangle(frame, (x0, y), (x1, y1), INK, -1)
            if n + 1 in active:
                cv2.rectangle(frame, (x0 + 2, y), (x1 - 2, y1 - 2), RIGHT_HAND, -1)


def status_text(app):
    """What to show in place of a chord name while nothing sounds."""
    if app.queued:
        return "Wait for the beat"
    if app.gesture is None:
        return "Show your right hand"
    return "Muted" if app.gesture != "unknown" else "Hold a gesture"


def left_quality(app):
    """The chord quality chosen with the left hand; None if it adds nothing."""
    quality = config.QUALITY_BY_LEFT_FINGERS.get(app.stab_quality.value, "triad")
    return None if quality == "triad" else quality


class Hud:
    def __init__(self):
        self.help = False
        self.buttons = []           # (x0, y0, x1, y1, key) of everything that can be clicked

    def key_at(self, x, y):
        for x0, y0, x1, y1, key in self.buttons:
            if x0 <= x < x1 and y0 <= y < y1:
                return key
        return None

    def draw(self, frame, app):
        h, w = frame.shape[:2]
        s = min(w / 960, h / 540)                       # everything grows with the picture
        self.buttons = []
        if self.help:
            self._draw_help(frame, app, w, h, s)
            return
        self._draw_chord(frame, app, w, s)
        self._draw_band(frame, app, w, s)
        if app.prog_mode:
            self._draw_progression(frame, app, w, s)
        deck_top = h - int(128 * s)
        self._draw_meters(frame, app, w, deck_top, s)
        self._draw_deck(frame, app, w, h, deck_top, s)
        if app.toast_text:
            text = app.toast_text[0].upper() + app.toast_text[1:]
            width = min(text_width(text, 0.6 * s, 1), w - 160 * s)
            x, y = (w - width) / 2, deck_top - 18 * s
            panel(frame, x - 14 * s, y - 24 * s, x + width + 14 * s, y + 10 * s, 0.88)
            put_text(frame, text, x, y, 0.6 * s, PAPER, 1, width)

    # --- top: what you hear ------------------------------------------------------
    def _draw_chord(self, frame, app, w, s):
        x, right = 32 * s, 500 * s
        panel(frame, 16 * s, 16 * s, right + 14 * s, 126 * s)
        if app.chord:
            # the part of the name that the left hand adds has the left hand's color
            name, plain = app.chord.name, app.chord.name
            if left_quality(app) and len(name) > 1:
                plain = name[:2] if name[1] == "#" else name[:1]
            weight = max(2, round(4 * s))
            end = x + put_text(frame, plain, x, 72 * s, 1.9 * s, RIGHT_HAND, weight)
            if name != plain:
                end += 3 * s + put_text(frame, name[len(plain):], end + 3 * s, 72 * s, 1.9 * s, LEFT_HAND, weight)
            put_text(frame, " ".join(midi_name(n) for n in app.chord.notes),
                     x, 95 * s, 0.45 * s, PAPER, 1, right - x)
        else:
            end = x + put_text(frame, status_text(app), x, 66 * s, 1.0 * s, PAPER, max(1, round(2 * s)))
        if app.queued:
            put_text(frame, f"next {app.queued.name}", end + 20 * s, 66 * s, 0.75 * s, PAPER,
                     max(1, round(s)), right - end - 20 * s)
        hand = "not in view"
        if app.gesture == "unknown":
            hand = "not sure"
        elif app.gesture:
            hand = f"{GESTURE_NAMES.get(app.gesture, app.gesture)}, {app.conf:.0%}"
        end = x + put_text(frame, f"Right hand: {hand}", x, 116 * s, 0.45 * s, RIGHT_HAND, 1, 270 * s)
        put_text(frame, f"Left hand: {QUALITY_NAMES[left_quality(app) or 'triad']}",
                 end + 24 * s, 116 * s, 0.45 * s, LEFT_HAND, 1, right - end - 24 * s)

    def _draw_band(self, frame, app, w, s):
        x, right = w - 318 * s, w - 32 * s
        panel(frame, x - 16 * s, 16 * s, w - 16 * s, 126 * s)
        beat = int(app.engine.beat) % 4
        for i in range(4):
            center = (int(x + (9 + i * 30) * s), int(45 * s))
            cv2.circle(frame, center, int(9 * s), PAPER if i == beat else MUTED, -1 if i == beat else 1, cv2.LINE_AA)
        if app.engine.recording:
            seconds = int(app.engine.recorded_seconds)
            text = f"Recording {seconds // 60}:{seconds % 60:02d}"
            tx = right - text_width(text, 0.5 * s)
            cv2.circle(frame, (int(tx - 13 * s), int(45 * s)), int(6 * s), RECORDING, -1, cv2.LINE_AA)
            put_text(frame, text, tx, 50 * s, 0.5 * s, PAPER)
        names = list(app.history)
        while names and text_width("  ".join(names), 0.55 * s) > right - x:
            names.pop(0)
        put_text(frame, "  ".join(names) or "Your chords appear here", x, 84 * s, 0.55 * s,
                 PAPER if names else MUTED)
        put_text(frame, f"{app.fps:.0f} fps    MIDI {app.midi.label}", x, 116 * s, 0.42 * s, MUTED, 1, right - x)

    def _draw_progression(self, frame, app, w, s):
        names = app.progression_names()
        x, right, y = 16 * s, w - 16 * s, 134 * s
        panel(frame, x, y, right, y + 60 * s)
        end = self._key_label(frame, "n", app.prog.progression.name, x + 16 * s, y + 20 * s, s, None)
        put_text(frame, "swipe with your right hand to move", end + 20 * s, y + 20 * s, 0.42 * s, MUTED,
                 1, right - end - 36 * s)
        gap = 5 * s
        box = min(78 * s, (right - x - 32 * s + gap) / len(names) - gap)
        for i, name in enumerate(names):
            x0, on = x + 16 * s + i * (box + gap), i == app.prog.pos
            cv2.rectangle(frame, (int(x0), int(y + 30 * s)), (int(x0 + box), int(y + 53 * s)),
                          RIGHT_HAND if on else MUTED, -1 if on else 1)
            put_text(frame, name, x0 + 8 * s, y + 47 * s, 0.48 * s, INK if on else PAPER, 1, box - 14 * s)

    # --- sides: what each hand's height controls ------------------------------------
    def _draw_meters(self, frame, app, w, deck_top, s):
        top, bottom = 220 * s, deck_top - 62 * s
        volume = f"{app.volume:.0%}"
        fx = app.engine.fx
        for x, level, color, label, value in (
                (40 * s, fx.brightness, LEFT_HAND, "Filter", f"{fx.cutoff_now / 1000:.1f} kHz"),
                (w - 40 * s, app.volume, RIGHT_HAND, "Volume", volume)):
            panel(frame, x - 24 * s, top - 12 * s, x + 24 * s, bottom + 40 * s)
            y = bottom - (bottom - top) * min(1.0, max(0.0, level))
            half = 4 * s
            cv2.rectangle(frame, (int(x - half), int(top)), (int(x + half), int(bottom)), MUTED, 1)
            cv2.rectangle(frame, (int(x - half), int(y)), (int(x + half), int(bottom)), color, -1)
            for text, dy in ((label, 17), (value, 32)):
                width = min(text_width(text, 0.38 * s), 44 * s)
                put_text(frame, text, x - width / 2, bottom + dy * s, 0.38 * s, PAPER, 1, 44 * s)

    # --- bottom: piano and keys ---------------------------------------------------------
    def _key_label(self, frame, keys, label, x, y, s, on):
        """A keycap (one half per key) and its label. Returns the right edge.
        on: True / False for switches, None for settings."""
        size, x0 = 0.45 * s, x
        for key in keys:
            cap = 19 * s
            box = (int(x), int(y - 14 * s)), (int(x + cap), int(y + 5 * s))
            cv2.rectangle(frame, *box, PAPER if on else MUTED, -1 if on else 1)
            glyph = key.upper()
            put_text(frame, glyph, x + (cap - text_width(glyph, size)) / 2, y, size, INK if on else PAPER)
            x += cap
            if len(keys) > 1:
                self.buttons.append((*map(int, (x - cap, y - 15 * s, x, y + 7 * s)), key))
        x += 6 * s
        x += put_text(frame, label, x, y, size, MUTED if on is False else PAPER)
        if len(keys) == 1:
            self.buttons.append((*map(int, (x0, y - 15 * s, x, y + 7 * s)), keys))
        return x

    def _key_row(self, frame, items, x, y, width, s):
        """Spread the entries evenly over the row; shrink them if they do not fit."""
        def total(scale):
            return sum(len(k) * 19 * scale + 6 * scale + text_width(t, 0.45 * scale) for k, t, _ in items)
        scale = s
        while total(scale) + 8 * s * (len(items) - 1) > width:
            scale *= 0.96
        gap = min(26 * s, (width - total(scale)) / (len(items) - 1))
        for keys, label, on in items:
            x = self._key_label(frame, keys, label, x, y, scale, on) + gap

    def _draw_deck(self, frame, app, w, h, top, s):
        eng, band, fx = app.engine, app.engine.backing, app.engine.fx
        panel(frame, 0, top, w, h, 0.86)
        x, width = 16 * s, w - 32 * s
        draw_piano(frame, app.chord.notes if app.chord else [], int(x), int(top + 10 * s), int(width), int(48 * s))
        self._key_row(frame, [
            ("k", f"Key {NOTE_NAMES[app.tonic]}", None), ("m", app.mode.capitalize(), None),
            ("[]", f"Octave {app.octave:+d}" if app.octave else "Octave 0", None), ("-=", f"{eng.bpm} bpm", None),
            ("t", app.synth.timbre.capitalize(), None), ("g", band.groove.capitalize(), None),
            ("r", "Record", eng.recording), ("s", "Save", None), ("h", "Help", None),
        ], x, top + 82 * s, width, s)
        self._key_row(frame, [
            ("d", "Drums", band.drums_on), ("b", "Bass", band.bass_on), ("f", "Fills", band.fills),
            ("v", "Reverb", fx.reverb_on), ("a", "Arpeggio", app.synth.arp), ("l", "Beat sync", eng.beat_sync),
            ("c", "Smooth", app.smooth), ("w", "Stereo", eng.stereo), ("p", "Progression", app.prog_mode),
        ], x, top + 112 * s, width, s)

    # --- help --------------------------------------------------------------------------
    def _draw_help(self, frame, app, w, h, s):
        panel(frame, 0, 0, w, h, 0.92)
        x0 = (w - 960 * s) / 2                          # centered if the picture is wider
        put_text(frame, "How to play", x0 + 40 * s, 56 * s, 0.95 * s, PAPER, max(1, round(2 * s)))
        close = "Press H or click to close"
        put_text(frame, close, x0 + 920 * s - text_width(close, 0.45 * s), 54 * s, 0.45 * s, MUTED)

        def column(x, title, color, rows, split, line=24):
            y = 100
            put_text(frame, title, x0 + x * s, y * s, 0.6 * s, color, max(1, round(1.5 * s)))
            for left, text in rows:
                y += line
                put_text(frame, left, x0 + x * s, y * s, 0.46 * s, PAPER, 1, (split - 8) * s)
                put_text(frame, text, x0 + (x + split) * s, y * s, 0.46 * s, color if color != PAPER else MUTED)

        gestures = [(GESTURE_NAMES.get(g, g), "mute" if degree is None
                     else build_chord(degree, app.tonic, app.mode).name)
                    for g, degree in config.GESTURE_DEGREES.items() if g in app.classifier.classes]
        column(40, "Right hand", RIGHT_HAND, gestures + [
            ("", ""), ("Raise or lower", "volume"), ("Swipe", "next chord (P)")], 135)
        fingers = ("Fist or no hand", "1 finger", "2 fingers", "3 fingers")
        column(340, "Left hand", LEFT_HAND, [
            (f, QUALITY_NAMES[config.QUALITY_BY_LEFT_FINGERS[i]]) for i, f in enumerate(fingers)] + [
            ("", ""), ("Raise", "brighter sound"), ("Lower", "darker sound")], 145)
        column(660, "Keys", PAPER, [(" ".join(k.upper()), text) for k, text in HELP_KEYS], 50, 20.5)
