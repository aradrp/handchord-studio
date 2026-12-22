#!/usr/bin/env python3
"""
Tests for fixed bugs (each one reproduces the bug) and for the sound
features and display. No camera, sound card or window needed.
Run:  python test_regressions.py [part of a test name]
"""
import tempfile
import types
from pathlib import Path
from unittest import mock

import numpy as np

import config
from backing import BackingBand
from engine import AudioEngine
from music import ChordSynth, build_chord


# --- audio -------------------------------------------------------------------
def test_drum_tail_keeps_its_level_when_drums_are_switched_off():
    def tail(switch_off):
        eng = AudioEngine()
        eng.backing.drums_on = True
        eng.render(512)
        eng.backing.drums_on = not switch_off
        return eng.render(512)
    assert np.allclose(tail(True), tail(False))


def test_tempo_change_does_not_move_the_beat():
    eng = AudioEngine()
    for _ in range(2000):
        eng.render(512)
    before = eng.beat
    eng.set_bpm(eng.bpm + 5)
    assert abs(eng.beat - before) < 1e-6, (before, eng.beat)


def test_every_step_plays_once_through_tempo_changes():
    eng, steps = AudioEngine(), []
    eng.backing.drums_on = True
    bar = {"kick": range(16), "snare": [], "hat": [], "bass": []}
    eng.backing._kick = np.ones(1)
    with mock.patch.dict("backing.GROOVES", rock=bar):
        with mock.patch.object(eng.fx, "process", lambda x: x):
            for i in range(3000):
                if i % 7 == 0:
                    eng.set_bpm(60 + i % 140)
                steps.append(np.count_nonzero(eng.render(512)[:, 0]))
    expected = int(np.ceil(eng.total_beats * 4))
    assert sum(steps) == expected, (sum(steps), expected)


def test_arpeggio_stays_on_the_drum_grid():
    eng, seen = AudioEngine(), []
    eng.set_bpm(130)
    with mock.patch.object(eng.synth, "render", lambda n, beat: seen.append(beat) or np.zeros((n, 2))):
        for _ in range(20000):
            eng.render(512)
    exact = (len(seen) - 1) * 512 * 130 / 60 / eng.sr
    assert abs(seen[-1] - exact) < 1e-6, (seen[-1], exact)


def test_changing_timbre_does_not_click():
    synth = ChordSynth()
    synth.set_volume(1.0)
    synth.set_chord(build_chord(0).notes)
    prev = np.concatenate([synth.render(512)[:, 0] for _ in range(60)])
    worst = 0.0
    for _ in range(40):
        synth.cycle_timbre()
        block = synth.render(512)[:, 0]
        worst = max(worst, abs(float(block[0]) - float(prev[-1])))
        prev = np.concatenate([synth.render(512)[:, 0] for _ in range(3)])
    assert worst < 0.08, worst


# --- app ---------------------------------------------------------------------
def make_app(no_audio=False):
    from app import HandChordApp
    return HandChordApp(types.SimpleNamespace(
        model=None, rule_based=True, midi=False, midi_port=None, camera=0, no_audio=no_audio))


class FakeCamera:
    frames_left = 30

    def __init__(self, *_):
        self.reads = 0
        self.released = False

    def isOpened(self):
        return True

    def set(self, *_):
        pass

    def read(self):
        self.reads += 1
        return self.reads <= self.frames_left, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


def run_app(app, visible=1.0):
    """Run the real main loop with a fake camera, detector and window."""
    cam = FakeCamera()
    hands = mock.Mock()
    hands.process.return_value = types.SimpleNamespace(multi_hand_landmarks=None, multi_handedness=None)
    shown = []
    with mock.patch("app.cv2.VideoCapture", return_value=cam), \
         mock.patch("app.mp.solutions.hands.Hands", return_value=hands), \
         mock.patch("app.cv2.imshow", lambda _, f: shown.append(f.shape)), \
         mock.patch("app.cv2.namedWindow"), mock.patch("app.cv2.setMouseCallback"), \
         mock.patch("app.cv2.waitKey", return_value=-1), \
         mock.patch("app.cv2.getWindowProperty", return_value=visible), \
         mock.patch("app.cv2.destroyAllWindows"):
        app.run()
    return cam, shown


def test_closing_the_window_quits():
    cam, _ = run_app(make_app(no_audio=True), visible=0.0)
    assert cam.reads == 1 and cam.released, cam.reads


def test_small_camera_frames_are_enlarged_so_the_hud_fits():
    _, shown = run_app(make_app(no_audio=True))
    assert shown[0] == (720, 960, 3), shown[0]


def test_keys_work_with_caps_lock():
    app = make_app()
    app._handle_key(ord("K"))
    app._handle_key(ord("M"))
    assert (app.key_idx, app.mode) == (1, "minor")


def test_recording_is_refused_without_audio():
    app = make_app(no_audio=True)
    app._handle_key(ord("r"))
    assert not app.engine.recording and "sound" in app._toast


def test_session_is_saved_even_if_the_recording_cannot_be():
    app = make_app(no_audio=True)
    app.log.log(0.0, build_chord(0))
    app.engine.start_recording()
    app.rec_path = Path("unused.wav")
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(config, "SESSION_DIR", Path(tmp)):
        with mock.patch.object(app.engine, "stop_recording", side_effect=OSError("disk full")):
            cam, _ = run_app(app)
        assert len(list(Path(tmp).iterdir())) == 2 and cam.released


# --- left hand -----------------------------------------------------------------
def recorded_hands(gesture):
    from train_model import load_dataset
    norms, labels = load_dataset(config.DATASET_PATH)
    return [p for p, lab in zip(norms, labels) if lab == gesture]


def test_relaxed_thumb_is_not_counted_on_the_left_hand():
    from hand_features import count_left_fingers
    for gesture, fingers in (("fist", 0), ("one", 1), ("two", 2)):
        counts = [count_left_fingers(p) for p in recorded_hands(gesture)]
        assert np.mean(np.array(counts) == fingers) > 0.95, (gesture, np.bincount(counts))


def test_three_fingers_may_include_the_thumb():
    from hand_features import count_left_fingers
    counts = [count_left_fingers(p) for p in recorded_hands("three")]
    assert np.mean(np.array(counts) == 3) > 0.95, np.bincount(counts)


def test_chord_quality_is_steady_while_a_left_hand_shape_is_held():
    from selftest import fake_hand
    right = (fake_hand([0, 1, 0, 0, 0], np.random.default_rng(0)), None)
    for gesture, chord in (("one", "Cmaj7"), ("two", "Csus2"), ("three", "Csus4")):
        app, names = make_app(), []
        for i, pts in enumerate(recorded_hands(gesture)):
            app._update_state(right, (pts, None), i / 30)
            names.append(app.chord.name if app.chord else None)
        held = names[10:]
        changes = sum(a != b for a, b in zip(held, held[1:]))
        assert changes <= 2 and held.count(chord) > 0.95 * len(held), (gesture, changes, held.count(chord), len(held))


# --- beat sync -------------------------------------------------------------------
def synced_engine():
    eng = AudioEngine()
    eng.beat_sync = eng.backing.drums_on = True
    eng.set_chord(build_chord(0).notes)
    while eng.chord_pending:
        eng.render(512)
    for _ in range(5):                      # move a little past the beat
        eng.render(512)
    return eng


def test_beat_sync_changes_the_chord_on_the_next_beat():
    eng = synced_engine()
    old, new = build_chord(0).notes, build_chord(4).notes
    target = np.ceil(eng.total_beats)
    eng.set_chord(new)
    while eng.chord_pending:
        assert eng.synth._chord == old
        start = eng.total_beats
        eng.render(512)
    assert start <= target < eng.total_beats, (start, target, eng.total_beats)
    assert eng.synth._chord == new and eng.backing._bass_root == 36 + new[0] % 12


def test_beat_sync_mutes_at_once_and_forgets_the_waiting_chord():
    eng = synced_engine()
    eng.set_chord(build_chord(4).notes)
    eng.set_chord([])
    assert eng.synth._chord == [] and not eng.chord_pending
    for _ in range(100):
        eng.render(512)
    assert eng.synth._chord == []


def test_beat_sync_only_waits_while_the_band_plays():
    eng = synced_engine()
    eng.set_chord(build_chord(4).notes)
    eng.backing.drums_on = False            # nothing to wait for any more
    eng.render(512)
    assert eng.synth._chord == build_chord(4).notes
    eng.set_chord(build_chord(3).notes)
    assert eng.synth._chord == build_chord(3).notes and not eng.chord_pending


def test_app_reports_a_synced_chord_only_once_it_sounds():
    from selftest import fake_hand
    rng, app = np.random.default_rng(0), make_app()
    sent = []
    app.midi = mock.Mock(label="off", set_notes=lambda notes, _: sent.append(notes))
    app._handle_key(ord("d"))
    app._handle_key(ord("l"))
    t = 0.0

    def frame(pattern):
        nonlocal t
        t += 1 / 30
        app._update_state((fake_hand(pattern, rng), None), None, t)

    for _ in range(8):
        frame([0, 1, 0, 0, 0])
    assert app.chord is None and app.queued.name == "C" and not sent and not len(app.log)
    app._draw(np.zeros((540, 960, 3), np.uint8))
    while app.engine.chord_pending:
        app.engine.render(512)
    frame([0, 1, 0, 0, 0])
    assert app.chord.name == "C" and app.queued is None and len(sent) == 1 and len(app.log) == 1
    for _ in range(8):
        frame([0, 1, 1, 0, 0])
    assert app.chord.name == "C" and app.queued.name == "F"
    for _ in range(8):
        frame([0, 0, 0, 0, 0])
    assert app.chord is None and app.queued is None


def test_beat_sync_is_off_by_default_and_refused_without_audio():
    assert not make_app().engine.beat_sync
    app = make_app(no_audio=True)           # no audio = no clock, so a chord would wait forever
    app._handle_key(ord("l"))
    assert not app.engine.beat_sync and "sound" in app._toast


# --- smooth chords -----------------------------------------------------------------
def test_smooth_chords_move_less_but_stay_the_same_chords():
    from music import voice_lead
    rng, prev = np.random.default_rng(0), None
    moved = {"smooth": 0, "root": 0}
    last_root = None
    for _ in range(500):
        octave = int(rng.integers(-1, 2)) if rng.random() < 0.05 else 0
        chord = build_chord(int(rng.integers(7)), int(rng.integers(12)) if rng.random() < 0.1 else 0,
                            quality=str(rng.choice(["triad", "7th", "sus2", "sus4"])), octave=octave)
        smooth = voice_lead(chord, prev, octave)
        assert smooth.name == chord.name and smooth.notes[0] == chord.notes[0]
        assert {n % 12 for n in smooth.notes} == {n % 12 for n in chord.notes}
        assert len(set(smooth.notes)) == len(chord.notes)
        assert smooth.notes[0] < min(smooth.notes[1:])
        assert 45 + 12 * octave <= min(smooth.notes[1:]) and max(smooth.notes) < 72 + 12 * octave   # no drift
        if prev and len(prev) == len(smooth.notes) and octave == 0:
            moved["smooth"] += np.abs(np.subtract(sorted(smooth.notes[1:]), sorted(prev[1:]))).sum()
            moved["root"] += np.abs(np.subtract(chord.notes[1:], last_root[1:])).sum()
        prev, last_root = smooth.notes, chord.notes
    assert moved["smooth"] < 0.6 * moved["root"], moved


def test_smooth_chords_key_is_off_by_default():
    from selftest import fake_hand
    def play(smooth):
        app, rng = make_app(), np.random.default_rng(0)
        if smooth:
            app._handle_key(ord("c"))
        for i in range(16):
            app._update_state((fake_hand([0, 1, 0, 0, 0] if i < 8 else [0, 1, 1, 1, 0], rng), None), None, i / 30)
        return app.chord
    assert play(False).notes == build_chord(4).notes
    assert play(True).name == "G" and play(True).notes != build_chord(4).notes


# --- stereo --------------------------------------------------------------------------
def test_stereo_is_wide_and_w_makes_it_mono():
    eng = AudioEngine()
    eng.fx.reverb_on = True
    eng.set_chord(build_chord(0).notes)
    wide = np.concatenate([eng.render(512) for _ in range(100)])
    assert wide.shape == (51200, 2)
    assert np.abs(wide[:, 0] - wide[:, 1]).max() > 0.01
    app = make_app()
    app._handle_key(ord("w"))
    app.engine.set_chord(build_chord(0).notes)
    mono = np.concatenate([app.engine.render(512) for _ in range(100)])[512:]
    assert np.abs(mono).max() > 0.05 and np.allclose(mono[:, 0], mono[:, 1])


def test_sound_card_with_one_or_two_channels():
    for channels in (1, 2):
        eng = AudioEngine()
        eng.set_chord(build_chord(0).notes)
        out = np.zeros((512, channels), np.float32)
        for _ in range(10):
            eng.callback(out, 512, None, None)
        assert np.abs(out).max() > 0.05


def test_recording_is_a_stereo_wav():
    import wave
    eng = AudioEngine()
    eng.set_chord(build_chord(0).notes)
    eng.start_recording()
    blocks = np.concatenate([eng.render(512) for _ in range(20)])
    with tempfile.TemporaryDirectory() as tmp:
        assert eng.stop_recording(Path(tmp) / "x.wav")
        with wave.open(str(Path(tmp) / "x.wav")) as w:
            assert (w.getnchannels(), w.getnframes()) == (2, len(blocks))
            pcm = np.frombuffer(w.readframes(len(blocks)), np.int16).reshape(-1, 2)
    assert np.abs(pcm / 32767 - blocks).max() < 1e-3


# --- drum fills ------------------------------------------------------------------------
def render_bars(fills, bars=9):
    eng = AudioEngine()
    eng.set_bpm(120)                        # one bar = 88200 samples
    eng.backing.drums_on, eng.backing.fills = True, fills
    audio = np.concatenate([eng.render(441)[:, 0] for _ in range(200 * bars)])
    return audio.reshape(bars, 88200)


def test_fill_replaces_only_the_end_of_every_fourth_bar():
    plain, filled = render_bars(False), render_bars(True)
    for bar in range(9):
        first, second = (np.abs(plain[bar] - filled[bar])[part].max() > 0.05
                         for part in (slice(0, 44100), slice(44100, None)))
        assert second == (bar in (3, 7)), bar          # the fill is in the second half of bars 4 and 8
        assert first == (bar in (4, 8)), bar           # a crash marks the bar after it
    assert np.abs(filled).max() <= 1.0


# --- display -------------------------------------------------------------------------
SIZES = [(960, 540), (960, 720), (1280, 720), (1920, 1080)]


def busy_app():
    """The state with the longest texts everywhere."""
    app = make_app()
    app.key_idx, app.octave, app.gesture, app.conf = 6, 1, "thumbs_up", 1.0
    app.prog_mode, app.prog.p_idx = True, 5                     # 12-bar blues
    app.chord = app.queued = build_chord(6, 8, quality="7th")
    app.history.extend([app.chord.name] * 8)
    app.midi.label = "loopMIDI Port with a very long name 1"
    app.engine.backing.groove, app.synth.timbre = "halftime", "bright"
    app.engine.start_recording()
    app.toast("beat sync ON: start drums (d) or bass (b)", 99)
    return app


def test_buttons_fit_and_do_not_overlap():
    app = busy_app()
    for w, h in SIZES:
        app._draw(np.zeros((h, w, 3), np.uint8))
        boxes = app.hud.buttons
        assert len(boxes) > 15
        for i, (x0, y0, x1, y1, _) in enumerate(boxes):
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (w, h, boxes[i])
            for a0, b0, a1, b1, _ in boxes[i + 1:]:
                assert x1 <= a0 or a1 <= x0 or y1 <= b0 or b1 <= y0, (w, h, boxes[i])


def test_all_text_stays_inside_the_frame():
    import visuals
    real = visuals.cv2.putText
    for w, h in SIZES:
        for help_open in (False, True):
            app = busy_app()
            app.hud.help = help_open

            def check(img, text, org, font, scale, color, thick=1, *rest):
                (tw, th), _ = visuals.cv2.getTextSize(text, font, scale, thick)
                assert 0 <= org[0] and org[0] + tw <= w and th <= org[1] <= h, (w, h, text, org, tw)
                return real(img, text, org, font, scale, color, thick, *rest)
            with mock.patch("visuals.cv2.putText", check):
                app._draw(np.zeros((h, w, 3), np.uint8))


def click(app, key):
    x0, y0, x1, y1, _ = next(b for b in app.hud.buttons if b[4] == key)
    import cv2
    app._on_mouse(cv2.EVENT_LBUTTONDOWN, (x0 + x1) // 2, (y0 + y1) // 2, 0, None)


def test_buttons_can_be_clicked():
    app = make_app()
    app._draw(np.zeros((540, 960, 3), np.uint8))
    bpm = app.engine.bpm
    for key in "db=]":
        click(app, key)
    band = app.engine.backing
    assert band.drums_on and band.bass_on and app.engine.bpm == bpm + 5 and app.octave == 1
    app._on_mouse(1, 480, 270, 0, None)                         # empty space: nothing happens
    assert app.octave == 1


def test_help_opens_lists_every_key_and_closes_with_a_click():
    import inspect
    import re
    from visuals import HELP_KEYS
    app = make_app()
    app._handle_key(ord("h"))
    assert app.hud.help
    app._draw(np.zeros((540, 960, 3), np.uint8))
    app._on_mouse(1, 480, 270, 0, None)
    assert not app.hud.help
    handled = set(re.findall(r'ord\("(.)"\)', inspect.getsource(type(app)._handle_key))) | {"q"}
    assert handled == set("".join(keys for keys, _ in HELP_KEYS)), handled


def test_screen_says_what_to_do_when_nothing_plays():
    from visuals import status_text
    app = make_app()
    assert status_text(app) == "Show your right hand"
    app.gesture = "fist"
    assert status_text(app) == "Muted"


# --- data and model ------------------------------------------------------------
def test_collected_samples_survive_ctrl_c():
    import collect_data
    point = types.SimpleNamespace(x=0.5, y=0.5, z=0.0)
    result = types.SimpleNamespace(
        multi_hand_landmarks=[types.SimpleNamespace(landmark=[point] * 21)],
        multi_handedness=[types.SimpleNamespace(classification=[types.SimpleNamespace(label="Right")])])
    hands = mock.Mock()
    hands.process.return_value = result
    with tempfile.TemporaryDirectory() as tmp, \
         mock.patch.object(config, "DATA_DIR", Path(tmp)), \
         mock.patch.object(config, "DATASET_PATH", Path(tmp) / "dataset.csv"), \
         mock.patch("sys.argv", ["collect_data.py"]), \
         mock.patch("collect_data.cv2.VideoCapture", FakeCamera), \
         mock.patch("collect_data.mp.solutions.hands.Hands", return_value=hands), \
         mock.patch("collect_data.mp.solutions.drawing_utils.draw_landmarks"), \
         mock.patch("collect_data.cv2.imshow"), mock.patch("collect_data.cv2.destroyAllWindows"), \
         mock.patch("collect_data.cv2.getWindowProperty", return_value=1.0), \
         mock.patch("collect_data.cv2.waitKey", side_effect=[ord(" "), -1, -1, -1, KeyboardInterrupt]):
        try:
            collect_data.main()
        except KeyboardInterrupt:
            pass
        assert len(collect_data.load_existing()) == 2


def test_saving_the_dataset_keeps_a_backup_of_the_previous_one():
    import collect_data
    with tempfile.TemporaryDirectory() as tmp, \
         mock.patch.object(config, "DATA_DIR", Path(tmp)), \
         mock.patch.object(config, "DATASET_PATH", Path(tmp) / "dataset.csv"):
        collect_data.save_all([("fist", ["1"]), ("one", ["2"])])
        collect_data.save_all([("one", ["2"])])
        assert [r[0] for r in collect_data.load_existing()] == ["one"]
        assert (Path(tmp) / "dataset.csv.bak").read_text().split() == ["fist,1", "one,2"]


def test_validation_never_splits_neighbouring_frames():
    """Consecutive webcam frames are near-duplicates; a shuffled split leaks them into the test set."""
    from evaluate_model import time_block_folds
    from train_model import time_block_split
    labels = np.repeat(["a", "b"], 50)
    for tr, te in [time_block_split(labels, 0.2), *time_block_folds(labels, 5)]:
        assert not set(tr) & set(te) and len(tr) + len(te) == 100
        for lab in "ab":
            idx = np.sort(te[labels[te] == lab])
            assert len(idx) == 10 and idx[-1] - idx[0] == 9, idx


def test_evaluation_works_when_knn_wins():
    import evaluate_model
    rng = np.random.default_rng(0)
    norms = [rng.normal(i % 2, 0.1, (21, 3)) for i in range(40)]
    labels = np.array([str(i % 2) for i in range(40)])
    fake = {n: {"acc": [a], "y_true": list(labels), "y_pred": list(labels)}
            for n, a in (("svm", 0.5), ("random_forest", 0.5), ("knn", 0.9))}
    with mock.patch("evaluate_model.load_dataset", return_value=(norms, labels)), \
         mock.patch("evaluate_model.cross_validate", return_value=fake), \
         mock.patch("evaluate_model.save_confusion"), mock.patch("sys.argv", ["evaluate_model.py"]):
        evaluate_model.main()


if __name__ == "__main__":
    import contextlib
    import io
    import sys
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and wanted in name:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    test()
                print("OK   ", name)
            except Exception as e:  # noqa
                failed += 1
                print("FAIL ", name, "->", type(e).__name__, e)
    sys.exit(bool(failed))
