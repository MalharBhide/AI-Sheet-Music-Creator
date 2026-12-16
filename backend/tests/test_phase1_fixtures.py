"""Tests for training/fixtures/make_phase1_fixtures.py

Verifies that the Phase 1 audit fixture generator produces:
 - WAV files with the correct duration and channel count
 - Reference JSON files with the correct note count and format
 - Notes within valid MIDI pitch range (21–108)
 - Notes with start < end for all items
 - Role fields where expected

No audio models are loaded. The WAV files are synthetic sine waves only.
"""

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# ---------------------------------------------------------------------------
# Import the fixture generator without installing it as a package.
# ---------------------------------------------------------------------------
_FIXTURES_DIR = Path(__file__).resolve().parents[2] / 'training' / 'fixtures'
sys.path.insert(0, str(_FIXTURES_DIR))

try:
    import make_phase1_fixtures as _mf
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _NUMPY_AVAILABLE,
    reason='make_phase1_fixtures requires numpy (available in backend env)',
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_wav_header(path: Path) -> SimpleNamespace:
    """Read the RIFF/WAV header without reading PCM data."""
    with open(path, 'rb') as f:
        riff = f.read(4)
        assert riff == b'RIFF', f'Not a RIFF file: {path}'
        file_size = struct.unpack('<I', f.read(4))[0]
        wave = f.read(4)
        assert wave == b'WAVE', f'Not a WAVE file: {path}'
        # Skip 'fmt ' chunk header
        f.read(4)  # 'fmt '
        chunk_size = struct.unpack('<I', f.read(4))[0]
        fmt_data = f.read(chunk_size)
        audio_format, channels, sample_rate, byte_rate, block_align, bits = \
            struct.unpack('<HHIIHH', fmt_data[:16])
        # Find 'data' chunk
        while True:
            chunk_id = f.read(4)
            if not chunk_id:
                break
            data_size = struct.unpack('<I', f.read(4))[0]
            if chunk_id == b'data':
                break
            f.read(data_size)
        num_samples = data_size // (channels * bits // 8)
        duration = num_samples / sample_rate
        return SimpleNamespace(
            channels=channels,
            sample_rate=sample_rate,
            bits=bits,
            num_samples=num_samples,
            duration=duration,
        )


def _load_reference(path: Path) -> dict:
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Tests for each fixture generator function
# ---------------------------------------------------------------------------

class TestChordProgressionFixture:

    def test_wav_file_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        assert (tmp_path / 'fixture-chord-progression.wav').exists()

    def test_reference_json_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        assert (tmp_path / 'fixture-chord-progression-reference.json').exists()

    def test_note_count(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        ref = _load_reference(tmp_path / 'fixture-chord-progression-reference.json')
        # 8 bars × 3 notes per chord = 24 notes
        assert ref['note_count'] == 24
        assert len(ref['notes']) == 24

    def test_all_notes_have_valid_duration(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        ref = _load_reference(tmp_path / 'fixture-chord-progression-reference.json')
        for note in ref['notes']:
            assert note['start'] < note['end'], f'Invalid duration: {note}'

    def test_all_notes_have_valid_pitch(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        ref = _load_reference(tmp_path / 'fixture-chord-progression-reference.json')
        for note in ref['notes']:
            assert 21 <= note['pitch'] <= 108, f'Invalid pitch: {note}'

    def test_all_notes_have_role_other(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        ref = _load_reference(tmp_path / 'fixture-chord-progression-reference.json')
        roles = {note['role'] for note in ref['notes']}
        assert roles == {'other'}

    def test_wav_duration_approximately_correct(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        wav = _read_wav_header(tmp_path / 'fixture-chord-progression.wav')
        # 8 bars at 100 BPM: 8 × 4 × 0.6 = 19.2 s
        assert abs(wav.duration - 19.2) < 0.5

    def test_wav_is_mono(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        wav = _read_wav_header(tmp_path / 'fixture-chord-progression.wav')
        assert wav.channels == 1

    def test_reference_duration_matches_fixture(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_chord_progression()
        ref = _load_reference(tmp_path / 'fixture-chord-progression-reference.json')
        assert ref['duration'] == pytest.approx(19.2, abs=0.1)


class TestMelodyOverChordsFixture:

    def test_wav_file_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        assert (tmp_path / 'fixture-melody-over-chords.wav').exists()

    def test_reference_json_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        assert (tmp_path / 'fixture-melody-over-chords-reference.json').exists()

    def test_note_count_includes_both_roles(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        ref = _load_reference(tmp_path / 'fixture-melody-over-chords-reference.json')
        # 32 melody notes (some may be clipped at 20 s) + background chords
        assert ref['note_count'] > 30

    def test_has_both_melody_and_chord_roles(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        ref = _load_reference(tmp_path / 'fixture-melody-over-chords-reference.json')
        roles = {note['role'] for note in ref['notes']}
        assert 'vocals' in roles, 'Expected melody notes with role=vocals'
        assert 'other' in roles, 'Expected chord notes with role=other'

    def test_melody_notes_in_higher_register(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        ref = _load_reference(tmp_path / 'fixture-melody-over-chords-reference.json')
        melody = [n for n in ref['notes'] if n['role'] == 'vocals']
        assert all(n['pitch'] >= 60 for n in melody), \
            'Melody notes should be in mid-high register (≥ 60)'

    def test_all_notes_have_valid_duration(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        ref = _load_reference(tmp_path / 'fixture-melody-over-chords-reference.json')
        for note in ref['notes']:
            assert note['start'] < note['end'], f'Invalid duration: {note}'

    def test_wav_duration_approximately_correct(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_melody_over_chords()
        wav = _read_wav_header(tmp_path / 'fixture-melody-over-chords.wav')
        assert abs(wav.duration - 20.0) < 0.5


class TestRepeatedChordAttacksFixture:

    def test_wav_file_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        assert (tmp_path / 'fixture-repeated-chord-attacks.wav').exists()

    def test_reference_json_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        assert (tmp_path / 'fixture-repeated-chord-attacks-reference.json').exists()

    def test_note_count(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        ref = _load_reference(tmp_path / 'fixture-repeated-chord-attacks-reference.json')
        # 32 beats × 3 notes per chord = 96 notes
        assert ref['note_count'] == 96
        assert len(ref['notes']) == 96

    def test_attack_density(self, tmp_path, monkeypatch):
        """Every beat has exactly 3 simultaneous notes (chord width = 3)."""
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        ref = _load_reference(tmp_path / 'fixture-repeated-chord-attacks-reference.json')
        from collections import Counter
        onsets = Counter(round(n['start'], 2) for n in ref['notes'])
        # Every onset should have exactly 3 notes (C-major and G-major triads)
        assert all(count == 3 for count in onsets.values()), \
            f'Some beats have wrong note count: {dict(onsets)}'

    def test_alternating_chords(self, tmp_path, monkeypatch):
        """The fixture alternates C and G triads."""
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        ref = _load_reference(tmp_path / 'fixture-repeated-chord-attacks-reference.json')
        from collections import defaultdict
        by_onset = defaultdict(set)
        for n in ref['notes']:
            by_onset[round(n['start'], 2)].add(n['pitch'])
        c_chord = {60, 64, 67}
        g_chord = {55, 59, 62}
        onsets_sorted = sorted(by_onset.keys())
        # First chord should be G (index 0, because C starts at first beat offset)
        # or C depending on the vamp implementation.
        for i, onset in enumerate(onsets_sorted):
            expected = c_chord if i % 2 == 0 else g_chord
            assert by_onset[onset] == expected, \
                f'Beat {i} at {onset}s: expected {expected}, got {by_onset[onset]}'

    def test_all_notes_have_valid_duration(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        ref = _load_reference(tmp_path / 'fixture-repeated-chord-attacks-reference.json')
        for note in ref['notes']:
            assert note['start'] < note['end'], f'Invalid duration: {note}'

    def test_wav_duration_approximately_correct(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_repeated_chord_attacks()
        wav = _read_wav_header(tmp_path / 'fixture-repeated-chord-attacks.wav')
        # 32 beats × 0.6 s/beat = 19.2 s
        assert abs(wav.duration - 19.2) < 0.5


class TestPianoStudyReference:

    def test_reference_json_created(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_piano_study_reference()
        assert (tmp_path / 'piano-study-reference.json').exists()

    def test_note_count_is_20(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_piano_study_reference()
        ref = _load_reference(tmp_path / 'piano-study-reference.json')
        assert ref['note_count'] == 20

    def test_no_role_field(self, tmp_path, monkeypatch):
        """Piano reference has no role (single-stem piano mode)."""
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_piano_study_reference()
        ref = _load_reference(tmp_path / 'piano-study-reference.json')
        for note in ref['notes']:
            assert 'role' not in note, f'Piano reference should not have role: {note}'

    def test_all_notes_in_c_major_scale(self, tmp_path, monkeypatch):
        """Piano study pitches are all in C major (pitch class in {0,2,4,5,7,9,11})."""
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_piano_study_reference()
        ref = _load_reference(tmp_path / 'piano-study-reference.json')
        c_major = {0, 2, 4, 5, 7, 9, 11}
        for note in ref['notes']:
            assert note['pitch'] % 12 in c_major, \
                f'Non-diatonic pitch: {note}'

    def test_all_notes_have_valid_duration(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        _mf.make_piano_study_reference()
        ref = _load_reference(tmp_path / 'piano-study-reference.json')
        for note in ref['notes']:
            assert note['start'] < note['end'], f'Invalid duration: {note}'


# ---------------------------------------------------------------------------
# Reference format contract (applies to all fixtures)
# ---------------------------------------------------------------------------

class TestReferenceFormat:
    """All reference JSON files must follow the same schema."""

    @pytest.fixture(params=[
        'make_chord_progression',
        'make_melody_over_chords',
        'make_repeated_chord_attacks',
    ])
    def reference_path(self, request, tmp_path, monkeypatch):
        monkeypatch.setattr(_mf, 'OUTPUT_DIR', tmp_path)
        getattr(_mf, request.param)()
        name = request.param.replace('make_', 'fixture-').replace('_', '-')
        return tmp_path / f'{name}-reference.json'

    def test_has_required_top_level_keys(self, reference_path):
        ref = _load_reference(reference_path)
        for key in ('description', 'rate', 'duration', 'note_count', 'notes'):
            assert key in ref, f'Missing key: {key}'

    def test_note_count_matches_notes_list(self, reference_path):
        ref = _load_reference(reference_path)
        assert ref['note_count'] == len(ref['notes'])

    def test_notes_sorted_by_start(self, reference_path):
        ref = _load_reference(reference_path)
        starts = [n['start'] for n in ref['notes']]
        assert starts == sorted(starts), 'Notes not sorted by start time'

    def test_all_notes_have_required_fields(self, reference_path):
        ref = _load_reference(reference_path)
        for note in ref['notes']:
            for field in ('pitch', 'start', 'end', 'velocity'):
                assert field in note, f'Missing field {field} in note: {note}'

    def test_all_velocities_in_range(self, reference_path):
        ref = _load_reference(reference_path)
        for note in ref['notes']:
            assert 1 <= note['velocity'] <= 127, f'Velocity out of range: {note}'

    def test_rate_is_44100(self, reference_path):
        ref = _load_reference(reference_path)
        assert ref['rate'] == 44100
