"""Tests for generate_harmonic_negatives.py.

Covers:
  - Output manifest has correct structure
  - 1:1 ratio of positives to harmonic negatives
  - Label correctness: positives have label=1, negatives have label=0
  - source field: positives='musicnet_reference', negatives='synthetic_harmonic'
  - Negatives are at valid harmonic overtone pitches (+12 or +7 above a reference note)
  - Original manifest is not modified
  - Output manifest contains version and seed fields
  - Training/validation split is preserved from input manifest
  - MIDI pitch bounds are respected (21–108)
  - Reproducible with same seed
"""

import json
import hashlib
from pathlib import Path
import sys

import pytest

# Add training directory to path so we can import generate_harmonic_negatives.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'training'))
import generate_harmonic_negatives as gen


SAMPLE_MANIFEST = {
    'plan_sha256': 'abc123',
    'items': [
        {
            'id': 'test-work-0',
            'source_group': 'musicnet/Test/Work',
            'publisher_id': '9999',
            'group': 'train',
            'corpus': 'musicnet-real-piano',
            'audio': '/training/test-0/decoded.wav',
            'audio_sha256': 'deadbeef',
            'cache_sha256': 'cafebabe',
            'source_audio_sha256': '12345678',
            'labels_sha256': 'abcdef01',
            'source_excerpt_index': 0,
            'duration': 20.0,
            'seconds': 20.0,
            'reference': [
                [0.1, 0.5, 60],
                [0.1, 0.5, 64],
                [0.1, 0.5, 67],
            ],
        },
        {
            'id': 'test-work-1',
            'source_group': 'musicnet/Test/Work2',
            'publisher_id': '8888',
            'group': 'validation',
            'corpus': 'musicnet-real-piano',
            'audio': '/training/test-1/decoded.wav',
            'audio_sha256': 'deadbeef2',
            'cache_sha256': 'cafebabe2',
            'source_audio_sha256': '12345678',
            'labels_sha256': 'abcdef02',
            'source_excerpt_index': 0,
            'duration': 20.0,
            'seconds': 20.0,
            'reference': [
                [0.2, 0.6, 72],
                [0.2, 0.6, 76],
            ],
        },
    ],
}


@pytest.fixture
def source_manifest(tmp_path):
    p = tmp_path / 'source-manifest.json'
    p.write_text(json.dumps(SAMPLE_MANIFEST, indent=2) + '\n')
    return p


@pytest.fixture
def output_manifest(tmp_path):
    return tmp_path / 'output/observation-manifest.json'


class TestManifestStructure:
    def test_output_has_required_top_level_fields(self, source_manifest, output_manifest):
        result = gen.generate(source_manifest, output_manifest)
        for field in ('version', 'seed', 'source_manifest', 'source_manifest_sha256',
                      'n_positives', 'n_negatives', 'items'):
            assert field in result, f'Missing field: {field}'

    def test_output_file_is_valid_json(self, source_manifest, output_manifest):
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        assert 'items' in data

    def test_output_directory_created(self, source_manifest, tmp_path):
        nested = tmp_path / 'deep/nested/output/manifest.json'
        gen.generate(source_manifest, nested)
        assert nested.exists()


class TestLabelCorrectness:
    def test_all_positives_have_label_1(self, source_manifest, output_manifest):
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        positives = [ex for ex in data['items'] if ex.get('source') == 'musicnet_reference']
        assert all(ex['label'] == 1 for ex in positives)

    def test_all_negatives_have_label_0(self, source_manifest, output_manifest):
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        negatives = [ex for ex in data['items'] if ex.get('source') == 'synthetic_harmonic']
        assert all(ex['label'] == 0 for ex in negatives)

    def test_source_field_values(self, source_manifest, output_manifest):
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        sources = {ex['source'] for ex in data['items']}
        assert sources == {'musicnet_reference', 'synthetic_harmonic'}


class TestRatioAndCounts:
    def test_1_to_1_ratio(self, source_manifest, output_manifest):
        result = gen.generate(source_manifest, output_manifest)
        assert result['n_positives'] == result['n_negatives']

    def test_positive_count_matches_reference_notes(self, source_manifest, output_manifest):
        """5 reference notes total (3 train + 2 val) → 5 positives."""
        result = gen.generate(source_manifest, output_manifest)
        assert result['n_positives'] == 5

    def test_total_count_is_double_positives(self, source_manifest, output_manifest):
        result = gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        assert len(data['items']) == result['n_positives'] + result['n_negatives']


class TestHarmonicNegativeValidity:
    def test_negatives_are_at_harmonic_overtone_pitches(self, source_manifest, output_manifest):
        """Negative notes must be at +12 or +7 above a reference note."""
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        negatives = [ex for ex in data['items'] if ex['label'] == 0]
        for neg in negatives:
            fundamental = neg['fundamental_pitch']
            overtone = neg['overtone_semitones']
            assert overtone in gen.HARMONIC_OVERTONES, f'Unexpected overtone: {overtone}'
            assert neg['pitch'] == fundamental + overtone

    def test_negatives_have_valid_midi_pitches(self, source_manifest, output_manifest):
        """All generated pitches must be in [21, 108]."""
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        for ex in data['items']:
            assert gen.MIDI_PITCH_MIN <= ex['pitch'] <= gen.MIDI_PITCH_MAX

    def test_negatives_have_scaled_velocities(self, source_manifest, output_manifest):
        """Harmonic negatives should have velocity within the scaled range."""
        gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        negatives = [ex for ex in data['items'] if ex['label'] == 0]
        for neg in negatives:
            assert 1 <= neg['velocity'] <= 127


class TestSplitPreservation:
    def test_train_examples_come_from_train_items(self, source_manifest, output_manifest):
        result = gen.generate(source_manifest, output_manifest)
        data = json.loads(output_manifest.read_text())
        for ex in data['items']:
            if ex['id'] == 'test-work-0':
                assert ex['group'] == 'train'
            elif ex['id'] == 'test-work-1':
                assert ex['group'] == 'validation'

    def test_split_counts_field_present(self, source_manifest, output_manifest):
        result = gen.generate(source_manifest, output_manifest)
        assert 'split_counts' in result
        assert 'train' in result['split_counts']
        assert 'validation' in result['split_counts']


class TestOriginalManifestUnchanged:
    def test_source_manifest_not_modified(self, source_manifest, output_manifest):
        original_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
        gen.generate(source_manifest, output_manifest)
        new_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
        assert original_hash == new_hash, 'Source manifest was modified!'


class TestReproducibility:
    def test_same_seed_produces_same_output(self, source_manifest, tmp_path):
        out1 = tmp_path / 'run1/manifest.json'
        out2 = tmp_path / 'run2/manifest.json'
        gen.generate(source_manifest, out1)
        gen.generate(source_manifest, out2)
        # Bit-identical content (same seed).
        assert out1.read_text() == out2.read_text()
