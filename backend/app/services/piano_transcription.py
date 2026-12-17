from collections.abc import Callable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from app.models import PipelineError, ScoreOptions
from app.services.audio_analysis import (
    arrange_melody_register,
    balance_piano_arrangement,
    clean_notes,
    estimate_grid_phase,
    estimate_key,
    estimate_tempo,
    preserve_bass_releases,
    preserve_melody_releases,
    reduce_accompaniment,
    refine_repeat_tempo,
)

CHUNK_SECONDS = 30
CONTEXT_SECONDS = 1
MINIMUM_INPUT_SECONDS = 1


def _audio_chunks(audio_path: Path, chunk_path: Path, *,
                  allow_stereo: bool = False) -> Iterator[tuple[float, float, float]]:
    """Yield (read offset, core start, core end), keeping only one PCM chunk in RAM."""
    import numpy as np

    with sf.SoundFile(str(audio_path)) as audio:
        normalized = audio.samplerate == 22050 and audio.channels == 1
        stereo_source = allow_stereo and audio.samplerate == 44100 and audio.channels == 2
        if not normalized and not stereo_source:
            raise PipelineError("Transcription needs audio normalized to mono at 22050 Hz.")
        if not audio.frames:
            raise PipelineError("The recording did not contain any audio samples.")
        chunk_frames = CHUNK_SECONDS * audio.samplerate
        context_frames = CONTEXT_SECONDS * audio.samplerate
        for core_start in range(0, audio.frames, chunk_frames):
            core_end = min(audio.frames, core_start + chunk_frames)
            read_start = max(0, core_start - context_frames)
            read_end = min(audio.frames, core_end + context_frames)
            audio.seek(read_start)
            samples = audio.read(read_end - read_start, dtype="float32")
            # Basic Pitch's frame postprocessing needs a nonempty time axis even
            # for sub-frame recordings. Later clipping removes all padded time.
            minimum_frames = MINIMUM_INPUT_SECONDS * audio.samplerate
            if len(samples) < minimum_frames:
                padding = ((0, minimum_frames - len(samples)), (0, 0)) if samples.ndim == 2 else (0, minimum_frames - len(samples))
                samples = np.pad(samples, padding)
            sf.write(str(chunk_path), samples, audio.samplerate, subtype="PCM_16")
            yield (read_start / audio.samplerate, core_start / audio.samplerate,
                   core_end / audio.samplerate)


def _append_chunk_notes(instrument, chunk_midi, offset: float, core_start: float,
                        core_end: float, boundary_notes: dict) -> dict:
    """Keep each window's core once, joining sustained pitches across its boundary."""
    next_boundary = {}
    for previous in boundary_notes.values():
        # The preceding window already heard this tail in its right context.
        # Preserve it if the next window misses the continuation, but never
        # extend beyond the new core (which may be the recording's final core).
        previous.end = min(core_end, max(previous.end, getattr(previous, '_context_end', previous.end)))
    notes = sorted((note for part in chunk_midi.instruments for note in part.notes),
                   key=lambda note: (note.start, note.pitch, note.end))
    for note in notes:
        original_start = offset + note.start
        original_end = offset + note.end
        start = max(core_start, original_start)
        end = min(core_end, offset + note.end)
        if end <= start:
            continue  # Only context or model padding; another core owns this time.
        note.start, note.end = start, end
        previous = boundary_notes.get(note.pitch)
        if previous is not None and original_start < core_start and start == core_start:
            # A new onset at/after the seam remains a separate repeated note.
            previous.end = max(previous.end, end)
            current = previous
            boundary_notes.pop(note.pitch, None)
        else:
            if previous is not None and previous.end > start:
                previous.end = start  # Preserve an actual new attack on this key.
            instrument.notes.append(note)
            current = note
        if end == core_end:
            current._context_end = min(original_end, core_end + CONTEXT_SECONDS)
            next_boundary[note.pitch] = current
    return next_boundary


class _PianoEngine:
    """Dedicated onset/offset/velocity model trained on piano, with CPU inference."""
    name = "High-resolution piano CRNN"

    def __init__(self, checkpoint: Path | None, detail: str):
        if checkpoint is None or not checkpoint.is_file() or checkpoint.stat().st_size < 160_000_000:
            raise PipelineError("The high-resolution piano model is not installed. Run the server model setup and configure PIANO_MODEL_PATH, then retry.")
        try:
            import torch
            from piano_transcription_inference import PianoTranscription
        except ImportError as exc:
            raise PipelineError("Piano transcription needs the high-resolution piano dependencies. Install the backend transcription extra and retry.") from exc
        try:
            torch.set_num_threads(min(4, torch.get_num_threads()))
            # A checked path prevents upstream from shelling out to wget and
            # silently downloading weights into the process user's home folder.
            self.model = PianoTranscription(device="cpu", checkpoint_path=str(checkpoint))
            self.model.onset_threshold = 0.3 if detail == "balanced" else 0.25
        except Exception as exc:
            raise PipelineError("The piano model could not be loaded. Reinstall its checkpoint and check the server worker log.") from exc

    def predict(self, path: Path, role: str, bpm: float):
        import numpy as np
        import pretty_midi
        from scipy.signal import resample_poly

        samples, rate = sf.read(str(path), dtype="float32")
        samples = resample_poly(samples, 320, 441) if rate == 22050 else samples
        # Onset regression needs frames on both sides of an attack. A file that
        # begins immediately with a chord otherwise loses its opening notes.
        # Supply real silence as left context, then remove it from event times.
        prefix_seconds = 0.25
        samples = np.pad(samples, (int(16000 * prefix_seconds), 0))
        result = self.model.transcribe(samples, None)
        midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        piano = pretty_midi.Instrument(program=0)
        for event in result["est_note_events"]:
            start = max(0, float(event["onset_time"]) - prefix_seconds)
            end = float(event["offset_time"]) - prefix_seconds
            if end > start and 21 <= int(event["midi_note"]) <= 108:
                piano.notes.append(pretty_midi.Note(velocity=max(1, min(127, int(event["velocity"]))),
                                                   pitch=int(event["midi_note"]),
                                                   start=start, end=end))
        midi.instruments.append(piano)
        return midi


class _GeneralEngine:
    name = "Basic Pitch on isolated sources"

    def __init__(self, detail: str):
        try:
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model, predict
        except ImportError as exc:
            raise PipelineError("Transcription is unavailable. Install the backend transcription dependencies.") from exc
        self.model = Model(ICASSP_2022_MODEL_PATH)
        self.predict_function = predict
        self.detail = detail
        self.vocal_model = None
        self.note_verifier = None
        self.verification = None
        self.bass_verifier = None
        self.bass_articulation = None
        self.bass_residual = None
        self.bass_texture = None
        self.bass_harmonic = None
        self.bass_temporal = None
        self.bass_temporal_refinement = None
        self.bass_attack_declutter = None
        self.bass_embedding_declutter = None
        self.chord_release = None
        self.left_presence = None
        self.bass_verification = None

    def predict(self, path: Path, role: str, bpm: float):
        import pretty_midi

        limits = {"bass": (21, 60), "vocals": (45, 96), "melody": (45, 96),
                  "other": (36, 96)}
        low, high = limits[role]
        verify = role == 'other' and self.detail == 'balanced'
        arrays, midi, events = self.predict_function(
            str(path), model_or_model_path=self.model,
            # Basic Pitch zeros out constrained bands in its returned arrays.
            # Retain full evidence for the verifier, exactly as during training,
            # and apply the arrangement's pitch bounds to events afterwards.
            minimum_frequency=None if verify else float(pretty_midi.note_number_to_hz(low)),
            maximum_frequency=None if verify else float(pretty_midi.note_number_to_hz(high)),
            onset_threshold=0.5 if self.detail == "balanced" else 0.4,
            frame_threshold=0.3 if self.detail == "balanced" else 0.25,
            minimum_note_length=90.0 if self.detail == "balanced" else 60.0,
            multiple_pitch_bends=False, melodia_trick=self.detail == "detailed", midi_tempo=bpm,
        )
        if role == "vocals":
            from app.services.vocal_melody import VocalMelody

            if self.vocal_model is None:
                self.vocal_model = VocalMelody()
            # Decode continuous evidence, including frames for which Basic
            # Pitch's generic event thresholds emitted no note at all.
            return self.vocal_model.predict(path, arrays, bpm)
        if role == 'bass' and self.detail == 'balanced':
            from app.services.bass_articulation import BassArticulation
            from app.services.bass_attack_declutter import BassAttackDeclutter
            from app.services.bass_embedding_declutter import BassEmbeddingDeclutter
            from app.services.chord_release import ChordRelease
            from app.services.left_presence import LeftHandPresence
            from app.services.bass_harmonic import BassHarmonic
            from app.services.bass_residual import BassResidual
            from app.services.bass_temporal import BassTemporal
            from app.services.bass_temporal_refinement import BassTemporalRefinement
            from app.services.bass_texture import BassTexture
            from app.services.bass_verifier import BassVerifier

            if self.bass_verifier is None:
                self.bass_verifier = BassVerifier()
                self.bass_articulation = BassArticulation()
                self.bass_residual = BassResidual()
                self.bass_texture = BassTexture()
                self.bass_harmonic = BassHarmonic()
                self.bass_temporal = BassTemporal()
                self.bass_temporal_refinement = BassTemporalRefinement()
                self.bass_attack_declutter = BassAttackDeclutter()
                self.bass_embedding_declutter = BassEmbeddingDeclutter(
                    Path(__file__).resolve().parents[1] / 'assets/bass-embedding-v1.npz',
                    'edc91517f39eef69e85a4c945b8fd0416d6973f952a9dcf4f8d139dc364a0955')
                self.chord_release = ChordRelease(
                    Path(__file__).resolve().parents[1] / 'assets/chord-release-v1.npz',
                    'eeef2fae2d0c4ce180af47dbb9670c5c6b82095df5f01722fb06ea2a6534b6d0')
                self.left_presence = LeftHandPresence(
                    Path(__file__).resolve().parents[1] / 'assets/left-presence-v1.npz',
                    '38899dd8dbbefafb3a2d5d2f210dc2e6db66087ffc6ee95fcae2635f5d9bbfda')
                self.bass_verification = {'model': self.bass_verifier.name,
                                          'articulation_model': self.bass_articulation.name,
                                          'residual_model': self.bass_residual.name,
                                          'texture_model': self.bass_texture.name,
                                          'harmonic_model': self.bass_harmonic.name,
                                          'temporal_model': self.bass_temporal.name,
                                          'refinement_model': self.bass_temporal_refinement.name,
                                          'attack_release_model': self.bass_attack_declutter.name,
                                          'spectral_recurrence_model': self.bass_embedding_declutter.name,
                                          'chord_release_model': self.chord_release.name,
                                          'left_presence_model': self.left_presence.name,
                                          'window_candidates': 0, 'window_rejections': 0,
                                          'window_merged_boundaries': 0, 'window_residual_rejections': 0,
                                          'window_texture_rejections': 0, 'window_harmonic_rejections': 0,
                                          'window_temporal_rejections': 0, 'window_refinement_rejections': 0,
                                          'window_attack_release_rejections': 0,
                                          'window_spectral_recurrence_rejections': 0,
                                          'window_release_corrections': 0,
                                          'window_presence_rejections': 0}
            # Bass training uses these same frequency-bounded Basic Pitch
            # arrays and events. It does not use the accompaniment decoder.
            self.bass_verification['window_candidates'] += sum(len(p.notes) for p in midi.instruments)
            self.bass_verification['window_rejections'] += self.bass_verifier.filter(path, arrays, midi)
            self.bass_verification['window_merged_boundaries'] += self.bass_articulation.filter(path, arrays, midi, self.bass_verifier)
            # Recompute note evidence after repairing holds; pre-merge features
            # would describe a different interval than the note being judged.
            self.bass_verification['window_residual_rejections'] += self.bass_residual.filter(path, arrays, midi, self.bass_verifier)
            # Acoustic evidence is measured on the actual V12 survivors; the
            # trained pair cannot invent pitches or change retained durations.
            self.bass_verification['window_texture_rejections'] += self.bass_texture.filter(path, arrays, midi)
            self.bass_verification['window_harmonic_rejections'] += self.bass_harmonic.filter(path, arrays, midi)
            self.bass_verification['window_temporal_rejections'] += self.bass_temporal.filter(path, arrays, midi)
            # The new CNN judges actual V15 survivors; previous deletions cannot return.
            self.bass_verification['window_refinement_rejections'] += self.bass_temporal_refinement.filter(path, arrays, midi)
            # V25 evaluates attack and ending evidence on post-V16 survivors.
            # It only rejects unsupported notes; retained clocks and holds stay exact.
            self.bass_verification['window_attack_release_rejections'] += self.bass_attack_declutter.filter(path, arrays, midi)
            # V32 evaluates actual V25 survivors without changing retained notes.
            self.bass_verification['window_spectral_recurrence_rejections'] += self.bass_embedding_declutter.filter(path, arrays, midi)
            # Presence sees complete V32 intervals. Release correction must
            # keep its complete approved input before applying this mask.
            proposal = self.left_presence.prepare(path, arrays, midi)
            # Independently trained releases preserve pitches and all attacks.
            self.bass_verification['window_release_corrections'] += self.chord_release.filter(path, arrays, midi)
            self.bass_verification['window_presence_rejections'] += proposal.apply(midi)
        if verify:
            from app.services.accompaniment_verifier import AccompanimentVerifier

            if self.note_verifier is None:
                self.note_verifier = AccompanimentVerifier()
                self.verification = {'model': self.note_verifier.name,
                                     'window_candidates': 0, 'window_rejections': 0}
            for part in midi.instruments:
                # Basic Pitch's maximum_frequency bound is exclusive.
                part.notes = [n for n in part.notes if low <= n.pitch < high]
            self.verification['window_candidates'] += sum(len(p.notes) for p in midi.instruments)
            self.verification['window_rejections'] += self.note_verifier.filter(path, arrays, midi)
        return midi


def transcribe(audio_path: Path, midi_path: Path, options: ScoreOptions, *,
               progress_callback: Callable[[float], None] | None = None,
               piano_model_path: Path | None = None,
               _stage_trace: Callable[[str, list], None] | None = None) -> dict:
    """Separate full mixes before inference; use a dedicated model for solo piano.

    Full-mix output is a piano arrangement, not an exact original piano score.
    No unavailable engine is silently replaced with a different one.

    _stage_trace, when provided, is called with (stage_name, notes_snapshot) after
    each pipeline mutation.  It is never called in normal production runs.
    """
    import pretty_midi

    bpm, warnings = estimate_tempo(audio_path, options.tempo_bpm)
    mode, detail = options.transcription_mode, options.detail
    separator = None
    if mode == "piano":
        engine = _PianoEngine(piano_model_path, detail)
        roles = ["piano"]
    else:
        engine = _GeneralEngine(detail)
        roles = ["melody"]
        if mode == "full_mix":
            from app.services.source_separation import StemSeparator

            separator = StemSeparator()
            roles = ["vocals", "bass", "other"]
            warnings.append("Full-song mode makes a piano arrangement from separated vocals, bass and accompaniment. It cannot recover an exact original piano score; review overlapping instruments and missing notes.")
    # Build the harmonic analyzer once from the full source audio (stereo OK).
    # This gives the richest harmonic signal for chord-tone filtering and is
    # constructed before separation so it reflects the complete mix.
    harmonic_analyzer = None
    if mode == "full_mix" and detail == "balanced":
        try:
            from app.services.harmonic_analysis import HarmonicAnalyzer

            harmonic_analyzer = HarmonicAnalyzer(audio_path)
        except Exception:
            # Harmonic analysis is optional; silently skip if librosa is absent
            # or the file is too short / silent.
            pass
    parts = {role: pretty_midi.Instrument(program=0, name=role.title()) for role in roles}
    boundaries = {role: {} for role in roles}
    duration = sf.info(str(audio_path)).duration
    with TemporaryDirectory(prefix="transcription-", dir=audio_path.parent) as temporary:
        directory = Path(temporary)
        chunk_path = directory / "chunk.wav"
        for offset, core_start, core_end in _audio_chunks(audio_path, chunk_path,
                                                        allow_stereo=mode == "full_mix"):
            import numpy as np

            samples, _ = sf.read(str(chunk_path), dtype="float32")
            has_signal = bool(np.max(np.abs(samples)) >= 1e-6)
            del samples
            sources = (separator.separate(chunk_path, directory) if separator else {roles[0]: chunk_path}) if has_signal else {}
            for role in roles:
                if role not in sources:
                    boundaries[role] = {}
                    continue
                chunk_midi = engine.predict(sources[role], role, bpm)
                boundaries[role] = _append_chunk_notes(parts[role], chunk_midi, offset,
                                                       core_start, core_end, boundaries[role])
                del chunk_midi
            if progress_callback:
                progress_callback(min(1.0, core_end / duration))

    raw_count = sum(len(part.notes) for part in parts.values())
    # The lead supplies the rhythm when it has sufficient evidence. Dense
    # backing chords otherwise outvote it and can distort repeated-note spacing.
    timing_notes = [item for part in parts.values() for item in part.notes]
    if mode == 'full_mix' and len({round(n.start, 3) for n in parts['vocals'].notes[:64]}) >= 8:
        timing_notes = parts['vocals'].notes
    original_bpm = bpm
    if options.tempo_bpm is None:
        bpm = refine_repeat_tempo(timing_notes, bpm)
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=480)
    numerator, denominator = map(int, options.time_signature.split("/"))
    midi.time_signature_changes.append(pretty_midi.TimeSignature(numerator, denominator, 0))
    timing_offset = estimate_grid_phase(timing_notes, tempo_bpm=bpm, grid=options.grid)
    if _stage_trace is not None:
        for role, part in parts.items():
            _stage_trace(f"raw_detector_{role}", list(part.notes))
    retained = {}
    for role, part in parts.items():
        for item in part.notes:
            item.start = max(0, item.start - timing_offset)
            item.end = max(item.start, item.end - timing_offset)
        before = len(part.notes)
        if role == 'vocals' and options.grid == 'eighth':
            precise_count = len(clean_notes(part.notes, role=role, detail=detail,
                                            tempo_bpm=bpm, grid='sixteenth'))
        else:
            precise_count = 0
        part.notes = clean_notes(
            part.notes, role=role, detail=detail, tempo_bpm=bpm,
            grid=options.grid,
            _trace=(lambda ns, r=role: _stage_trace(f"after_clean_{r}", ns))
            if _stage_trace is not None else None,
        )
        if precise_count > len(part.notes) + max(2, before * .1):
            warnings.append('The simple eighth-note rhythm merges some fast melody notes. Choose Precise rhythm to retain more of the tune.')
        for item in part.notes:
            item.end = min(duration, item.end)
        part.notes = [item for item in part.notes if item.end > item.start]
        retained[role] = {'detected': before, 'score': len(part.notes)}
        midi.instruments.append(part)
    melody_shift = 0
    support_changes = 0
    bass_support_changes = 0
    melody_source = "vocals"
    other_voice_limit = None
    if mode == "full_mix":
        # Apply pYIN-based note trimming to the vocals part when it has content.
        # This removes harmonics and trims note tails not supported by the
        # monophonic pitch tracker.  Runs only on the full_mix path where
        # the vocals stem is an isolated source; has no effect on piano mode.
        # audio_path is the normalized mono 22050 Hz input to transcription.
        if parts['vocals'].notes:
            try:
                from app.services.vocal_refinement import refine_vocals

                class _VocalsMidi:  # minimal duck-type for refine_vocals
                    def __init__(self, part):
                        self.instruments = [part]

                refine_vocals(audio_path, _VocalsMidi(parts['vocals']))
            except Exception:
                # Vocal refinement is optional; skip if librosa is unavailable
                # or the audio is not suitable for pyin analysis.
                pass
        # Melody fallback: when Demucs routes melody to the `other` stem instead
        # of `vocals`, the vocals part is empty.  Extract high `other` notes and
        # re-run them through the monophonic vocal cleaner to recover the melody.
        if len(parts['vocals'].notes) < 3:
            other_high = [n for n in parts['other'].notes if n.pitch >= 60]
            fallback_notes = clean_notes(
                other_high, role='vocals', detail=detail,
                tempo_bpm=bpm, grid=options.grid,
            )
            if fallback_notes:
                melody_source = "other"
                parts['vocals'].notes = fallback_notes
                # Remove the exact melody notes from `other` to avoid double-counting,
                # while keeping other chord tones at the same onset.
                # Both the input (from clean_notes role='other') and the output
                # (from clean_notes role='vocals') share the same quantization step
                # (same bpm + grid), so (pitch, quantized_start) keys match exactly.
                fallback_keys = {(n.pitch, round(n.start, 6)) for n in fallback_notes}
                parts['other'].notes = [
                    n for n in parts['other'].notes
                    if (n.pitch, round(n.start, 6)) not in fallback_keys
                ]
                # Melody now came from `other`, so keep up to 2 backing voices from
                # the same stem (covering the remaining chord tones after melody removal).
                other_voice_limit = 2
                retained['vocals']['score'] = len(parts['vocals'].notes)
                retained['other']['score'] = len(parts['other'].notes)
                if _stage_trace is not None:
                    _stage_trace("after_melody_fallback_vocals", list(parts['vocals'].notes))
                    _stage_trace("after_melody_fallback_other", list(parts['other'].notes))
        melody_shift = arrange_melody_register(parts)
        if _stage_trace is not None:
            _stage_trace("after_arrange_melody_register_vocals",
                         list(parts['vocals'].notes))
        # Reconcile duplicate low keys before choosing accompaniment voices,
        # so a redundant bass detection cannot occupy a backing voice slot.
        bass_support_changes = preserve_bass_releases(parts)
        if _stage_trace is not None:
            for role, part in parts.items():
                _stage_trace(f"after_preserve_bass_releases_{role}", list(part.notes))
        # When the melody was extracted from `other` via fallback, we do NOT filter
        # remaining `other` notes to those below the melody, because the extracted
        # melody may be one of several chord tones rather than the highest note.
        # Passing melody=None disables the pitch-filter while voice_limit still
        # caps the number of backing voices.
        melody_for_reduce = None if melody_source == 'other' else parts['vocals'].notes
        parts['other'].notes = reduce_accompaniment(
            parts['other'].notes, detail=detail, melody=melody_for_reduce,
            harmonic_analyzer=harmonic_analyzer,
            voice_limit=other_voice_limit,
            _trace=(lambda ns: _stage_trace("after_reduce_accompaniment_other", ns))
            if _stage_trace is not None else None,
        )
        support_changes = preserve_melody_releases(parts)
        if _stage_trace is not None:
            for role, part in parts.items():
                _stage_trace(f"after_preserve_melody_releases_{role}", list(part.notes))
        balance_piano_arrangement(parts)
        for role, part in parts.items():
            retained[role]['score'] = len(part.notes)
    if _stage_trace is not None:
        for role, part in parts.items():
            _stage_trace(f"final_midi_{role}", list(part.notes))
    notes = [item for part in midi.instruments for item in part.notes]
    key_signature = estimate_key(notes)
    if not notes:
        warnings.append("No pitched notes were detected. Silence, percussion, very short clips or an unsuitable source may produce a score of rests.")
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(midi_path))
    engine_name = f"Demucs htdemucs + {engine.name} + Vocadito melody decoder v1" if separator else engine.name
    verification = getattr(engine, 'verification', None)
    if verification:
        engine_name += f" + {verification['model']}"
    bass_verification = getattr(engine, 'bass_verification', None)
    if bass_verification:
        engine_name += f" + {bass_verification['model']}"
        if bass_verification.get('articulation_model'):
            engine_name += f" + {bass_verification['articulation_model']}"
        if bass_verification.get('residual_model'):
            engine_name += f" + {bass_verification['residual_model']}"
        if bass_verification.get('texture_model'):
            engine_name += f" + {bass_verification['texture_model']}"
        if bass_verification.get('harmonic_model'):
            engine_name += f" + {bass_verification['harmonic_model']}"
        if bass_verification.get('temporal_model'):
            engine_name += f" + {bass_verification['temporal_model']}"
        if bass_verification.get('refinement_model'):
            engine_name += f" + {bass_verification['refinement_model']}"
        if bass_verification.get('attack_release_model'):
            engine_name += f" + {bass_verification['attack_release_model']}"
        if bass_verification.get('spectral_recurrence_model'):
            engine_name += f" + {bass_verification['spectral_recurrence_model']}"
        if bass_verification.get('chord_release_model'):
            engine_name += f" + {bass_verification['chord_release_model']}"
        if bass_verification.get('left_presence_model'):
            engine_name += f" + {bass_verification['left_presence_model']}"
    return {"engine": engine_name,
            "accompaniment_verification": verification,
            "bass_verification": bass_verification,
            "tempo_bpm": bpm, "note_count": len(notes), "raw_note_count": raw_count,
            "key_signature": key_signature, "transcription_mode": mode,
            "timing_offset_seconds": timing_offset,
            "tempo_refinement_bpm": bpm - original_bpm,
            "melody_octave_shift": melody_shift // 12, "notes_by_source": retained,
            "support_notes_changed_for_melody": support_changes,
            "support_notes_changed_for_bass": bass_support_changes,
            "melody_source": melody_source,
            "duration_seconds": duration, "sources": list(parts), "warnings": warnings}
