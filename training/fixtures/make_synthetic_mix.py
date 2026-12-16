"""Generate a synthetic mixed fixture for pipeline tracing.

Produces a 20-second stereo 44100 Hz WAV containing:
  - A simple sine-wave chord progression (piano-register, 'other' stem role)
  - A bass pulse sequence ('bass' stem role)
  - A slow repeating melody line ('vocals' stem role)

Also writes a reference note list JSON that covers all note events.

No user audio is used. Deterministic from fixed parameters.
Run with: python training/fixtures/make_synthetic_mix.py
"""

import json
import struct
from pathlib import Path

import numpy as np

RATE = 44100
DURATION = 20.0
OUTPUT_DIR = Path(__file__).parent


def sine(pitch_midi, start_s, dur_s, velocity, rate=RATE, fade=0.01):
    freq = 440.0 * 2 ** ((pitch_midi - 69) / 12)
    t = np.linspace(0, dur_s, int(dur_s * rate), endpoint=False)
    wave = np.sin(2 * np.pi * freq * t)
    envelope = np.ones_like(t)
    fade_samples = int(fade * rate)
    if fade_samples > 0 and len(t) > 2 * fade_samples:
        envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
        envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)
    return wave * envelope * (velocity / 127.0) * 0.4


def write_wav(path, samples, rate=RATE):
    samples_int = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    data = samples_int.tobytes()
    with open(path, 'wb') as f:
        # RIFF header
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + len(data)))
        f.write(b'WAVE')
        # fmt chunk
        f.write(b'fmt ')
        f.write(struct.pack('<I', 16))
        f.write(struct.pack('<HHIIHH', 1, 1, rate, rate * 2, 2, 16))
        # data chunk
        f.write(b'data')
        f.write(struct.pack('<I', len(data)))
        f.write(data)


def make_fixture():
    total = int(DURATION * RATE)
    mix = np.zeros(total)
    notes = []

    # --- Melody line (vocals role, MIDI 60-72, every 1.5 s) ---
    melody_pitches = [64, 67, 65, 69, 67, 71, 69, 72, 71, 69, 67, 65, 64]
    for i, pitch in enumerate(melody_pitches):
        start = i * 1.5
        dur = 1.2
        if start + dur > DURATION:
            break
        vel = 85
        segment = sine(pitch, start, dur, vel)
        offset = int(start * RATE)
        mix[offset:offset + len(segment)] += segment
        notes.append(dict(pitch=pitch, start=round(start, 4),
                          end=round(start + dur, 4), velocity=vel, role='vocals'))

    # --- Chord progression (other role, triads, every 2 s) ---
    chords = [
        [60, 64, 67],   # C major
        [62, 65, 69],   # D minor
        [60, 64, 67],   # C major
        [59, 62, 67],   # G7 (partial)
        [60, 64, 67],   # C major
        [57, 60, 64],   # A minor
        [60, 64, 67],   # C major
        [59, 62, 67],   # G7
        [60, 64, 67],   # C major
        [60, 64, 67],   # C major
    ]
    for i, chord in enumerate(chords):
        start = i * 2.0
        dur = 1.6
        if start + dur > DURATION:
            break
        for pitch in chord:
            vel = 72
            segment = sine(pitch, start, dur, vel)
            offset = int(start * RATE)
            mix[offset:offset + len(segment)] += segment
            notes.append(dict(pitch=pitch, start=round(start, 4),
                              end=round(start + dur, 4), velocity=vel, role='other'))

    # --- Bass line (bass role, MIDI 36-48, every beat ~0.5 s) ---
    bass_pitches = [36, 36, 43, 43, 36, 36, 41, 41,
                    36, 36, 43, 43, 36, 36, 41, 41,
                    36, 36, 43, 43, 36, 36, 41, 41,
                    36, 36, 43, 43, 36, 36, 41, 41,
                    36, 36, 43, 43, 36, 36, 41, 41]
    for i, pitch in enumerate(bass_pitches):
        start = i * 0.5
        dur = 0.4
        if start + dur > DURATION:
            break
        vel = 78
        segment = sine(pitch, start, dur, vel)
        offset = int(start * RATE)
        mix[offset:offset + len(segment)] += segment
        notes.append(dict(pitch=pitch, start=round(start, 4),
                          end=round(start + dur, 4), velocity=vel, role='bass'))

    # Normalize mix
    peak = np.max(np.abs(mix))
    if peak > 0:
        mix = mix * (0.85 / peak)

    wav_path = OUTPUT_DIR / 'synthetic-mix.wav'
    ref_path = OUTPUT_DIR / 'synthetic-mix-reference.json'

    write_wav(wav_path, mix)

    # Save reference
    ref = dict(
        description='Synthetic mixed fixture for pipeline tracing. '
                    'No user audio. Deterministic sine-wave mix.',
        rate=RATE,
        duration=DURATION,
        note_count=len(notes),
        notes=sorted(notes, key=lambda n: (n['start'], n['pitch'])),
    )
    ref_path.write_text(json.dumps(ref, indent=2) + '\n')

    print(f'Written: {wav_path}  ({len(mix) / RATE:.1f} s)')
    print(f'Written: {ref_path}  ({len(notes)} reference notes)')


if __name__ == '__main__':
    make_fixture()
