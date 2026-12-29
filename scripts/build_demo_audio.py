"""Build studio-mastered Apple voiceover (Daniel UK) + subtle ambient optical underscore."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
VOICE = "Daniel (English (UK))"

OUT_DIR = Path(
    "/Users/sumesh/.gemini/antigravity/brain/a0de635e-99cc-4d20-9d69-a8616a6c2712/scratch/audio"
)

# Tight, punchy, scientifically honest script (~54-56s total including breathing pauses)
SEGMENTS: list[tuple[str, str, float]] = [
    (
        "00_open",
        "Hospitals run multiple AI models on the same patient, yet monitor each one alone.",
        0.35,
    ),
    (
        "01_problem",
        "When a kidney-injury alert triggers treatment, outcomes shift for a mortality model beside it. "
        "Model B looks worse simply because Model A worked.",
        0.38,
    ),
    (
        "02_river",
        "Crosstalk pairs both worlds under common random numbers, estimating apparent and true "
        "interactions across five channels with a doubly robust A-I-P-W U statistic.",
        0.38,
    ),
    (
        "03_coverage",
        "Across two hundred null seeds, A-I-P-W hits ninety-two point five percent coverage, "
        "with fuzzy regression discontinuity when thresholds break overlap.",
        0.38,
    ),
    (
        "04_gate",
        "Its always-valid e-process gate stays locked on false drift, opens only on true degradation, "
        "and cuts repeated-look false alarms from twenty-two point five to one point five percent.",
        0.40,
    ),
    (
        "05_standards",
        "Shapley prisms decompose concurrent alerts. Exports match Epic Seismometer and H-L-7 C-D-S Hooks, "
        "pre-registered for eh-LYE-uh one and two.",
        0.38,
    ),
    (
        "06_close",
        "Crosstalk. Open-source causal monitoring for clinical AI. Research software only, not a medical device.",
        0.95,
    ),
]


def ffprobe_dur(path: Path) -> float:
    return float(
        subprocess.check_output(
            [
                FFPROBE,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
        ).strip()
    )


def build_ambient_pad(total_sec: float, sr: int = 48000) -> Path:
    """Generate a subtle, warm, royalty-free optical ambient pad underscore."""
    n = int(total_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Lush low Cmaj9 harmonic voicings (C2, G2, B2, D3, E3) with ultra-slow shimmer
    freqs = [
        (65.41, 0.30, 0.08),
        (98.00, 0.22, 0.11),
        (123.47, 0.14, 0.06),
        (146.83, 0.11, 0.09),
        (164.81, 0.09, 0.05),
    ]
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for f, amp, lfo_hz in freqs:
        mod_l = 0.72 + 0.28 * np.sin(2 * np.pi * lfo_hz * t)
        mod_r = 0.72 + 0.28 * np.cos(2 * np.pi * lfo_hz * t)
        left += amp * mod_l * np.sin(2 * np.pi * (f - 0.12) * t)
        right += amp * mod_r * np.sin(2 * np.pi * (f + 0.12) * t)

    # Gentle fade in (1.8s) and fade out (2.4s)
    env = np.ones(n, dtype=np.float64)
    fi = min(n, int(1.8 * sr))
    fo = min(n, int(2.4 * sr))
    env[:fi] = np.linspace(0.0, 1.0, fi) ** 1.5
    env[-fo:] = np.linspace(1.0, 0.0, fo) ** 1.6
    # Subtle low gain (~-26 dB under mastered voice)
    stereo = np.stack([left * env, right * env], axis=1) * 0.062
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)
    pad_path = OUT_DIR / "ambient_pad.wav"
    wavfile.write(str(pad_path), sr, pcm)
    return pad_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lead_in = 0.55
    timeline: list[dict[str, float | str]] = []
    inputs: list[Path] = []
    cursor = lead_in

    for name, text, gap_after in SEGMENTS:
        aiff = OUT_DIR / f"{name}.aiff"
        wav = OUT_DIR / f"{name}.wav"
        subprocess.run(["say", "-v", VOICE, "-r", "202", "-o", str(aiff), text], check=True)
        subprocess.run(
            [
                FFMPEG,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(aiff),
                "-af",
                (
                    "silenceremove=start_periods=1:start_threshold=-45dB,"
                    "areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
                    "highpass=f=85,equalizer=f=240:t=q:w=1.2:g=1.6,"
                    "equalizer=f=3400:t=q:w=1.1:g=2.3,"
                    "acompressor=threshold=-18dB:ratio=2.8:attack=12:release=140,"
                    "loudnorm=I=-15.5:TP=-1.5:LRA=7"
                ),
                "-ar",
                "48000",
                "-ac",
                "2",
                str(wav),
            ],
            check=True,
        )
        dur = ffprobe_dur(wav)
        timeline.append(
            {
                "id": name,
                "start": round(cursor, 3),
                "voice_end": round(cursor + dur, 3),
                "scene_end": round(cursor + dur + gap_after, 3),
                "dur": round(dur, 3),
                "gap": gap_after,
            }
        )
        inputs.append(wav)
        cursor += dur + gap_after

    total_sec = round(cursor, 3)
    print(f"Voiceover timeline total: {total_sec:.2f}s (must be < 60.0s)")
    assert total_sec < 59.5, f"Too long: {total_sec:.2f}s"

    # Assemble single exact-timed voice track using ffmpeg adelay + amix (normalize=0)
    cmd = [FFMPEG, "-y", "-loglevel", "error"]
    for p in inputs:
        cmd += ["-i", str(p)]
    pad_wav = build_ambient_pad(total_sec)
    cmd += ["-i", str(pad_wav)]

    filters = []
    labels = []
    for i, item in enumerate(timeline):
        ms = round(float(item["start"]) * 1000)
        filters.append(f"[{i}:a]adelay={ms}|{ms}[v{i}]")
        labels.append(f"[v{i}]")
    pad_idx = len(inputs)
    filters.append(
        f"{''.join(labels)}[{pad_idx}:a]amix=inputs={len(labels) + 1}:duration=longest:normalize=0,"
        f"alimiter=limit=0.92[out]"
    )
    master = OUT_DIR / "master_mix.wav"
    cmd += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[out]",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-t",
        str(total_sec),
        str(master),
    ]
    subprocess.run(cmd, check=True)

    meta = {
        "voice": VOICE,
        "total_sec": total_sec,
        "segments": timeline,
        "master_wav": str(master),
    }
    (OUT_DIR / "timeline.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
