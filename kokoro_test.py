"""Test Kokoro TTS by rendering one packet of PACE NSC questions to audio files."""

import json
import os
import soundfile as sf
from kokoro_onnx import Kokoro

OUTPUT_DIR = "./test/pack1"
VOICE = "af_heart"  # warm American female voice; good for quiz bowl reading
SPEED = 0.9         # slightly slower than default for clarity


def load_packet(path: str = "nsc_qs.json", year: str = "2025", packet: str = "1") -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return data[year][packet]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    kokoro = Kokoro("models/kokoro-v1.0.onnx", "models/voices-v1.0.bin")

    questions = load_packet()
    print(f"Rendering {len(questions)} questions from 2025 PACE NSC packet 1...")

    for q in questions:
        qnum = q["question_number"]
        text = q["question"]
        out_path = os.path.join(OUTPUT_DIR, f"question_{qnum}.wav")

        print(f"  Q{qnum}: {text[:60]}...")
        samples, sample_rate = kokoro.create(text, voice=VOICE, speed=SPEED, lang="en-us")
        sf.write(out_path, samples, sample_rate)

    print(f"\nDone. {len(questions)} files saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
