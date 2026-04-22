"""Render all quiz bowl question sets to WAV files using Kokoro TTS.

Resumable: on restart, deletes the last saved file and re-renders from there.
Progress is tracked with tqdm so ETA is accurate even when resuming mid-run.
"""

import json
import os
import re
import numpy as np
import soundfile as sf
import onnxruntime as rt
from kokoro_onnx import Kokoro
from tqdm import tqdm

MODEL_PATH = "models/kokoro-v1.0.onnx"
VOICES_PATH = "models/voices-v1.0.bin"
VOICE = "af_heart"
SPEED = 0.9
LIB_DIR = "lib"
SILENCE_SECS = 1.5

DATASETS = [
    ("nsc", "nsc_qs.json"),
    ("lit", "lit_qs.json"),
    ("afa", "afa_qs.json"),
    ("sci", "sci_qs.json"),
]


def sanitize_name(name: str) -> str:
    name = name.replace(" ", "_")
    name = re.sub(r"[^\w\-]", "", name)
    return name


def clean_question(text: str) -> str:
    text = re.sub(r"\(\*\)", "POWERMARK", text)
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\)", "", text)          # orphaned ) from nested parens
    text = re.sub(r"\s+/\s+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)  # space before punctuation
    text = re.sub(r" {2,}", " ", text).strip()
    return text


def clean_answer(text: str) -> str:
    # Only remove parentheticals whose content is itself wrapped in quotes: ("...")
    text = re.sub(r'\("[^"]*"\)', "", text)
    text = re.sub(r" {2,}", " ", text).strip()
    return text


def build_question_list() -> list[tuple[str, str, str]]:
    """Return ordered list of (output_path, cleaned_question, cleaned_answer)."""
    questions = []

    for cat, json_file in DATASETS:
        with open(json_file) as f:
            data = json.load(f)

        if cat == "nsc":
            years = sorted(data.keys(), key=int, reverse=True)
            for year in years:
                set_name = f"PACE_NSC_{year}"
                for packet_str in sorted(data[year].keys(), key=int):
                    for q in data[year][packet_str]:
                        qnum = q["question_number"] or 0
                        fname = f"{set_name}-{packet_str}-{qnum}.wav"
                        path = os.path.join(LIB_DIR, cat, fname)
                        questions.append((
                            path,
                            clean_question(q["question"]),
                            clean_answer(q["answer"]),
                        ))
        else:
            for set_name_raw, packets_data in data.items():
                set_name = sanitize_name(set_name_raw)
                for packet_str in sorted(packets_data.keys(), key=int):
                    for q in packets_data[packet_str]:
                        qnum = q["question_number"] or 0
                        fname = f"{set_name}-{packet_str}-{qnum}.wav"
                        path = os.path.join(LIB_DIR, cat, fname)
                        questions.append((
                            path,
                            clean_question(q["question"]),
                            clean_answer(q["answer"]),
                        ))

    return questions


def find_start_index(all_questions: list[tuple[str, str, str]]) -> int:
    """Find the last rendered file in order, delete it, and return its index."""
    last_done = -1
    for i, (path, _, _) in enumerate(all_questions):
        if os.path.exists(path):
            last_done = i

    if last_done == -1:
        return 0

    path_to_redo = all_questions[last_done][0]
    os.remove(path_to_redo)
    print(f"Resuming — re-rendering: {os.path.relpath(path_to_redo)}")
    return last_done


def main():
    print("Loading Kokoro model...")
    sess = rt.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    kokoro = Kokoro.from_session(sess, VOICES_PATH)

    all_questions = build_question_list()
    start_idx = find_start_index(all_questions)

    sample_rate = 24000
    silence = np.zeros(int(SILENCE_SECS * sample_rate), dtype=np.float32)

    remaining = len(all_questions) - start_idx
    print(f"{len(all_questions)} total questions, {start_idx} already done, {remaining} to render.")

    with tqdm(
        total=len(all_questions),
        initial=start_idx,
        unit="q",
        dynamic_ncols=True,
        smoothing=0.05,
    ) as pbar:
        for path, q_text, a_text in all_questions[start_idx:]:
            os.makedirs(os.path.dirname(path), exist_ok=True)

            pbar.set_postfix_str(os.path.relpath(path), refresh=True)

            q_samples, sr = kokoro.create(q_text, voice=VOICE, speed=SPEED, lang="en-us")
            a_samples, _ = kokoro.create(f"ANSWER: {a_text}", voice=VOICE, speed=SPEED, lang="en-us")

            audio = np.concatenate([q_samples, silence, a_samples])
            sf.write(path, audio, sr)

            pbar.update(1)

    print("Done — all questions rendered.")


if __name__ == "__main__":
    main()
