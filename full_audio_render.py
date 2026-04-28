"""Render all quiz bowl question sets to WAV files using Kokoro TTS.

Resumable: completed files are skipped. Atomic writes (write to .tmp, then
rename) ensure no partially-written files survive an ungraceful exit.
"""

import json
import os
import re
import numpy as np
import soundfile as sf
import onnxruntime as rt
from kokoro_onnx import Kokoro
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

MODEL_PATH = "models/kokoro-v1.0.onnx"
VOICES_PATH = "models/voices-v1.0.bin"
VOICE = "af_heart"
SPEED = 0.9
LIB_DIR = "lib"
SILENCE_SECS = 1.5
# Each worker loads its own model copy. Raise for more parallelism at the cost
# of RAM; lower if you're memory-constrained.
NUM_WORKERS = 8

DATASETS = [
    ("nsc", "nsc_qs.json"),
    ("lit", "lit_qs.json"),
    ("afa", "afa_qs.json"),
    ("sci", "sci_qs.json"),
]

_kokoro = None


def _worker_init(model_path: str, voices_path: str, intra_threads: int) -> None:
    global _kokoro
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    sess = rt.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=opts)
    _kokoro = Kokoro.from_session(sess, voices_path)


def _render_one(args: tuple[str, str, str]) -> None:
    path, q_text, a_text = args
    silence = np.zeros(int(SILENCE_SECS * 24000), dtype=np.float32)
    q_samples, sr = _kokoro.create(q_text, voice=VOICE, speed=SPEED, lang="en-us")
    a_samples, _ = _kokoro.create(f"ANSWER: {a_text}", voice=VOICE, speed=SPEED, lang="en-us")
    audio = np.concatenate([q_samples, silence, a_samples])
    tmp = path + ".tmp"
    sf.write(tmp, audio, sr, format="WAV")
    os.rename(tmp, path)


def sanitize_name(name: str) -> str:
    name = name.replace(" ", "_")
    name = re.sub(r"[^\w\-]", "", name)
    return name


def clean_question(text: str) -> str:
    text = re.sub(r"\(\*\)", "POWERMARK", text)
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\)", "", text)
    text = re.sub(r"\s+/\s+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r" {2,}", " ", text).strip()
    return text


def clean_answer(text: str) -> str:
    text = re.sub(r'\("[^"]*"\)', "", text)
    text = re.sub(r" {2,}", " ", text).strip()
    return text


def build_question_list() -> list[tuple[str, str, str]]:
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
                        questions.append((path, clean_question(q["question"]), clean_answer(q["answer"])))
        else:
            for set_name_raw, packets_data in data.items():
                set_name = sanitize_name(set_name_raw)
                for packet_str in sorted(packets_data.keys(), key=int):
                    for q in packets_data[packet_str]:
                        qnum = q["question_number"] or 0
                        fname = f"{set_name}-{packet_str}-{qnum}.wav"
                        path = os.path.join(LIB_DIR, cat, fname)
                        questions.append((path, clean_question(q["question"]), clean_answer(q["answer"])))
    return questions


def main():
    all_questions = build_question_list()

    for d in {os.path.dirname(p) for p, _, _ in all_questions}:
        os.makedirs(d, exist_ok=True)

    to_render = [(p, q, a) for p, q, a in all_questions if not os.path.exists(p)]
    already_done = len(all_questions) - len(to_render)
    print(f"{len(all_questions)} total, {already_done} already done, {len(to_render)} to render.")

    if not to_render:
        print("Nothing to do.")
        return
    
    cpu_ct = round(cpu_count() * .75) # Just to leave some extra stuff
    intra_threads = max(1, cpu_ct // NUM_WORKERS)
    print(f"Using {NUM_WORKERS} workers, {intra_threads} ONNX threads each ({NUM_WORKERS * intra_threads} cores total).")

    with Pool(
        processes=NUM_WORKERS,
        initializer=_worker_init,
        initargs=(MODEL_PATH, VOICES_PATH, intra_threads),
    ) as pool:
        with tqdm(
            total=len(all_questions),
            initial=already_done,
            unit="q",
            dynamic_ncols=True,
            smoothing=0.05,
        ) as pbar:
            for _ in pool.imap_unordered(_render_one, to_render):
                pbar.update(1)

    print("Done — all questions rendered.")


if __name__ == "__main__":
    main()
