# evaluate.py
# Evaluate a Whisper model on a test split and save per-sample + summary results.

import argparse
import sys
import time
from pathlib import Path
import datetime

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import librosa
from tqdm import tqdm

from transformers import WhisperProcessor, WhisperForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from arabic_norm import normalize


# ==================================================================
# CONFIG
# ==================================================================
PROJECT_ROOT = Path(r"/home/ubuntu/CNN_Project")
SPLIT_DIR = PROJECT_ROOT / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TARGET_SR = 16000
MAX_AUDIO_SECONDS = 30


def short_name(model_id: str) -> str:
    if "tarteel-ai" in model_id:
        return "tarteel_whisper"
    if "benhadjermed" in model_id:
        return "benhadjermed"
    if model_id == "openai/whisper-base":
        return "openai_whisper_base"
    if "whisper-warsh-finetuned-final-v2" in model_id:
        return "capstone_v2"
    name = Path(model_id).name or model_id
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40]


# ==================================================================
# AUDIO
# ==================================================================
def load_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    max_len = MAX_AUDIO_SECONDS * TARGET_SR
    if len(audio) > max_len:
        audio = audio[:max_len]
    return audio


# ==================================================================
# METRICS
# ==================================================================
from jiwer import wer as jiwer_wer, cer as jiwer_cer


def compute_all_metrics(predictions, references):
    out = {}
    for mode in ["raw", "strip_diacritics", "normalize_letters"]:
        preds_n = [normalize(p, mode) for p in predictions]
        refs_n = [normalize(r, mode) for r in references]
        out[f"wer_{mode}"] = jiwer_wer(refs_n, preds_n)
        out[f"cer_{mode}"] = jiwer_cer(refs_n, preds_n)
    return out


# ==================================================================
# MAIN
# ==================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True, choices=["holdout", "random"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ---- Load model ----
    print(f"\nLoading model: {args.model}")
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device)
    model.eval()

    # Compute the forced decoder ids for Arabic transcription and
    # attach them to both the model config and generation config.
    forced_ids = processor.get_decoder_prompt_ids(language="arabic", task="transcribe")
    model.config.forced_decoder_ids = forced_ids
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = forced_ids
    model.generation_config.language = None
    model.generation_config.task = None
    print(f"  Using forced_decoder_ids for Arabic transcription (len={len(forced_ids)})")

    # ---- Load split ----
    split_path = SPLIT_DIR / f"{args.split}_test.csv"
    if not split_path.exists():
        print(f"ERROR: split file not found: {split_path}")
        sys.exit(1)
    df = pd.read_csv(split_path)
    if args.limit:
        df = df.head(args.limit).copy()
    print(f"Loaded {len(df)} test samples from {split_path.name}")

    # ---- Inference loop ----
    tag = short_name(args.model)
    results = []
    t_start = time.time()

    print("\nRunning inference...")
    for i, row in enumerate(tqdm(df.itertuples(), total=len(df))):
        try:
            audio = load_audio(row.audio_path)
            inputs = processor(
                audio,
                sampling_rate=TARGET_SR,
                return_tensors="pt",
            ).input_features.to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    inputs,
                    max_new_tokens=225,
                )
            pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            results.append({
                "audio_path": row.audio_path,
                "surah": row.surah,
                "ayah_num": row.ayah_num,
                "reciter": row.reciter,
                "gender": row.gender,
                "reference": row.text,
                "prediction": pred,
            })
        except Exception as e:
            print(f"\n[WARN] sample {i} failed: {e}")
            results.append({
                "audio_path": row.audio_path,
                "surah": row.surah,
                "ayah_num": row.ayah_num,
                "reciter": row.reciter,
                "gender": row.gender,
                "reference": row.text,
                "prediction": "",
            })

    elapsed = time.time() - t_start
    print(f"\nInference done in {elapsed:.1f}s  ({elapsed/len(df):.2f}s/sample)")

    # ---- Save per-sample ----
    res_df = pd.DataFrame(results)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = RESULTS_DIR / f"{tag}_{args.split}_{timestamp}.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Per-sample results saved: {out_csv}")

    # ---- Metrics ----
    metrics = compute_all_metrics(
        predictions=res_df["prediction"].tolist(),
        references=res_df["reference"].tolist(),
    )
    print("\n" + "=" * 60)
    print(f"RESULTS: {tag}  on  {args.split}_test  ({len(res_df)} samples)")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:25s}  {v:.4f}  ({v*100:.2f}%)")

    print("\nWER by gender (normalize_letters):")
    for g in sorted(res_df["gender"].unique()):
        sub = res_df[res_df["gender"] == g]
        if len(sub) == 0:
            continue
        p = [normalize(x, "normalize_letters") for x in sub["prediction"].tolist()]
        r = [normalize(x, "normalize_letters") for x in sub["reference"].tolist()]
        w = jiwer_wer(r, p)
        print(f"  {g:6s}  n={len(sub):5d}  WER={w:.4f}  ({w*100:.2f}%)")

    # ---- Save summary ----
    summary_path = RESULTS_DIR / f"{tag}_{args.split}_{timestamp}_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Split: {args.split}_test ({len(res_df)} samples)\n")
        f.write(f"Time: {elapsed:.1f}s ({elapsed/len(df):.2f}s/sample)\n")
        f.write("\nMetrics:\n")
        for k, v in metrics.items():
            f.write(f"  {k:25s}  {v:.4f}\n")
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()