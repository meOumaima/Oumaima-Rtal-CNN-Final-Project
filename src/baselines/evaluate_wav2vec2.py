# evaluate_wav2vec2.py
# Evaluate a Wav2Vec2 model (CTC) on a test split.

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

from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

sys.path.insert(0, str(Path(__file__).parent))
from arabic_norm import normalize

PROJECT_ROOT = Path(r"C:\Users\HP\Desktop\CNN\Project")
SPLIT_DIR = PROJECT_ROOT / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TARGET_SR = 16000
MAX_AUDIO_SECONDS = 30

def short_name(model_id: str) -> str:
    if "xlsr-53" in model_id:
        return "wav2vec2_xlsr53"
    if "xls-r-300m" in model_id:
        return "wav2vec2_xlsr300m"
    name = Path(model_id).name or model_id
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40]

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

from jiwer import wer as jiwer_wer, cer as jiwer_cer

def compute_all_metrics(predictions, references):
    out = {}
    for mode in ["raw", "strip_diacritics", "normalize_letters"]:
        preds_n = [normalize(p, mode) for p in predictions]
        refs_n = [normalize(r, mode) for r in references]
        out[f"wer_{mode}"] = jiwer_wer(refs_n, preds_n)
        out[f"cer_{mode}"] = jiwer_cer(refs_n, preds_n)
    return out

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

    print(f"\nLoading model: {args.model}")
    processor = Wav2Vec2Processor.from_pretrained(args.model)
    model = Wav2Vec2ForCTC.from_pretrained(args.model).to(device)
    model.eval()

    split_path = SPLIT_DIR / f"{args.split}_test.csv"
    df = pd.read_csv(split_path)
    if args.limit:
        df = df.head(args.limit).copy()
    print(f"Loaded {len(df)} test samples from {split_path.name}")

    tag = short_name(args.model)
    results = []
    t_start = time.time()

    print("\nRunning inference...")
    for i, row in enumerate(tqdm(df.itertuples(), total=len(df))):
        try:
            audio = load_audio(row.audio_path)
            
            # Wav2Vec2 processor expects a list of numpy arrays for batched, or single array
            inputs = processor(audio, sampling_rate=TARGET_SR, return_tensors="pt", padding=True).input_values.to(device)

            with torch.no_grad():
                logits = model(inputs).logits

            # CTC Greedy Decode
            predicted_ids = torch.argmax(logits, dim=-1)
            pred = processor.batch_decode(predicted_ids)[0].strip()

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
                "audio_path": row.audio_path, "surah": row.surah, "ayah_num": row.ayah_num,
                "reciter": row.reciter, "gender": row.gender, "reference": row.text, "prediction": "",
            })

    elapsed = time.time() - t_start
    print(f"\nInference done in {elapsed:.1f}s  ({elapsed/len(df):.2f}s/sample)")

    res_df = pd.DataFrame(results)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = RESULTS_DIR / f"{tag}_{args.split}_{timestamp}.csv"
    res_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Per-sample results saved: {out_csv}")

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

    summary_path = RESULTS_DIR / f"{tag}_{args.split}_{timestamp}_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {args.model}\nSplit: {args.split}_test ({len(res_df)} samples)\n")
        f.write(f"Time: {elapsed:.1f}s ({elapsed/len(df):.2f}s/sample)\n\nMetrics:\n")
        for k, v in metrics.items():
            f.write(f"  {k:25s}  {v:.4f}\n")
    print(f"\nSummary saved: {summary_path}")

if __name__ == "__main__":
    main()