import numpy as np, pandas as pd, soundfile as sf, librosa
from jiwer import wer as jwer, cer as jcer
from arabic_norm import normalize

PROJECT = "/home/ubuntu/CNN_Project"
SR = 16000
MAX_SEC = 30

def fix_path(p):
    parts = p.split("\\")
    return f"{PROJECT}/DataPrep/{parts[-2]}/{parts[-1]}"

def load_audio(path):
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return audio[: MAX_SEC * SR]

def read_split(name):
    df = pd.read_csv(f"{PROJECT}/splits/{name}.csv")
    df["audio_path"] = df["audio_path"].apply(fix_path)
    return df

def score(refs, hyps, mode):
    r = [normalize(str(x), mode) for x in refs]
    h = [normalize(str(x), mode) for x in hyps]
    keep = [i for i, x in enumerate(r) if x.strip()]
    r = [r[i] for i in keep]
    h = [h[i] for i in keep]
    return jwer(r, h), jcer(r, h)

def full_report(df):
    out = {}
    for mode in ["raw", "strip_diacritics", "normalize_letters"]:
        w, c = score(df["text"].tolist(), df["prediction"].tolist(), mode)
        out[f"wer_{mode}"] = w
        out[f"cer_{mode}"] = c
    for col in ["gender", "reciter"]:
        if col in df.columns:
            for g, sub in df.groupby(col):
                w, _ = score(sub["text"].tolist(), sub["prediction"].tolist(), "normalize_letters")
                out[f"wer_norm_{col}_{g}"] = w
    out["n_empty_predictions"] = int((df["prediction"].astype(str).str.strip() == "").sum())
    out["n_test_samples"] = int(len(df))
    return out

def whisper_predict(model, processor, df, bs=16):
    import torch
    model.to("cuda").eval()
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="arabic", task="transcribe")
    model.config.suppress_tokens = []
    model.generation_config.language = None
    model.generation_config.task = None
    preds, paths = [], df["audio_path"].tolist()
    for i in range(0, len(paths), bs):
        audios = [load_audio(p) for p in paths[i:i + bs]]
        feats = processor.feature_extractor(audios, sampling_rate=SR, return_tensors="pt").input_features.to("cuda")
        with torch.no_grad():
            ids = model.generate(feats, max_new_tokens=225)
        preds += [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        print(f"  predicted {min(i + bs, len(paths))}/{len(paths)}", flush=True)
    return preds

def ctc_predict(model, processor, df):
    import torch
    model.to("cuda").eval()
    preds = []
    for k, p in enumerate(df["audio_path"].tolist()):
        inp = processor(load_audio(p), sampling_rate=SR, return_tensors="pt").input_values.to("cuda")
        with torch.no_grad():
            logits = model(inp).logits
        ids = torch.argmax(logits, dim=-1)
        preds.append(processor.batch_decode(ids)[0].strip())
        if (k + 1) % 100 == 0:
            print(f"  predicted {k + 1}/{len(df)}", flush=True)
    return preds
