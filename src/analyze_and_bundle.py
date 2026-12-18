# analyze_and_bundle.py - reads every finished run, writes tables, comparisons, plots, and a download-ready bundle
import json, glob, os, re, shutil, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("PROJECT_ROOT", "/home/ubuntu/CNN_Project")
OUT = os.path.join(ROOT, "bundle", "Trial3_Experiments")
for d in ("code", "plots", "results", "trainer_states", "run_summaries", "predictions"):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)

# ---------- 1. load every run ----------
rows = []
for f in sorted(glob.glob(f"{ROOT}/runs/*/summary.json")):
    s = json.load(open(f)); n = s["name"]
    if n.startswith("smoke_"): continue
    m = re.search(r"_fold(\d+)", n)
    split = f"fold{m.group(1)}" if m else "main"
    setting = re.sub(r"_s\d+$", "", re.sub(r"_fold\d+", "", n))
    rows.append(dict(name=n, setting=setting, split=split, family=s["family"], init=s["init"].split("/")[-1],
                     mode=s["mode"], seed=s["seed"], lr=s["lr"], train_min=s["train_minutes"],
                     WER=round(s["wer_normalize_letters"]*100, 2), CER=round(s["cer_normalize_letters"]*100, 2),
                     WER_strip=round(s["wer_strip_diacritics"]*100, 2), WER_raw=round(s["wer_raw"]*100, 2)))
    shutil.copy(f, f"{OUT}/run_summaries/{n}_summary.json")
    d = os.path.dirname(f)
    for src, dst in ((f"{d}/trainer_state.json", f"{OUT}/trainer_states/{n}_trainer_state.json"),
                     (f"{d}/predictions.csv", f"{OUT}/predictions/{n}_predictions.csv")):
        if os.path.exists(src): shutil.copy(src, dst)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/results/all_runs.csv", index=False)
print("runs loaded:", len(df))

# ---------- 2. summary tables ----------
main = df[df.split == "main"].groupby("setting").WER.agg(["mean", "std", "count", "min"]).round(2)
main.to_csv(f"{OUT}/results/main_split_mean_sd_by_setting.csv"); print("\nMAIN SPLIT (mean, sd over seeds)\n", main)
folds = df[(df.seed == 42)].pivot_table(index="setting", columns="split", values="WER")
cols = ["main"] + [f"fold{k}" for k in range(1, 9) if f"fold{k}" in folds.columns]
folds = folds[[c for c in cols if c in folds.columns]]
folds["mean_over_splits"] = folds.mean(axis=1).round(2)
folds["n_splits"] = folds.drop(columns="mean_over_splits").notna().sum(axis=1)
folds.round(2).to_csv(f"{OUT}/results/wer_by_split_seed42.csv"); print("\nWER BY SPLIT (seed 42)\n", folds.round(2).to_string())

# ---------- 3. paired comparisons across splits (bootstrap CI) ----------
def paired(a, b, label):
    if a not in folds.index or b not in folds.index: return None
    both = folds.loc[[a, b], [c for c in folds.columns if c.startswith(("main", "fold"))]].dropna(axis=1)
    if both.shape[1] < 3: return None
    d = (both.loc[b] - both.loc[a]).values
    rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return dict(comparison=label, A=a, B=b, n_splits=len(d), mean_diff_B_minus_A=round(d.mean(), 2),
                ci_low=round(np.percentile(bs, 2.5), 2), ci_high=round(np.percentile(bs, 97.5), 2),
                B_worse_in=f"{int((d > 0).sum())}/{len(d)}")
pairs = [("W_tarteel_full", "W_tarteel_decoder", "decoder-only vs full (lr 1e-5)"),
         ("W_tarteel_full", "W_tarteel_lora", "LoRA vs full (lr 1e-5)"),
         ("W_tarteel_full", "W_general_full", "general Whisper vs Tarteel (full)"),
         ("W_tarteel_full", "V_quran_bs8", "Wav2Vec2-Quran vs Whisper-Tarteel (full)"),
         ("W_tarteel_decoder", "V_quran_bs8", "Wav2Vec2-Quran vs Whisper-Tarteel decoder-only"),
         ("V_quran_bs8", "V_arabic_bs8", "Wav2Vec2 Arabic vs Quran checkpoint"),
         ("W_tarteel_full_lr2e5", "W_tarteel_decoder_lr2e5", "decoder-only vs full (lr 2e-5)"),
         ("W_tarteel_full", "W_tarteel_full_lr2e5", "lr 2e-5 vs 1e-5 (full)"),
         ("W_tarteel_full_lr2e5", "V_quran_bs8", "Wav2Vec2-Quran vs Whisper full lr 2e-5"),
         ("W_general_full", "V_arabic_bs8", "Wav2Vec2-Arabic vs general Whisper")]
pc = pd.DataFrame([r for r in (paired(*p) for p in pairs) if r])
pc.to_csv(f"{OUT}/results/paired_comparisons.csv", index=False); print("\nPAIRED COMPARISONS\n", pc.to_string(index=False))

# ---------- 4. validation-based learning-rate choice (main split, Whisper Tarteel full) ----------
def val_stats(name):
    p = f"{OUT}/trainer_states/{name}_trainer_state.json"
    if not os.path.exists(p): return None
    ev = [h for h in json.load(open(p))["log_history"] if "eval_loss" in h]
    return (min(h["eval_loss"] for h in ev), ev[-1]["eval_loss"]) if ev else None
vr = []
for _, r in df[(df.split == "main") & df.setting.str.match(r"W_tarteel_(full|lora)")].iterrows():
    v = val_stats(r["name"])
    if v: vr.append(dict(name=r["name"], mode=r["mode"], lr=r["lr"], seed=r["seed"], val_loss_min=round(v[0], 4), val_loss_final=round(v[1], 4), test_WER=r["WER"]))
vr = pd.DataFrame(vr).sort_values(["mode", "lr", "seed"]); vr.to_csv(f"{OUT}/results/lr_choice_validation_loss.csv", index=False)
print("\nVALIDATION LOSS vs LR (choose by validation, report test)\n", vr.to_string(index=False))

# ---------- 5. plots ----------
def curves(name):
    p = f"{OUT}/trainer_states/{name}_trainer_state.json"
    if not os.path.exists(p): return
    h = json.load(open(p))["log_history"]
    tr = [(x["step"], x["loss"]) for x in h if "loss" in x]; ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
    if not tr: return
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(*zip(*tr), label="training loss")
    if ev: ax.plot(*zip(*ev), "o-", label="validation loss")
    ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.set_title(name, fontsize=9); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/plots/loss_{name}.png", dpi=130); plt.close(fig)
for n in df.name: curves(n)

label = {"W_tarteel_full": "Whisper Tarteel full", "W_tarteel_decoder": "Whisper Tarteel decoder-only", "W_tarteel_lora": "Whisper Tarteel LoRA",
         "W_general_full": "Whisper general full", "V_quran_bs8": "Wav2Vec2 Quran", "V_arabic_bs8": "Wav2Vec2 Arabic",
         "W_tarteel_full_lr2e5": "Whisper Tarteel full lr2e-5", "W_tarteel_decoder_lr2e5": "Whisper Tarteel decoder lr2e-5"}
sp = [c for c in folds.columns if c.startswith(("main", "fold"))]
fig, ax = plt.subplots(figsize=(10, 4.5)); w = 0.8 / max(1, len(label)); i = 0
for k, v in label.items():
    if k in folds.index:
        ax.bar(np.arange(len(sp)) + i*w, folds.loc[k, sp].values, w, label=v); i += 1
ax.set_xticks(np.arange(len(sp)) + 0.4); ax.set_xticklabels(sp); ax.set_ylabel("normalized WER (%)"); ax.set_yscale("log")
ax.set_title("Test WER on each held-out reciter split (lower is better)"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(f"{OUT}/plots/wer_by_split_all_settings.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4)); ks = [k for k in label if k in folds.index and not k.endswith("lr2e5")]
ax.boxplot([folds.loc[k, sp].dropna().values for k in ks], showmeans=True); ax.set_xticklabels([label[k] for k in ks], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("normalized WER (%)"); ax.set_title("Spread of WER across held-out reciter splits"); ax.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(f"{OUT}/plots/wer_spread_by_setting.png", dpi=140); plt.close(fig)

# ---------- 6. metrics text + code copy + zip ----------
with open(f"{OUT}/training_metrics.txt", "w") as fh:
    for _, r in df.sort_values("name").iterrows():
        fh.write(f"{r['name']}: init={r['init']} mode={r['mode']} lr={r['lr']} seed={r['seed']} train_min={r['train_min']} | "
                 f"test WER(norm)={r['WER']}% CER(norm)={r['CER']}% WER(strip)={r['WER_strip']}% WER(raw)={r['WER_raw']}%\n")
for f in glob.glob(f"{ROOT}/code/*"):
    if os.path.isfile(f): shutil.copy(f, f"{OUT}/code/")
shutil.copy(f"{ROOT}/results/experiments_table.csv", f"{OUT}/results/") if os.path.exists(f"{ROOT}/results/experiments_table.csv") else None
for f in glob.glob(f"{ROOT}/logs/queue_*.log"): shutil.copy(f, f"{OUT}/results/")
z = shutil.make_archive("/tmp/Trial3_Experiments", "zip", os.path.dirname(OUT), "Trial3_Experiments")
print("\nBUNDLE:", z, round(os.path.getsize(z)/1e6, 1), "MB")
