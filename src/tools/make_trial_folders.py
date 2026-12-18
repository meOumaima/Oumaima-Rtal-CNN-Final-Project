# make_trial_folders.py
# Turns the big Trial3_Experiments bundle into one clean folder per trial, in the same layout as Trial 1 and Trial 2:
#   code/  plots/  results/  trainer_states/  training_metrics.txt  README.txt
import argparse, csv, json, os, shutil, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True, help="the unzipped Trial3_Experiments folder")
ap.add_argument("--out", required=True, help="where the new trial folders are created")
args = ap.parse_args()
B, OUT = args.bundle, args.out

WHISPER_HP = ("per_device_train_batch_size=16, gradient_accumulation_steps=1, warmup_steps=100, max_steps=1000, fp16=True, "
              "gradient_checkpointing=False, eval every 250 steps (validation loss), logging every 25 steps, "
              "no intermediate checkpoints (the final model, step 1000, is the one tested), AdamW with linear decay, weight_decay=0")
W2V_HP = ("per_device_train_batch_size={bs}, num_train_epochs=10, warmup_steps=100, fp16=True, gradient_checkpointing=True, "
          "group_by_length=True, convolutional feature encoder frozen, new CTC output layer, eval + save every 250 steps, "
          "load_best_model_at_end=True (best validation WER), AdamW with linear decay, weight_decay=0")
LORA_HP = "LoRA: r=32, lora_alpha=64, lora_dropout=0.05, target_modules=[q_proj, v_proj]; merged into the model after training. "

TRIALS = [
 dict(folder="Trial3A_WhisperGeneral_FullFT", fam="whisper", mode="Full fine-tuning", start="openai/whisper-base (general, no Quran background)",
      lr="1e-5", runs=["W_general_full_s42", "W_general_full_s43", "W_general_full_s44"],
      why="Baseline: Whisper with no Quran background, all weights trained. Answers: does the starting model matter?"),
 dict(folder="Trial3B_WhisperTarteel_FullFT_lr1e-5", fam="whisper", mode="Full fine-tuning", start="tarteel-ai/whisper-base-ar-quran (Quran background)",
      lr="1e-5", runs=["W_tarteel_full_s42", "W_tarteel_full_s43", "W_tarteel_full_s44"],
      why="Whisper with Quran background, all weights trained, default learning rate."),
 dict(folder="Trial3C_WhisperTarteel_FullFT_lr2e-5", fam="whisper", mode="Full fine-tuning", start="tarteel-ai/whisper-base-ar-quran (Quran background)",
      lr="2e-5", runs=["W_tarteel_full_lr2e5_s42", "W_tarteel_full_lr2e5_s43", "W_tarteel_full_lr2e5_s44"],
      why="Same as 3B with the learning rate chosen on validation loss (best result of the project)."),
 dict(folder="Trial3D_WhisperTarteel_DecoderOnly", fam="whisper", mode="Decoder-only (encoder frozen)", start="tarteel-ai/whisper-base-ar-quran (Quran background)",
      lr="1e-5", runs=["W_tarteel_decoder_s42", "W_tarteel_decoder_s43", "W_tarteel_decoder_s44"],
      why="Only the writing part (decoder) is trained. Answers: is it enough, or should the whole model change?"),
 dict(folder="Trial3E_WhisperTarteel_LoRA", fam="whisper", mode="LoRA (small add-on matrices)", start="tarteel-ai/whisper-base-ar-quran (Quran background)",
      lr="1e-3", runs=["W_tarteel_lora_s42", "W_tarteel_lora_s43", "W_tarteel_lora_s44"], lora=True,
      why="Only small add-on matrices are trained. Answers: does a cheaper method match full fine-tuning?"),
 dict(folder="Trial3F_Wav2Vec2Arabic_FullFT", fam="w2v", mode="Full fine-tuning (CNN frozen), CTC", start="jonatasgrosman/wav2vec2-large-xlsr-53-arabic (no Quran background)",
      lr="1e-4", bs=2, runs=["V_arabic_s42", "V_arabic_s43"],
      why="Wav2Vec2 with CTC and no Quran background."),
 dict(folder="Trial3G_Wav2Vec2Quran_FullFT", fam="w2v", mode="Full fine-tuning (CNN frozen), CTC", start="rabah2026/wav2vec2-large-xlsr-53-arabic-quran-v2 (Quran background)",
      lr="1e-4", bs=2, runs=["V_quran_s42", "V_quran_s43"],
      why="Wav2Vec2 with CTC and Quran background (the repeat of Trial 2 with two seeds)."),
]
KEYS = ["wer_raw", "cer_raw", "wer_strip_diacritics", "cer_strip_diacritics", "wer_normalize_letters", "cer_normalize_letters"]

def jload(p):
    with open(p, encoding="utf-8") as f: return json.load(f)
def cp(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst); return True
    print("  (missing, skipped):", src); return False
def ms(v):
    return f"{st.mean(v)*100:.2f} +/- {st.stdev(v)*100:.2f}" if len(v) > 1 else f"{v[0]*100:.2f}"

index = []
for t in TRIALS:
    d = os.path.join(OUT, t["folder"]); print("building", d)
    for sub in ("code", "plots", "results", "trainer_states"): os.makedirs(os.path.join(d, sub), exist_ok=True)
    code = ["train_whisper_exp.py"] if t["fam"] == "whisper" else ["train_w2v_exp.py"]
    for c in code + ["exp_common.py", "arabic_norm.py"]: cp(f"{B}/code/{c}", f"{d}/code/{c}")
    sums = {}
    for r in t["runs"]:
        s = jload(f"{B}/run_summaries/{r}_summary.json"); sums[r] = s
        cp(f"{B}/plots/loss_{r}.png", f"{d}/plots/loss_{r}.png")
        cp(f"{B}/predictions/{r}_predictions.csv", f"{d}/results/{r}_predictions.csv")
        cp(f"{B}/run_summaries/{r}_summary.json", f"{d}/results/{r}_summary.json")
        cp(f"{B}/trainer_states/{r}_trainer_state.json", f"{d}/trainer_states/{r}_trainer_state.json")
    with open(f"{d}/results/results_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["run", "seed"] + KEYS + ["train_minutes"])
        for r, s in sums.items(): w.writerow([r, s["seed"]] + [round(s[k], 4) for k in KEYS] + [s["train_minutes"]])
    hp = (WHISPER_HP if t["fam"] == "whisper" else W2V_HP.format(bs=t.get("bs", 2))) + ("; " + LORA_HP if t.get("lora") else "")
    with open(f"{d}/training_metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"{t['folder']}\n{'=' * len(t['folder'])}\n\nStarting model : {t['start']}\nMethod         : {t['mode']}\n"
                f"Learning rate  : {t['lr']}\nSeeds          : {', '.join(str(s['seed']) for s in sums.values())}\n"
                f"Training set   : original train split; validation split for monitoring; test = Al-Husari + Safiyah Sheikh (never used in training)\n\n"
                f"Hyperparameters:\n  {hp}\n\nWhy this trial:\n  {t['why']}\n\n")
        for r, s in sums.items():
            f.write(f"Run {r} (seed {s['seed']}, trained in {s['train_minutes']} min, trainable parameters {s.get('trainable_params', 'n/a')}):\n")
            for k in KEYS: f.write(f"  {k:<24} {s[k]:.4f} ({s[k] * 100:.2f}%)\n")
            f.write("\n")
        f.write(f"Mean +/- standard deviation over seeds (normalized, the headline numbers):\n")
        f.write(f"  WER {ms([s['wer_normalize_letters'] for s in sums.values()])} %\n  CER {ms([s['cer_normalize_letters'] for s in sums.values()])} %\n")
    with open(f"{d}/README.txt", "w", encoding="utf-8") as f:
        f.write(f"{t['folder']}\n\n{t['why']}\n\ncode/            the scripts used\nplots/           training and validation loss curves, one per seed\n"
                f"results/         per-seed summary, per-clip predictions, results_table.csv\ntrainer_states/  the full training history of each seed\n"
                f"training_metrics.txt  hyperparameters and all error rates (WER = word error rate, CER = character error rate, lower is better)\n"
                f"Model weights are not here (see the weights zip files).\n")
    index.append((t["folder"], t["start"], t["mode"], ms([s["wer_normalize_letters"] for s in sums.values()]), ms([s["cer_normalize_letters"] for s in sums.values()]), len(sums)))

# ---- robustness folder: all settings on 9 test splits
rd = os.path.join(OUT, "Trial3H_Robustness_9TestSplits"); print("building", rd)
for sub in ("code", "plots", "results"): os.makedirs(os.path.join(rd, sub), exist_ok=True)
for c in ("make_folds.py", "analyze_and_bundle.py", "exp_common.py", "arabic_norm.py"): cp(f"{B}/code/{c}", f"{rd}/code/{c}")
for p in ("wer_by_split_all_settings.png", "wer_spread_by_setting.png"): cp(f"{B}/plots/{p}", f"{rd}/plots/{p}")
for c in ("paired_comparisons.csv", "wer_by_split_seed42.csv", "main_split_mean_sd_by_setting.csv", "lr_choice_validation_loss.csv", "all_runs.csv"):
    cp(f"{B}/results/{c}", f"{rd}/results/{c}")
with open(f"{rd}/README.txt", "w", encoding="utf-8") as f:
    f.write("Trial3H_Robustness_9TestSplits\n\nThe same models tested on 9 different sets of unseen reciters (the original test set plus 8 more, each with one male and one female reciter).\n"
            "It shows that the ranking of the models is not luck of two reciters.\n\nresults/wer_by_split_seed42.csv     WER of every setting on every test set\n"
            "results/paired_comparisons.csv      the main comparisons with 95% ranges (bootstrap) and how many of the 9 tests each model won\n"
            "results/lr_choice_validation_loss.csv   learning-rate choice on validation loss\nplots/  the two summary charts\n")
# plain-text view of the two CSVs
for src, dst in (("wer_by_split_seed42.csv", "training_metrics.txt"),):
    p = f"{B}/results/{src}"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fi, open(f"{rd}/{dst}", "w", encoding="utf-8") as fo:
            fo.write("WER (%) of each setting on each test set (seed 42). main = original test set; fold1..fold8 = eight other pairs of unseen reciters.\n\n")
            for row in csv.reader(fi): fo.write("  ".join(f"{c:>22}" if i == 0 else f"{c:>9}" for i, c in enumerate(row)) + "\n")

with open(os.path.join(OUT, "INDEX.txt"), "w", encoding="utf-8") as f:
    f.write("TRIAL OVERVIEW (original test set, normalized WER/CER in %, mean +/- standard deviation over seeds)\n\n")
    for name, start, mode, w, c, n in index:
        f.write(f"{name}\n  start: {start}\n  method: {mode}\n  seeds: {n}   WER: {w}   CER: {c}\n\n")
    f.write("Trial3H_Robustness_9TestSplits\n  the models above tested on 9 sets of unseen reciters (see its README)\n")
print("\nDONE. Open", os.path.join(OUT, "INDEX.txt"))
