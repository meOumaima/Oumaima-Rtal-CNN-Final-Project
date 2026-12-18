# warsh_simple_error_analysis.py
# Question: on the words where Warsh differs from Hafs, how often is each model wrong?
#   Three groups:  1) naql (hamza moved to the previous letter)   2) madd badal   3) mim al-jam' with silah (...هُمُو)
#   Plus two reference bars: "all other words" and "all words".
#
# How it works (nothing random, nothing repeated):
#   1. For every clip we have the REFERENCE text (the Warsh text) and the PREDICTION text.
#   2. We line the two word lists up (word alignment) so each reference word gets its predicted word.
#   3. We look at each REFERENCE word and ask: does it belong to naql / madd badal / silah? (decided from how it is written)
#   4. A word is "wrong" if the predicted word is not exactly the same, vowel marks included.
#      (We also save a "letters only" version that ignores vowel marks, in the CSV.)
#   5. error % of a group = wrong words in the group / words in the group.
#
# Usage (one prediction file per model; defaults are your best runs):
#   python warsh_simple_error_analysis.py --trials FineTuningTrials_new --out Warsh_error_analysis
import argparse, csv, glob, os, re, sys, shutil, difflib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--trials", required=True, help="folder that contains Trial3C... and Trial3G...")
ap.add_argument("--out", required=True, help="output folder (everything is saved here, ready to submit)")
ap.add_argument("--whisper", default="W_tarteel_full_lr2e5_s42")
ap.add_argument("--wav2vec", default="V_quran_s42")
ap.add_argument("--keep_edges", action="store_true", help="also count the first and last word of every clip")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---------- everything printed is also saved to analysis_log.txt
class Tee:
    def __init__(s, *f): s.f = f
    def write(s, x): [f.write(x) or f.flush() for f in s.f]
    def flush(s): [f.flush() for f in s.f]
log = open(os.path.join(args.out, "analysis_log.txt"), "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, log)

def load(trial_glob, run):
    files = glob.glob(os.path.join(args.trials, trial_glob, "results", run + "_predictions.csv"))
    if not files: sys.exit(f"Cannot find {run}_predictions.csv inside {trial_glob}/results")
    print("reading:", files[0])
    return list(csv.DictReader(open(files[0], encoding="utf-8-sig")))
ROWS = {"Whisper": load("Trial3C*", args.whisper), "Wav2Vec2": load("Trial3G*", args.wav2vec)}
assert len(ROWS["Whisper"]) == len(ROWS["Wav2Vec2"]), "the two files have different numbers of clips"

# ---------- helpers
def letters(w):   # ignore vowel marks and spelling variants of alif/ya/ta marbuta
    w = re.sub("[ً-ْٰـ]", "", w)
    return w.translate(str.maketrans("أإآٱىةئؤ", "اااايهيو"))

def align(ref, hyp):
    """pairs each reference word with a predicted word (or None if the model skipped it)"""
    m, n = len(ref), len(hyp)
    def cost(a, b): return 0.0 if a == b else 1 - 0.8 * difflib.SequenceMatcher(None, a, b).ratio()
    D = [[0.0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1): D[i][0] = i
    for j in range(1, n + 1): D[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            D[i][j] = min(D[i-1][j-1] + cost(ref[i-1], hyp[j-1]), D[i-1][j] + 1, D[i][j-1] + 1)
    i, j, pair = m, n, {}
    while i > 0 and j > 0:
        if abs(D[i][j] - (D[i-1][j-1] + cost(ref[i-1], hyp[j-1]))) < 1e-9: pair[i-1] = hyp[j-1]; i -= 1; j -= 1
        elif abs(D[i][j] - (D[i-1][j] + 1)) < 1e-9: i -= 1
        else: j -= 1
    return pair   # reference index -> predicted word (missing key = model skipped the word)

# ---------- the three Warsh groups (decided from how the reference word is written)
GROUPS = [
    ("Naql\n(hamza moved to\nprevious letter)", lambda w: bool(re.search("ا[ً-ْ]*لَا", w))),
    ("Madd badal\n(آ, أُو, إِي)",                lambda w: bool(re.search("آ|[أإ]ُو|[أإ]ِي", w))),
    ("Mim al-jam' + silah\n(...هُمُو)",          lambda w: bool(re.search("مُو$", w))),
]
OTHER, ALL = "All other words\n(none of the 3)", "All words"
NAMES = [g[0] for g in GROUPS] + [OTHER, ALL]

# ---------- count
stats = {m: {k: [0, 0, 0] for k in NAMES} for m in ROWS}      # [words, wrong exact, wrong letters-only]
examples = {k: [] for k in NAMES[:3]}
total_ref = interior_ref = 0
for m, rows in ROWS.items():
    for r in rows:
        ref, hyp = r["text"].split(), r["prediction"].split()
        pair = align(ref, hyp)
        if m == "Whisper": total_ref += len(ref); interior_ref += max(len(ref) - 2, 0)
        for i, w in enumerate(ref):
            if not args.keep_edges and (i == 0 or i == len(ref) - 1): continue
            h = pair.get(i)
            wrong_exact = h != w
            wrong_letters = h is None or letters(h) != letters(w)
            tags = [name for name, f in GROUPS if f(w)]
            for k in tags + [OTHER if not tags else None, ALL]:
                if k is None: continue
                s = stats[m][k]; s[0] += 1; s[1] += wrong_exact; s[2] += wrong_letters
            for k in tags:
                if wrong_exact and len(examples[k]) < 400: examples[k].append((m, w, h))

print(f"\nClips: {len(ROWS['Whisper'])}")
print(f"Words in the reference text: {total_ref}")
print("Words counted:", total_ref if args.keep_edges else f"{interior_ref} (first and last word of every clip skipped, because the clips are cut from longer audio and can start/end in the middle of a word)")
print("\n%-28s %-9s %8s %8s %10s %10s" % ("group", "model", "words", "wrong", "exact %", "letters %"))
for k in NAMES:
    for m in ROWS:
        n, e, l = stats[m][k]
        print("%-28s %-9s %8d %8d %9.1f%% %9.1f%%" % (k.replace("\n", " "), m, n, e, 100 * e / n, 100 * l / n))

# ---------- save table
with open(os.path.join(args.out, "warsh_error_table.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["group", "model", "words", "wrong_exact", "error_exact_%", "wrong_letters_only", "error_letters_only_%"])
    for k in NAMES:
        for m in ROWS:
            n, e, l = stats[m][k]; w.writerow([k.replace("\n", " "), m, n, e, round(100 * e / n, 1), l, round(100 * l / n, 1)])

# ---------- save examples (so you can look at real mistakes)
with open(os.path.join(args.out, "examples_of_mistakes.txt"), "w", encoding="utf-8") as f:
    for k in NAMES[:3]:
        f.write(f"\n=== {k.replace(chr(10), ' ')} ===\n")
        for m, ref, hyp in examples[k][:30]: f.write(f"{m:9s} reference: {ref:22s} prediction: {hyp}\n")

# ---------- figure: exact percentages written on the bars
C = {"Whisper": "#1F1F1F", "Wav2Vec2": "#B02A20"}
fig, ax = plt.subplots(figsize=(12, 5.6)); wd = 0.38
for off, m in ((-wd / 2, "Whisper"), (wd / 2, "Wav2Vec2")):
    ys = [100 * stats[m][k][1] / stats[m][k][0] for k in NAMES]
    bars = ax.bar([i + off for i in range(len(NAMES))], ys, wd, color=C[m], label=m)
    for b, k, y in zip(bars, NAMES, ys):
        n, e, _ = stats[m][k]
        ax.text(b.get_x() + b.get_width() / 2, y + 0.4, f"{y:.1f}%\n({e}/{n})", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(NAMES))); ax.set_xticklabels(NAMES, fontsize=10)
ax.set_ylabel("% of words wrong"); ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
ax.set_title("Error rate on the words where Warsh differs from Hafs\n(wrong = predicted word differs from the reference, vowel marks included; (wrong/total words) under each %)", fontsize=11)
ax.legend(); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_warsh_errors.png"), dpi=200); plt.close(fig)

shutil.copy(os.path.abspath(__file__), os.path.join(args.out, os.path.basename(__file__)))   # the script travels with its results
print("\nSaved in", os.path.abspath(args.out), ": fig_warsh_errors.png, warsh_error_table.csv, examples_of_mistakes.txt, analysis_log.txt, and a copy of this script")
