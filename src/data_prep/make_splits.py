# make_splits.py
# Reads manifest.csv and produces two sets of train/val/test CSVs:
#   - random/   : 80/10/10 stratified by surah (comparable to capstone)
#   - holdout/  : 2 reciters entirely in test (Al-Husari + Safiyah)

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# --- Config ---
MANIFEST = Path(r"C:\Users\HP\Desktop\CNN\Project\manifest.csv")
SPLIT_DIR = Path(r"C:\Users\HP\Desktop\CNN\Project\splits")
RANDOM_SEED = 42

# Holdout reciters
HOLDOUT_RECITERS = [
    "Sheikh Al-Husari",     # M, 965 samples
    "Safiyah Sheikh",       # F, 285 samples
]

# --- Load ---
print("Loading manifest...")
df = pd.read_csv(MANIFEST)
print(f"  Loaded {len(df)} samples")
print(f"  Columns: {list(df.columns)}")

# Sanity check: are holdout reciters in the data?
missing = [r for r in HOLDOUT_RECITERS if r not in df["reciter"].unique()]
if missing:
    print(f"ERROR: holdout reciters not found in manifest: {missing}")
    raise SystemExit(1)

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# SPLIT 1: RANDOM 80/10/10 (stratified by surah)
# ============================================================
print("\n" + "=" * 60)
print("BUILDING RANDOM SPLIT (80/10/10, stratified by surah)")
print("=" * 60)

# First split: 80% train, 20% temp
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_SEED,
    stratify=df["surah"],
)

# Second split: temp -> 50/50 val/test => 10% / 10% of total
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_df["surah"],
)

for name, split_df in [("random_train", train_df), ("random_val", val_df), ("random_test", test_df)]:
    out = SPLIT_DIR / f"{name}.csv"
    split_df.to_csv(out, index=False, encoding="utf-8")
    print(f"  {name}.csv  ->  {len(split_df):5d} samples")

# ============================================================
# SPLIT 2: RECITER HOLDOUT
# ============================================================
print("\n" + "=" * 60)
print(f"BUILDING HOLDOUT SPLIT (held out: {HOLDOUT_RECITERS})")
print("=" * 60)

# Test = all rows whose reciter is in HOLDOUT_RECITERS
holdout_test_df = df[df["reciter"].isin(HOLDOUT_RECITERS)].copy()

# Remaining = everything else
remaining_df = df[~df["reciter"].isin(HOLDOUT_RECITERS)].copy()

# Split remaining 90/10 train/val, stratified by surah
holdout_train_df, holdout_val_df = train_test_split(
    remaining_df,
    test_size=0.10,
    random_state=RANDOM_SEED,
    stratify=remaining_df["surah"],
)

for name, split_df in [
    ("holdout_train", holdout_train_df),
    ("holdout_val", holdout_val_df),
    ("holdout_test", holdout_test_df),
]:
    out = SPLIT_DIR / f"{name}.csv"
    split_df.to_csv(out, index=False, encoding="utf-8")
    print(f"  {name}.csv  ->  {len(split_df):5d} samples")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

for prefix in ["random", "holdout"]:
    train = pd.read_csv(SPLIT_DIR / f"{prefix}_train.csv")
    val = pd.read_csv(SPLIT_DIR / f"{prefix}_val.csv")
    test = pd.read_csv(SPLIT_DIR / f"{prefix}_test.csv")

    print(f"\n[{prefix.upper()}]")
    print(f"  train: {len(train):5d}  |  val: {len(val):5d}  |  test: {len(test):5d}  |  total: {len(train)+len(val)+len(test)}")

    # Verify no reciter overlap between train and test (for holdout only)
    if prefix == "holdout":
        train_reciters = set(train["reciter"].unique())
        test_reciters = set(test["reciter"].unique())
        overlap = train_reciters & test_reciters
        print(f"  Test reciters: {sorted(test_reciters)}")
        print(f"  Overlap between train and test reciters: {overlap if overlap else 'NONE (correct)'}")

    # Gender balance in test
    print(f"  Test gender distribution: {dict(test['gender'].value_counts())}")

print("\nDone. Splits saved to:", SPLIT_DIR)