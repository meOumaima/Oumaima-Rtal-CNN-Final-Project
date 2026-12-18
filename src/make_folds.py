import pandas as pd
from sklearn.model_selection import train_test_split

P = "/home/ubuntu/CNN_Project/splits"
df = pd.concat([pd.read_csv(f"{P}/holdout_{s}.csv") for s in ["train", "val", "test"]], ignore_index=True)
print("total rows:", len(df), "| reciters:", df["reciter"].nunique())
info = df.groupby("reciter").agg(gender=("gender", "first"), n=("text", "size")).reset_index()
base = ["Sheikh Al-Husari", "Safiyah Sheikh"]
males = sorted(info[(info.gender == "M") & ~info.reciter.isin(base)].reciter)
females = sorted(info[(info.gender == "F") & ~info.reciter.isin(base)].reciter)
print("candidate male:", males)
print("candidate female:", females)
for k in range(8):
    test_rec = [males[k], females[k]]
    test = df[df.reciter.isin(test_rec)]
    rest = df[~df.reciter.isin(test_rec)]
    try:
        train, val = train_test_split(rest, test_size=0.10, random_state=42, stratify=rest["surah"])
    except ValueError:
        train, val = train_test_split(rest, test_size=0.10, random_state=42)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(f"{P}/fold{k + 1}_{name}.csv", index=False, encoding="utf-8")
    print(f"fold{k + 1}: test reciters {test_rec} | train {len(train)} val {len(val)} test {len(test)}")
    assert not (set(train.reciter) & set(test.reciter)), "reciter overlap!"
print("make_folds OK")
