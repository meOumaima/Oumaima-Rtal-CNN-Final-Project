# manifest.py
# Scans DataPrep folder, builds a CSV manifest with audio paths, text, and metadata.

from pathlib import Path
import csv
import re

# --- 1. Config ---
DATA_ROOT = Path(r"C:\Users\HP\Desktop\CAPSTONE\DataPrep")
OUTPUT_CSV = Path(r"C:\Users\HP\Desktop\CNN\Project\manifest.csv")

# --- 2. Reciter + gender mapping ---
# Keys are EXACT folder names.
# Values are (reciter_name, gender).
FOLDER_TO_RECITER = {
    # Male reciters
    "alFatiha_chunks":     ("Sheikh Abdel Basset Abdessamad", "M"),
    "alBaqara_chunks":     ("Sheikh Abdel Basset Abdessamad", "M"),
    "alImran_chunks":      ("Sheikh Al-Husari",               "M"),
    "anNisaa_chunks":      ("Sheikh Yasin Al-Jaza'iri",       "M"),
    "alMaeda_chunks":      ("Sheikh Omar Al-Qazabri",         "M"),
    "alAnaam_chunks":      ("Sheikh Mohamed Sayid",           "M"),
    "alAaraf_chunks":      ("Sheikh Al-Husari",               "M"),
    "alAnfal_chunks":      ("Sheikh Al-'Uyun ElKouchi",       "M"),
    "atTawbah_chunks":     ("Sheikh Al-'Uyun ElKouchi",       "M"),
    "Yunus_chunks":        ("Sheikh Mohamed Al-'ayraoui",     "M"),
    "Houd_chunks":         ("Sheikh Zakaria ElKhaoua",        "M"),
    "alHijr_chunks":       ("Sheikh Zakaria ElKhaoua",        "M"),
    "anNahl_chunks":       ("Sheikh Mohamed Al-'ayraoui",     "M"),
    "alKahf_chunks":       ("Sheikh Ilyas Hajri",             "M"),
    "alAnbiyaa_chunks":    ("Sheikh Zakaria ElKhaoua",        "M"),
    "alMuminun_chunks":    ("Sheikh Zakaria ElKhaoua",        "M"),
    "anNour_chunks":       ("Sheikh Abdel Basset Abdessamad", "M"),
    "adDariyat_chunks":    ("Sheikh Omar Al-Qazabri",         "M"),
    "anNajm_chunks":       ("Sheikh Omar Al-Qazabri",         "M"),
    "arRahman_chunks":     ("Sheikh Omar Al-Qazabri",         "M"),
    "alWaqia_chunks":      ("Sheikh Omar Al-Qazabri",         "M"),

    # Female reciters
    "Yusuf_chunks":        ("Boutayna El Ghoumari",           "F"),
    "arRaad_chunks":       ("Safiyah Sheikh",                 "F"),
    "Ibrahim_chunks":      ("Safiyah Sheikh",                 "F"),
    "Israe_chunks":        ("Israe Derdak",                   "F"),
    "Mariam_chunks":       ("Oumaima Rtal",                   "F"),
    "Taha_chunks":         ("Oumaima Rtal",                   "F"),
    "alHajj_chunks":       ("Oumaima Rtal",                   "F"),
    "alQasas_chunks":      ("Yousra Atti",                    "F"),
    "alAnkabut_chunks":    ("Yousra Atti",                    "F"),
    "alAhzab_chunks":      ("Yousra Atti",                    "F"),
    "Fatir_chunks":        ("Yousra Atti",                    "F"),
    "Yasin_chunks":        ("Yousra Atti",                    "F"),
    "asSafat_chunks":      ("Oumaima Rtal",                   "F"),
    "Sad_chunks":          ("Hasnae Sbai",                    "F"),
    "alAhqaf_chunks":      ("Noura Ogbi",                     "F"),
    "alHujurat_chunks":    ("Safiyah Sheikh",                 "F"),
    "alMutafifin_chunks":  ("Assiyah Sheikh",                 "F"),
    "alGhachiya_chunks":   ("Ramlah Sheikh",                  "F"),

    # Mixed reciters (excluded from reciter-holdout split)
    "alMulk_chunks":       ("MIXED", "MIXED"),    # Al-Mulk  — multiple reciters
    "anNabaa_chunks":      ("MIXED", "MIXED"),    # An-Naba  — multiple reciters
}

# --- 3. Helper ---
def extract_ayah_num(filename_stem):
    """'ayah_12' -> 12, returns None if pattern doesn't match."""
    m = re.match(r"ayah_(\d+)$", filename_stem)
    return int(m.group(1)) if m else None

# --- 4. Main ---
def main():
    if not DATA_ROOT.exists():
        print(f"ERROR: data root not found: {DATA_ROOT}")
        return

    rows = []
    warnings = []

    # Auto-discover subfolders
    subfolders = sorted([p for p in DATA_ROOT.iterdir() if p.is_dir()])
    print(f"Found {len(subfolders)} subfolders under DataPrep/\n")

    for folder in subfolders:
        name = folder.name

        if name not in FOLDER_TO_RECITER:
            warnings.append(f"SKIPPED (not in reciter map): {name}")
            continue

        reciter, gender = FOLDER_TO_RECITER[name]
        wav_files = sorted(folder.glob("*.wav"))
        folder_count = 0

        for wav in wav_files:
            txt = wav.with_suffix(".txt")

            if not txt.exists():
                warnings.append(f"missing txt for {wav.name} in {name}")
                continue

            text = txt.read_text(encoding="utf-8").strip()
            if not text:
                warnings.append(f"empty txt: {txt}")
                continue

            ayah_num = extract_ayah_num(wav.stem)

            rows.append({
                "audio_path": str(wav.resolve()),
                "text":       text,
                "surah":      name.replace("_chunks", ""),
                "ayah_num":   ayah_num if ayah_num is not None else "",
                "reciter":    reciter,
                "gender":     gender,
            })
            folder_count += 1

        print(f"{name:25s} {folder_count:5d} samples   ({reciter})")

    # --- 5. Save CSV ---
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path","text","surah","ayah_num","reciter","gender"])
        writer.writeheader()
        writer.writerows(rows)

    # --- 6. Summary ---
    print(f"\n{'='*60}")
    print(f"TOTAL SAMPLES WRITTEN: {len(rows)}")
    print(f"CSV saved to: {OUTPUT_CSV}")
    print(f"{'='*60}")

    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings[:30]:
            print(" -", w)
        if len(warnings) > 30:
            print(f"  ... and {len(warnings)-30} more")

if __name__ == "__main__":
    main()