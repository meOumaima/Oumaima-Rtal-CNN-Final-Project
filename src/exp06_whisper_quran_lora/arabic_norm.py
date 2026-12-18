# arabic_norm.py
# Arabic text normalization for WER/CER computation.
#
# Modes:
#   "raw"              : no change
#   "strip_diacritics" : remove tashkeel (harakat) only
#   "normalize_letters": strip_diacritics + unify letter variants + drop Quranic marks

import re
import unicodedata

# Unicode ranges and specific characters to remove
# ---------------------------------------------------
# Arabic diacritics (tashkeel) and Quranic marks:
#   U+064B..U+0652  tanwin, harakat, sukun
#   U+0653..U+065F  various Quranic marks (madda, hamza above, etc.)
#   U+0670          superscript alef (dagger alef)
#   U+06D6..U+06ED  Quranic annotation signs (small high marks, sajdah, etc.)
DIACRITICS_PATTERN = re.compile(
    "[" 
    "\u064B-\u0652"   # tanwin and harakat
    "\u0653-\u065F"   # more marks
    "\u0670"          # superscript alef
    "\u06D6-\u06ED"   # Quranic annotation signs
    "]"
)

# Tatweel (kashida) - purely decorative elongation
TATWEEL_PATTERN = re.compile("\u0640")

# Quranic pause/waqf marks and other standalone signs
# U+06DD is "end of ayah" circle. U+08F0..U+08FF are extended Arabic marks.
QURANIC_MARKS_PATTERN = re.compile("[\u06DD\u08F0-\u08FF]")


def strip_diacritics(text: str) -> str:
    """Remove tashkeel (harakat) and Quranic diacritic marks."""
    return DIACRITICS_PATTERN.sub("", text)


def normalize_letters(text: str) -> str:
    """Full normalization: diacritics, letter variants, tatweel, Quranic marks."""
    # 1. Remove diacritics
    text = DIACRITICS_PATTERN.sub("", text)
    # 2. Remove tatweel
    text = TATWEEL_PATTERN.sub("", text)
    # 3. Remove Quranic marks
    text = QURANIC_MARKS_PATTERN.sub("", text)
    # 4. Unify alef variants -> bare alef
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا")
    # 5. Teh marbuta -> heh
    text = text.replace("ة", "ه")
    # 6. Alef maqsura -> yeh
    text = text.replace("ى", "ي")
    # 7. Hamza variants -> bare hamza (or drop, depending on convention)
    # We choose: yeh with hamza -> yeh, waw with hamza -> waw
    text = text.replace("ئ", "ي").replace("ؤ", "و")
    # 8. Strip surrounding whitespace
    return text.strip()


def normalize(text: str, mode: str = "normalize_letters") -> str:
    """Dispatch based on mode."""
    if mode == "raw":
        return text
    elif mode == "strip_diacritics":
        return strip_diacritics(text)
    elif mode == "normalize_letters":
        return normalize_letters(text)
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")


# --- Quick self-test when run directly ---
if __name__ == "__main__":
    samples = [
        "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ",
        "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
        "إِبْرَاهِيمُ",
        "ٱلْحَمْدُ",
        "مُحَمَّدٌ",
    ]
    for s in samples:
        print("RAW    :", s)
        print("STRIP  :", normalize(s, "strip_diacritics"))
        print("NORM   :", normalize(s, "normalize_letters"))
        print()