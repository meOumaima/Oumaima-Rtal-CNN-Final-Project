# Warsh Quranic ASR: Whisper vs. Wav2Vec2

Term project, CNNs class, Oumaima Rtal.

Warsh is the standard Quran recitation in North and West Africa, but Quranic speech recognition is built mostly for Hafs. This project compares two architectures, Whisper (encoder-decoder) and Wav2Vec2 XLSR-53 (CNN + Transformer + CTC), on Warsh, and asks:

1. Which architecture handles Warsh better?
2. Does the starting checkpoint matter more than the architecture?
3. After fine-tuning, do the models fail on Warsh-specific features (naql, madd badal, mim al-jam' with silah)?

## Main results

Normalized word error rate (WER, %) on the main test set (2 unseen reciters, 1,250 clips). Mean over seeds. Lower is better.

| Model | Starting checkpoint | WER before fine-tuning | WER after fine-tuning |
|---|---|---|---|
| Whisper-base, lr 2e-5 (best) | Quran (Tarteel) | 12.15 | **6.57** |
| Whisper-base, LoRA | Quran (Tarteel) | 12.15 | 7.36 |
| Whisper-base, lr 1e-5 | Quran (Tarteel) | 12.15 | 7.54 |
| Whisper-base, decoder-only | Quran (Tarteel) | 12.15 | 7.82 |
| Wav2Vec2 XLSR-53 | Quran-adapted | 13.27 | 9.64 |
| Wav2Vec2 XLSR-53 | Arabic-adapted | 81.44 | 12.80 |
| Whisper-base | General (OpenAI) | 61.15 | 29.42 |

- The starting checkpoint matters much more than the architecture.
- Quran Whisper beat Quran Wav2Vec2 on all 9 test sets, by about 2 WER points (2 more wrong words per 100).
- Madd badal and silah words are not harder than other words. Naql is the weak spot (Whisper 18.2% wrong vs 5.0% on other words; Wav2Vec2 11.8% vs 8.7%).

## Data

6,815 clips, 41 surahs, 18 reciters (9 male, 9 female). The audio is not in this repository (see `data/raw/README.md`). `data/processed/` has the manifest and the 9 train/validation/test splits. Each split holds out one male and one female reciter; every model is retrained separately on each split.

## Repository structure

```
data/           raw/ (how to get the audio) and processed/ (manifest.csv, splits/)
prompts/        no LLM prompts; Whisper decoding settings only
notebooks/      none, experiments were run as scripts
src/            training, evaluation, data preparation and analysis scripts
results/        one subfolder per experiment: predictions, summaries, figures
documentation/  paper (source + PDF) and presentation
```

## Experiments

Experiment numbers follow the order of the paper. The "Trial" column is the name used in the slides and in `results/INDEX.txt`.

| Experiment | Trial | What it is | Data | Prompts | Notebook | Results |
|---|---|---|---|---|---|---|
| exp01_baselines | n/a | Six models used as released, no training | main test set | none | none (scripts) | `results/exp01_baselines/` |
| exp02_whisper_general_full | 3A | Whisper-base (OpenAI), full fine-tuning | main split | decoder prefix: Arabic, transcribe | none (scripts) | `results/exp02_whisper_general_full/` |
| exp03_whisper_quran_lr1e-5 | 3B | Whisper-base (Tarteel Quran), full, lr 1e-5 | main split | same | none | `results/exp03_whisper_quran_lr1e-5/` |
| exp04_whisper_quran_lr2e-5 | 3C | Same, lr 2e-5 (best) | main split | same | none | `results/exp04_whisper_quran_lr2e-5/` |
| exp05_whisper_quran_decoder_only | 3D | Same, encoder frozen | main split | same | none | `results/exp05_whisper_quran_decoder_only/` |
| exp06_whisper_quran_lora | 3E | Same, LoRA (rank 32, alpha 64) | main split | same | none | `results/exp06_whisper_quran_lora/` |
| exp07_wav2vec2_arabic_full | 3F | Wav2Vec2 XLSR-53 Arabic, full fine-tuning, CNN frozen, CTC | main split | none | none | `results/exp07_wav2vec2_arabic_full/` |
| exp08_wav2vec2_quran_full | 3G | Wav2Vec2 XLSR-53 Quran, same setup | main split | none | none | `results/exp08_wav2vec2_quran_full/` |
| exp09_robustness_9_splits | 3H | The models above retrained and tested on 9 sets of unseen reciters | 9 splits | same | none | `results/exp09_robustness_9_splits/` |
| exp10_warsh_error_analysis | n/a | Error rate on naql, madd badal and silah words, Whisper vs Wav2Vec2 | main test predictions | none | none | `results/exp10_warsh_error_analysis/` |

Starting checkpoints: `openai/whisper-base`, `tarteel-ai/whisper-base-ar-quran`, `jonatasgrosman/wav2vec2-large-xlsr-53-arabic`, `rabah2026/wav2vec2-large-xlsr-53-arabic-quran-v2`.

## Training settings

| | Whisper | Wav2Vec2 |
|---|---|---|
| Learning rate | 1e-5 (2e-5 for trial 3C, chosen by validation loss; LoRA 1e-3) | 1e-4 |
| Batch size | 16 | 2 (8 in the 9-split experiment) |
| Length | 1,000 steps | 10 epochs |
| Other | 100 warmup steps, fp16 | CNN frozen, fp16, gradient checkpointing, best checkpoint by validation WER |
| Seeds | 42, 43, 44 | 42, 43 |

Metric: normalized WER and CER (diacritics removed; أ إ آ ا unified; ة to ه; ى to ي). The error analysis (exp10) counts exact words, vowel marks included, and skips the first and last word of each clip.

## Limitations

The two models differ in size (72M vs 315M parameters). Whisper was tuned more than Wav2Vec2. Only 18 reciters. The Quran checkpoints may have seen related audio before. The error analysis uses written text only, so madd length is not measured, and its groups are small (110 naql, 165 madd badal, 81 silah words).

## Documentation

Paper and slides: see `documentation/`.
