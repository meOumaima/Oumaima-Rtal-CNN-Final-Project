import argparse, os, sys, json, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model_id", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=float, default=10)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--train_split", default="holdout_train")
ap.add_argument("--val_split", default="holdout_val")
ap.add_argument("--test_split", default="holdout_test")
ap.add_argument("--gpu", default="0")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

from dataclasses import dataclass
from typing import Any
import numpy as np, torch, evaluate
from transformers import (Wav2Vec2Processor, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor,
                          Wav2Vec2ForCTC, TrainingArguments, Trainer, set_seed)
from datasets import Dataset
import exp_common as C

name = ("smoke_" if args.smoke else "") + args.name
out_dir = Path(C.PROJECT) / "runs" / name
out_dir.mkdir(parents=True, exist_ok=True)
set_seed(args.seed)

train_df, val_df, test_df = (C.read_split(s) for s in (args.train_split, args.val_split, args.test_split))
if args.smoke:
    train_df, val_df, test_df = train_df.head(64), val_df.head(16), test_df.head(16)

all_text = " ".join(train_df["text"].astype(str).tolist() + val_df["text"].astype(str).tolist())
vocab = {c: i for i, c in enumerate(sorted(set(all_text)))}
vocab["|"] = vocab.pop(" ")
vocab["[UNK]"] = len(vocab)
vocab["[PAD]"] = len(vocab)
(out_dir / "vocab").mkdir(exist_ok=True)
json.dump(vocab, open(out_dir / "vocab" / "vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
tokenizer = Wav2Vec2CTCTokenizer(str(out_dir / "vocab" / "vocab.json"), unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
processor = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tokenizer)

def prep(batch):
    batch["input_values"] = processor(C.load_audio(batch["audio_path"]), sampling_rate=16000).input_values[0]
    batch["labels"] = processor(text=batch["text"]).input_ids
    return batch
print("Processing audio...", flush=True)
train_ds = Dataset.from_pandas(train_df[["audio_path", "text"]]); train_ds = train_ds.map(prep, remove_columns=train_ds.column_names)
val_ds = Dataset.from_pandas(val_df[["audio_path", "text"]]); val_ds = val_ds.map(prep, remove_columns=val_ds.column_names)

@dataclass
class Collator:
    processor: Any
    def __call__(self, features):
        batch = self.processor.pad([{"input_values": f["input_values"]} for f in features], padding=True, return_tensors="pt")
        lb = self.processor.pad(labels=[{"input_ids": f["labels"]} for f in features], padding=True, return_tensors="pt")
        batch["labels"] = lb["input_ids"].masked_fill(lb.attention_mask.ne(1), -100)
        return batch

wer_metric = evaluate.load("wer")
def compute_metrics(pred):
    ids = np.argmax(pred.predictions, axis=-1)
    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id
    return {"wer": wer_metric.compute(predictions=processor.batch_decode(ids),
                                      references=processor.batch_decode(pred.label_ids, group_tokens=False))}

model = Wav2Vec2ForCTC.from_pretrained(args.model_id, ctc_loss_reduction="mean",
                                       pad_token_id=processor.tokenizer.pad_token_id,
                                       vocab_size=len(processor.tokenizer), ignore_mismatched_sizes=True)
model.freeze_feature_encoder()
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

targs = TrainingArguments(
    output_dir=str(out_dir), group_by_length=True, per_device_train_batch_size=args.bs,
    per_device_eval_batch_size=2, gradient_accumulation_steps=args.accum, eval_strategy="steps",
    num_train_epochs=args.epochs, max_steps=20 if args.smoke else -1, fp16=True, gradient_checkpointing=True,
    save_steps=10 if args.smoke else 250, eval_steps=10 if args.smoke else 250,
    logging_steps=5 if args.smoke else 25, learning_rate=args.lr, warmup_steps=5 if args.smoke else 100,
    save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
    seed=args.seed, data_seed=args.seed, report_to="none")
trainer = Trainer(model=model, data_collator=Collator(processor), args=targs, compute_metrics=compute_metrics,
                  train_dataset=train_ds, eval_dataset=val_ds, tokenizer=processor.feature_extractor)
t0 = time.time()
trainer.train()
train_min = (time.time() - t0) / 60
trainer.save_state()
trainer.save_model(str(out_dir / "final"))
processor.save_pretrained(str(out_dir / "final"))
import shutil, glob
for _d in glob.glob(str(out_dir / "checkpoint-*")):
    shutil.rmtree(_d, ignore_errors=True)

print("Evaluating on the test set...", flush=True)
test_df = test_df.copy()
test_df["prediction"] = C.ctc_predict(trainer.model, processor, test_df)
test_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
rep = C.full_report(test_df)
summary = dict(name=name, family="wav2vec2", init=args.model_id, mode="full(CNN frozen)", seed=args.seed, lr=args.lr,
               steps_or_epochs=args.epochs, trainable_params=n_trainable, train_minutes=round(train_min, 1),
               best_val_wer=trainer.state.best_metric, **rep)
json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print("DONE OK:", name)
