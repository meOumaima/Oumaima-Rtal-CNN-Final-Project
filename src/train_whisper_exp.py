import argparse, os, sys, json, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model_id", required=True)
ap.add_argument("--mode", choices=["full", "decoder_only", "lora"], default="full")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--train_split", default="holdout_train")
ap.add_argument("--val_split", default="holdout_val")
ap.add_argument("--test_split", default="holdout_test")
ap.add_argument("--gpu", default="0")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

from dataclasses import dataclass
from typing import Any
import torch
from transformers import (WhisperProcessor, WhisperForConditionalGeneration,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer, set_seed)
from datasets import Dataset
import exp_common as C

name = ("smoke_" if args.smoke else "") + args.name
out_dir = Path(C.PROJECT) / "runs" / name
out_dir.mkdir(parents=True, exist_ok=True)
set_seed(args.seed)

processor = WhisperProcessor.from_pretrained(args.model_id)
processor.feature_extractor.sampling_rate = 16000
processor.tokenizer.set_prefix_tokens(language="arabic", task="transcribe")

train_df, val_df, test_df = (C.read_split(s) for s in (args.train_split, args.val_split, args.test_split))
if args.smoke:
    train_df, val_df, test_df = train_df.head(64), val_df.head(16), test_df.head(16)
train_ds = Dataset.from_pandas(train_df[["audio_path", "text"]])
val_ds = Dataset.from_pandas(val_df[["audio_path", "text"]])

@dataclass
class Collator:
    processor: Any
    start_id: int
    def __call__(self, features):
        audios = [C.load_audio(f["audio_path"]) for f in features]
        feats = [{"input_features": self.processor.feature_extractor(a, sampling_rate=C.SR).input_features[0]} for a in audios]
        batch = self.processor.feature_extractor.pad(feats, return_tensors="pt")
        labs = [{"input_ids": self.processor.tokenizer(f["text"]).input_ids} for f in features]
        lb = self.processor.tokenizer.pad(labs, return_tensors="pt")
        labels = lb["input_ids"].masked_fill(lb.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.start_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

model = WhisperForConditionalGeneration.from_pretrained(args.model_id)
model.config.forced_decoder_ids = None
collator = Collator(processor, model.config.decoder_start_token_id)

if args.mode == "decoder_only":
    for p in model.model.encoder.parameters():
        p.requires_grad = False
elif args.mode == "lora":
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"],
                                             lora_dropout=0.05, bias="none"))
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {n_trainable:,} of {n_total:,}", flush=True)

steps = 20 if args.smoke else args.steps
targs = Seq2SeqTrainingArguments(
    output_dir=str(out_dir), per_device_train_batch_size=16, gradient_accumulation_steps=1,
    learning_rate=args.lr, warmup_steps=5 if args.smoke else 100, max_steps=steps, fp16=True,
    eval_strategy="steps", eval_steps=10 if args.smoke else 250, save_strategy="no",
    logging_steps=5 if args.smoke else 25, per_device_eval_batch_size=8, predict_with_generate=False,
    seed=args.seed, data_seed=args.seed, report_to="none", remove_unused_columns=False,
    dataloader_num_workers=0, label_names=["labels"])
trainer = Seq2SeqTrainer(args=targs, model=model, train_dataset=train_ds, eval_dataset=val_ds,
                         data_collator=collator, tokenizer=processor.feature_extractor)
t0 = time.time()
trainer.train()
train_min = (time.time() - t0) / 60
trainer.save_state()

model = trainer.model
if args.mode == "lora":
    model = model.merge_and_unload()
model.save_pretrained(out_dir / "final")
processor.save_pretrained(out_dir / "final")

print("Evaluating on the test set...", flush=True)
test_df = test_df.copy()
test_df["prediction"] = C.whisper_predict(model, processor, test_df)
test_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
rep = C.full_report(test_df)
summary = dict(name=name, family="whisper", init=args.model_id, mode=args.mode, seed=args.seed, lr=args.lr,
               steps_or_epochs=steps, trainable_params=n_trainable, train_minutes=round(train_min, 1), **rep)
json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print("DONE OK:", name)
