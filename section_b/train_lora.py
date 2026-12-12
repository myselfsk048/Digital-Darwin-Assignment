"""LoRA / QLoRA fine-tuning for the complaint-extraction task (works on a free Colab/Kaggle T4 with fp16).

    python train_lora.py --model Qwen/Qwen3-0.6B --out outputs/qwen3-0.6b-lora
    python train_lora.py --model Qwen/Qwen3-1.7B --qlora            # 4-bit QLoRA (needs bitsandbytes)

Only the answer tokens are trained on (the prompt is masked with -100). Saves the adapter, the tokenizer,
loss_curve.json and loss_curve.png in --out."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from extraction import build_messages, target_text

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]   # as in answers.md Q1


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def encode_example(tokenizer, row, max_len):
    prompt = tokenizer.apply_chat_template(build_messages(row["input"]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(target_text(row["output"]) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for i, b in enumerate(batch):                                 # right padding for training
            n = len(b["input_ids"])
            ids[i, :n], labels[i, :n], mask[i, :n] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def save_loss_curve(log_history, out_dir: Path):
    train = [(h["step"], h["loss"]) for h in log_history if "loss" in h]
    evals = [(h["step"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    (out_dir / "loss_curve.json").write_text(json.dumps({"train_loss": train, "eval_loss": evals}, indent=1), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    if train:
        plt.plot(*zip(*train), label="training loss")
    if evals:
        plt.plot(*zip(*evals), "o-", label="validation loss")
    plt.xlabel("optimizer step")
    plt.ylabel("loss")
    plt.title("LoRA fine-tuning loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="outputs/lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke tests)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--qlora", action="store_true", help="load the base model in 4-bit (bitsandbytes)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N training rows (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {}
    if args.qlora:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=torch.float16)
    # T4 GPUs have no bfloat16, so fp16 on GPU; plain float32 on CPU (used by the smoke tests)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if cuda else torch.float32, **kwargs)
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():                                       # fp16 training needs the trainable LoRA weights in fp32
        if p.requires_grad:
            p.data = p.data.float()
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_rows = read_jsonl(args.train)[: args.limit or None]
    val_rows = read_jsonl(args.val)[: max(8, args.limit // 5) if args.limit else None]
    train = [encode_example(tokenizer, r, args.max_len) for r in train_rows]
    val = [encode_example(tokenizer, r, args.max_len) for r in val_rows]
    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)

    training_args = TrainingArguments(
        output_dir=str(Path(args.out) / "trainer_state"), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * total_steps)), logging_steps=max(1, min(10, total_steps // 5 or 1)),
        eval_strategy="epoch" if args.max_steps < 0 else "no", save_strategy="no", fp16=cuda, report_to="none", seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing, remove_unused_columns=False, dataloader_pin_memory=cuda,
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch")
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=val, data_collator=Collator(tokenizer.pad_token_id))
    trainer.train()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    save_loss_curve(trainer.state.log_history, out)
    (out / "training_args.json").write_text(json.dumps({**vars(args), "train_rows": len(train), "val_rows": len(val), "fp16": cuda}, indent=1))
    print(f"saved adapter + loss curve to {out}")


if __name__ == "__main__":
    main()
