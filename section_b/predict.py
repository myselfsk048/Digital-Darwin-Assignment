"""Predict structured fields for every row of a JSONL file.

    python predict.py --model-dir <folder or Hugging Face repo> --input test.jsonl --output preds.jsonl

--model-dir may be a LoRA adapter (folder or HF repo containing adapter_config.json; the base model is read from it and the
adapter is merged) or a full model. Output: one line per input row, same order: {"id": ..., "output": {...6 fields...}}.
A side file <output>.raw.jsonl keeps the raw generated text (used to report the valid-JSON rate)."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from extraction import build_messages, clean_prediction, fallback_output, parse_json_object


def load_model(model_dir: str, device: str):
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        from peft import PeftConfig, PeftModel
        adapter = PeftConfig.from_pretrained(model_dir)
    except Exception:
        adapter = None                                                    # not an adapter: a normal full model
    if adapter is None:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(adapter.base_model_name_or_path)
        base = AutoModelForCausalLM.from_pretrained(adapter.base_model_name_or_path, dtype=dtype)
        model = PeftModel.from_pretrained(base, model_dir).merge_and_unload()   # merged = as fast as a normal model
    tokenizer.padding_side = "left"                                       # needed for batched generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.to(device).eval(), tokenizer


def make_prompt(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int, device: str) -> list[str]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def generate_all(model, tokenizer, texts: list[str], batch_size: int, max_new_tokens: int, device: str) -> list[str]:
    prompts = [make_prompt(tokenizer, t) for t in texts]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))      # similar lengths together = less padding
    raw = [""] * len(prompts)
    i = 0
    while i < len(order):
        idx = order[i:i + batch_size]
        try:
            outs = generate_batch(model, tokenizer, [prompts[j] for j in idx], max_new_tokens, device)
        except torch.cuda.OutOfMemoryError:                                   # out of GPU memory: retry this batch with half the size
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            continue
        for j, text in zip(idx, outs):
            raw[j] = text
        i += len(idx)
        print(f"  {min(i, len(order))}/{len(order)} rows", flush=True)
    return raw


def main():
    ap = argparse.ArgumentParser(description="Hinglish complaint extraction")
    ap.add_argument("--model-dir", required=True, help="folder or Hugging Face repo (LoRA adapter or full model)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(args.model_dir, device)
    texts = [str(r.get("input") or "") for r in rows]
    raw = generate_all(model, tokenizer, texts, args.batch_size, args.max_new_tokens, device)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as preds, open(str(out_path) + ".raw.jsonl", "w", encoding="utf-8") as raws:
        for n, (row, text) in enumerate(zip(rows, raw)):
            row_id = row.get("id", f"row-{n}")
            parsed = parse_json_object(text)
            output = clean_prediction(parsed) if parsed is not None else fallback_output()
            preds.write(json.dumps({"id": row_id, "output": output}, ensure_ascii=False) + "\n")
            raws.write(json.dumps({"id": row_id, "raw": text, "parsed": parsed is not None}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} predictions to {out_path}")


if __name__ == "__main__":
    main()
