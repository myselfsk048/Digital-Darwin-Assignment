"""Upload the trained LoRA adapter to the Hugging Face Hub (needs your account).

    export HF_TOKEN=hf_xxx        # a token with write access (or run `huggingface-cli login` once)
    python push_to_hub.py --adapter-dir outputs/qwen3-0.6b-lora --repo-id YOUR_USERNAME/hinglish-complaint-extractor-lora

Uploads only the adapter files, tokenizer, loss curve and a generated model card (README.md). Model weights go to Hugging
Face, not GitHub."""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi

CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
language: [en, hi]
tags: [lora, peft, hinglish, information-extraction, saathi-mart]
---

# Hinglish complaint extraction (LoRA adapter for {base})

Reads a customer message (English / Hinglish, 30-120 words) and returns JSON with `intent`, `sentiment`, `order_id`,
`product_name`, `city`, `amount_inr` (`null` for anything not in the message).

- Base model: `{base}`; LoRA r=16, alpha=32 on q,k,v,o,gate,up,down; trained with fp16 on a T4 GPU.
- Data: 1,600 synthetic train rows (template-generated, see the project README) - the model has not seen real customer data.

## Results on the 220-row held-out test set

{table}

## Use

```bash
python predict.py --model-dir {repo} --input test.jsonl --output preds.jsonl
```
or with `peft`: load `{base}`, then `PeftModel.from_pretrained(base_model, "{repo}")`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--repo-id", required=True, help="username/repo-name")
    ap.add_argument("--comparison", default="results/comparison.md", help="markdown table written by evaluate.py")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    folder = Path(args.adapter_dir)
    base = json.loads((folder / "adapter_config.json").read_text())["base_model_name_or_path"]
    table = Path(args.comparison).read_text() if Path(args.comparison).exists() else "(run evaluate.py and re-upload to add the results table)"
    (folder / "README.md").write_text(CARD.format(base=base, table=table, repo=args.repo_id), encoding="utf-8")
    api = HfApi()
    api.create_repo(args.repo_id, exist_ok=True, private=args.private)
    api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, ignore_patterns=["trainer_state/*", "*.pt", "optimizer*"])
    print(f"uploaded: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
