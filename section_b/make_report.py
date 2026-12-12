"""Fill the results part of README.md from the real prediction files (nothing is typed by hand).

    python make_report.py --gold data/test.jsonl --base results/preds_base.jsonl --finetuned results/preds_ft.jsonl \
                          --readme README.md [--loss-curve results/loss_curve.png]

Replaces the text between <!-- RESULTS:START --> and <!-- RESULTS:END --> with: the comparison table, per-field F1, the
loss-curve link and 5 wrong predictions of the fine-tuned model, each with an automatic diagnosis of the error type."""
import argparse
import json
import re
from pathlib import Path

from evaluate import load_run, read_jsonl
from extraction import FIELDS, clean_prediction
from metrics import evaluate, field_correct, numbers_hint


def diagnose(field, gold, pred, text):
    if gold is None:
        return f"invented a `{field}` that the message does not state (gold is null)"
    if pred is None:
        return f"missed the `{field}` that is in the message"
    if field == "intent":
        return f"confused two nearby intents ({gold} vs {pred}); both are described with similar words in complaints"
    if field == "sentiment":
        return f"sentiment is a judgement of tone: gold is {gold}, the model said {pred}; the neutral/negative boundary is the fuzziest label"
    if field == "amount_inr":
        return "took a different number from the text" if numbers_hint(pred, text) else "produced an amount that is not in the text"
    return f"copied a different or partial text span for `{field}`"


def pick_examples(gold, preds, count=5):
    by_kind = {}
    for g, p in zip(gold, preds):
        p = clean_prediction(p)
        for f in FIELDS:
            if not field_correct(f, p.get(f), g["output"].get(f)):
                kind = "missed" if p.get(f) is None else "invented" if g["output"].get(f) is None else f
                by_kind.setdefault(kind, []).append((g, p, f))
                break
    chosen, queues = [], list(by_kind.values())
    while len(chosen) < count and any(queues):                 # round-robin so the five examples show different error types
        for q in queues:
            if q and len(chosen) < count:
                chosen.append(q.pop(0))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--finetuned", required=True)
    ap.add_argument("--readme", required=True)
    ap.add_argument("--loss-curve", default="results/loss_curve.png")
    args = ap.parse_args()
    gold = read_jsonl(args.gold)
    golds = [g["output"] for g in gold]
    runs = {}
    for name, path in (("Base model (no fine-tuning)", args.base), ("Fine-tuned (LoRA)", args.finetuned)):
        preds, raw = load_run(path, gold)
        runs[name] = (preds, evaluate(preds, golds, raw))
    pct = lambda x: f"{100 * x:.1f}%"
    lines = ["| Model | Valid JSON | Schema-valid | Field F1 | Exact match |", "|---|---|---|---|---|"]
    for name, (_, r) in runs.items():
        lines.append(f"| {name} | {pct(r['valid_json'])} | {pct(r['schema_valid'])} | {r['field_f1']:.3f} | {pct(r['exact_match'])} |")
    lines += ["", f"Measured on the {len(gold)}-row test set (`data/test.jsonl`). Per-field F1 of the fine-tuned model: "
              + ", ".join(f"{k} {v:.3f}" for k, v in list(runs.values())[1][1]["per_field_f1"].items()) + ".",
              "", f"Training loss curve: ![loss curve]({args.loss_curve})", "", "### Five wrong predictions of the fine-tuned model", ""]
    for n, (g, p, field) in enumerate(pick_examples(gold, runs["Fine-tuned (LoRA)"][0]), start=1):
        wrong = [f for f in FIELDS if not field_correct(f, p.get(f), g["output"].get(f))]
        lines += [f"**{n}. `{g['id']}`** - message: *{g['input']}*", "",
                  "| field | gold | predicted | why it went wrong (automatic diagnosis) |", "|---|---|---|---|"]
        lines += [f"| {f} | {g['output'][f]!r} | {p[f]!r} | {diagnose(f, g['output'][f], p[f], g['input'])} |" for f in wrong]
        lines.append("")
    block = "\n".join(lines)
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    new = re.sub(r"<!-- RESULTS:START -->.*?<!-- RESULTS:END -->", lambda m: f"<!-- RESULTS:START -->\n{block}\n<!-- RESULTS:END -->", text, flags=re.S)
    if new == text and "<!-- RESULTS:START -->" not in text:
        raise SystemExit("README has no RESULTS markers")
    readme.write_text(new, encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main()
