"""Compare prediction files with the gold test file.

    python evaluate.py --gold data/test.jsonl --preds base=preds_base.jsonl --preds finetuned=preds_ft.jsonl \
                       --markdown results/comparison.md --json results/metrics.json --show-errors 5

Each --preds is name=path. The raw-output side file <path>.raw.jsonl (written by predict.py) gives the valid-JSON rates."""
import argparse
import json
from pathlib import Path

from extraction import FIELDS, clean_prediction
from metrics import evaluate, field_correct


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_run(path, gold):
    preds = {r["id"]: r["output"] for r in read_jsonl(path)}
    missing = [g["id"] for g in gold if g["id"] not in preds]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} gold ids are missing, e.g. {missing[:3]}")
    raw_path = Path(str(path) + ".raw.jsonl")
    raw = {r["id"]: r["raw"] for r in read_jsonl(raw_path)} if raw_path.exists() else None
    return [preds[g["id"]] for g in gold], ([raw[g["id"]] for g in gold] if raw else None)


def wrong_examples(gold, preds, limit):
    shown = []
    for g, p in zip(gold, preds):
        p = clean_prediction(p)
        bad = [f for f in FIELDS if not field_correct(f, p.get(f), g["output"].get(f))]
        if bad:
            shown.append({"id": g["id"], "input": g["input"], "wrong_fields": {f: {"gold": g["output"][f], "predicted": p[f]} for f in bad}})
        if len(shown) >= limit:
            break
    return shown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--preds", action="append", required=True, help="name=path (repeat for several models)")
    ap.add_argument("--markdown")
    ap.add_argument("--json")
    ap.add_argument("--show-errors", type=int, default=0, help="print N wrong predictions of the LAST model")
    args = ap.parse_args()
    gold = read_jsonl(args.gold)
    results, last = {}, None
    for spec in args.preds:
        name, _, path = spec.partition("=")
        preds, raw = load_run(path, gold)
        results[name] = evaluate(preds, [g["output"] for g in gold], raw)
        last = (name, preds)
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"
    lines = ["| Model | Valid JSON | Schema-valid | Field F1 | Exact match |", "|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {pct(r.get('valid_json'))} | {pct(r.get('schema_valid'))} | {r['field_f1']:.3f} | {pct(r['exact_match'])} |")
    table = "\n".join(lines)
    print(table, f"\n({len(gold)} test rows)")
    for name, r in results.items():
        print(f"{name} per-field F1:", r["per_field_f1"])
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(table + f"\n\n{len(gold)} test rows.\n", encoding="utf-8")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.show_errors:
        print(f"\n{args.show_errors} wrong predictions of {last[0]}:")
        print(json.dumps(wrong_examples(gold, last[1], args.show_errors), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
