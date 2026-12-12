"""Independent checks of the dataset files (does NOT reuse the generator's logic).

    python validate_data.py [--data data]   ->  prints a report, writes data/data_report.json, exit code 1 on any problem
Checks: schema and allowed labels, every non-null label really appears in the message, 30-120 words, unique ids and
texts, no text shared between splits, intent/sentiment balance, approximate share of Hinglish messages.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

INTENTS = {"late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status", "payment_issue", "cancel_order", "other"}
SENTIMENTS = {"positive", "neutral", "negative"}
FIELDS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]
HINDI_MARKERS = set("""hai nahi mera meri mujhe aapne bahut kya tha par bhi aur kijiye dijiye chahiye abhi tak raha gaya gayi hua liye
bataiye sakte hoon kab jaldi dhanyavaad shukriya badhiya bilkul maine mere aapka aapki wala wale kitni ghante kuch ho gaya gaye kar karo""".split())
MIN_ROWS = {"train": 1500, "val": 200, "test": 200}


def numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text) if n.replace(",", "").replace(".", "").isdigit()]


def is_hinglish(text: str) -> bool:
    return len(set(re.findall(r"[a-z]+", text.lower())) & HINDI_MARKERS) >= 3


def check_row(row: dict, problems: list, where: str) -> None:
    if not isinstance(row.get("id"), str) or not isinstance(row.get("input"), str) or not isinstance(row.get("output"), dict):
        problems.append(f"{where}: needs id, input (str) and output (dict)")
        return
    out, text = row["output"], row["input"]
    if list(out) != FIELDS:
        problems.append(f"{where}: output keys must be exactly {FIELDS} in this order, got {list(out)}")
        return
    if out["intent"] not in INTENTS:
        problems.append(f"{where}: bad intent {out['intent']!r}")
    if out["sentiment"] not in SENTIMENTS:
        problems.append(f"{where}: bad sentiment {out['sentiment']!r}")
    for key in ("order_id", "product_name", "city"):
        v = out[key]
        if v is not None and (not isinstance(v, str) or v not in text):
            problems.append(f"{where}: {key}={v!r} is not in the text")
    amount = out["amount_inr"]
    if amount is not None and (isinstance(amount, bool) or not isinstance(amount, (int, float)) or not any(abs(n - amount) < 1e-9 for n in numbers(text))):
        problems.append(f"{where}: amount_inr={amount!r} is not a number found in the text")
    if not 30 <= len(text.split()) <= 120:
        problems.append(f"{where}: {len(text.split())} words (need 30-120)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    problems, report, texts = [], {}, {}
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in (args.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            check_row(r, problems, f"{split}/{r.get('id')}")
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            problems.append(f"{split}: duplicate ids")
        if len(rows) < MIN_ROWS[split]:
            problems.append(f"{split}: only {len(rows)} rows (need {MIN_ROWS[split]})")
        texts[split] = {r["input"] for r in rows}
        if len(texts[split]) != len(rows):
            problems.append(f"{split}: duplicate texts")
        words = [len(r["input"].split()) for r in rows]
        report[split] = {"rows": len(rows), "words_min_mean_max": [min(words), round(sum(words) / len(words), 1), max(words)],
                         "hinglish_share": round(sum(is_hinglish(r["input"]) for r in rows) / len(rows), 3),
                         "intents": dict(Counter(r["output"]["intent"] for r in rows)),
                         "sentiments": dict(Counter(r["output"]["sentiment"] for r in rows)),
                         "null_rate": {k: round(sum(r["output"][k] is None for r in rows) / len(rows), 3) for k in FIELDS[2:]}}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if texts[a] & texts[b]:
            problems.append(f"{len(texts[a] & texts[b])} texts appear in both {a} and {b}")
    report["problems"] = problems
    (args.data / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=1))
    print("PROBLEMS:", len(problems), *problems[:15], sep="\n  " if problems else " ")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
