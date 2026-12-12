"""Draws the 100-row sample for manual checking (40 test, 30 val, 30 train; fixed seed) and prints it compactly.

    python review_sample.py            # writes data/manual_review_100.jsonl and prints rows 1-50
    python review_sample.py --part 2   # prints rows 51-100
"""
import argparse
import json
import random
from pathlib import Path

DATA = Path(__file__).parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=1)
    part = ap.parse_args().part
    rng = random.Random(11)
    sample = []
    for split, n in (("test", 40), ("val", 30), ("train", 30)):
        rows = [json.loads(l) for l in (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        sample += rng.sample(rows, n)
    rng.shuffle(sample)
    (DATA / "manual_review_100.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample), encoding="utf-8")
    for i, r in enumerate(sample[(part - 1) * 50: part * 50], start=(part - 1) * 50 + 1):
        o = r["output"]
        print(f"[{i}] {r['id']} | {o['intent']} | {o['sentiment']} | oid={o['order_id']} | prod={o['product_name']} | city={o['city']} | amt={o['amount_inr']}\n    {r['input']}")


if __name__ == "__main__":
    main()
