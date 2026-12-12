"""Metrics: valid JSON %, field F1 and exact match.

* valid JSON %      share of raw model outputs that contain a parseable JSON object (schema_valid %: and that follow the schema)
* field F1          micro-averaged over (example, field) pairs. gold non-null & predicted equal -> TP; gold non-null & predicted
                    different or missing -> FN (and FP if something wrong was predicted); gold null & predicted non-null -> FP.
                    Fields whose gold and prediction are both null are not counted (they are trivially right).
* exact match       share of examples where all six fields are correct.
Comparison is case-insensitive for text, and numeric (to 2 decimals) for amount_inr."""
import re

from extraction import FIELDS, clean_prediction, is_schema_valid, parse_json_object


def normalise(field: str, value):
    if value is None:
        return None
    if field == "amount_inr":
        return round(float(value), 2)
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def field_correct(field: str, pred, gold) -> bool:
    return normalise(field, pred) == normalise(field, gold)


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def evaluate(preds: list[dict], golds: list[dict], raw_outputs: list[str] | None = None) -> dict:
    """preds/golds: lists of output dicts in the same order. raw_outputs: the model's raw texts (for the JSON validity rates)."""
    assert len(preds) == len(golds), "predictions and gold rows must have the same length"
    counts = {f: [0, 0, 0] for f in FIELDS}                         # tp, fp, fn per field
    exact = 0
    for pred, gold in zip(preds, golds):
        pred = clean_prediction(pred)
        ok_all = True
        for f in FIELDS:
            p, g = normalise(f, pred.get(f)), normalise(f, gold.get(f))
            if g is not None and p == g:
                counts[f][0] += 1
            elif g is not None:
                counts[f][2] += 1
                counts[f][1] += p is not None
            elif p is not None:
                counts[f][1] += 1
            ok_all &= (p == g)
        exact += ok_all
    total = [sum(c[i] for c in counts.values()) for i in range(3)]
    result = {"examples": len(golds), "field_f1": prf(*total)["f1"], "field_precision": prf(*total)["precision"],
              "field_recall": prf(*total)["recall"], "exact_match": round(exact / len(golds), 4) if golds else 0.0,
              "per_field_f1": {f: prf(*counts[f])["f1"] for f in FIELDS}}
    if raw_outputs is not None:
        parsed = [parse_json_object(r) for r in raw_outputs]
        result["valid_json"] = round(sum(p is not None for p in parsed) / len(parsed), 4) if parsed else 0.0
        result["schema_valid"] = round(sum(is_schema_valid(p) for p in parsed) / len(parsed), 4) if parsed else 0.0
    return result


def numbers_hint(value, text: str) -> bool:
    """True if the predicted amount appears as a number somewhere in the message (so the model picked the wrong number)."""
    found = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text) if n.replace(",", "").replace(".", "").isdigit()]
    return any(abs(n - float(value)) < 0.01 for n in found)
