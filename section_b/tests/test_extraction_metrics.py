import json

import pytest

from extraction import (FIELDS, build_messages, clean_prediction, fallback_output, is_schema_valid, parse_json_object, target_text)
from metrics import evaluate, field_correct

GOLD = {"intent": "damaged_item", "sentiment": "negative", "order_id": "O123", "product_name": "Amul Taaza milk", "city": "Pune", "amount_inr": 68}


def test_target_text_is_valid_json_with_fixed_key_order():
    text = target_text(GOLD)
    assert list(json.loads(text)) == FIELDS
    assert target_text({"intent": "other", "sentiment": "neutral"}) == json.dumps(
        {"intent": "other", "sentiment": "neutral", "order_id": None, "product_name": None, "city": None, "amount_inr": None})


@pytest.mark.parametrize("raw", [
    '{"intent": "other"}', 'Sure! Here it is: {"intent": "other"} hope it helps', '```json\n{"intent": "other"}\n```',
    '<think>hmm {not json}</think>{"intent": "other"}', '{bad json} {"intent": "other"}'])
def test_parse_json_object_finds_the_object(raw):
    assert parse_json_object(raw) == {"intent": "other"}


@pytest.mark.parametrize("raw", ["", "no json here", "{unterminated", "[1, 2, 3]", None])
def test_parse_json_object_returns_none_when_missing(raw):
    assert parse_json_object(raw) is None


def test_braces_inside_strings_do_not_confuse_parser():
    assert parse_json_object('{"city": "A{B}", "x": 1}') == {"city": "A{B}", "x": 1}


def test_schema_validation():
    assert is_schema_valid(GOLD)
    assert not is_schema_valid({**GOLD, "intent": "refund"})
    assert not is_schema_valid({k: v for k, v in GOLD.items() if k != "city"})
    assert not is_schema_valid({**GOLD, "amount_inr": "68"})
    assert not is_schema_valid({**GOLD, "extra": 1})
    assert not is_schema_valid({**GOLD, "amount_inr": True})


def test_clean_prediction_repairs_sloppy_output():
    out = clean_prediction({"intent": "nonsense", "sentiment": "angry", "order_id": " O1 ", "product_name": "", "city": None, "amount_inr": "Rs 1,250"})
    assert out == {"intent": "other", "sentiment": "neutral", "order_id": "O1", "product_name": None, "city": None, "amount_inr": 1250}
    assert clean_prediction("garbage") == fallback_output()
    assert clean_prediction({"amount_inr": 99.5})["amount_inr"] == 99.5


def test_messages_contain_text_and_schema():
    msgs = build_messages("hello")
    assert msgs[1] == {"role": "user", "content": "hello"} and "amount_inr" in msgs[0]["content"]


# ---- metrics, worked by hand ----------------------------------------------------------------
def test_perfect_predictions():
    r = evaluate([GOLD, GOLD], [GOLD, GOLD], [json.dumps(GOLD)] * 2)
    assert r["field_f1"] == 1.0 and r["exact_match"] == 1.0 and r["valid_json"] == 1.0 and r["schema_valid"] == 1.0


def test_hand_computed_f1():
    # one example, 6 gold fields (all non-null). Prediction: intent right, sentiment wrong, order_id right,
    # product null (missed), city wrong value, amount right.  TP=3 (intent, order_id, amount)
    # FN=3 (sentiment, product, city); FP=2 (wrong sentiment, wrong city).  P=3/5=0.6  R=3/6=0.5  F1=2*.6*.5/1.1=0.5455
    pred = {**GOLD, "sentiment": "neutral", "product_name": None, "city": "Mumbai"}
    r = evaluate([pred], [GOLD])
    assert (r["field_precision"], r["field_recall"], r["field_f1"]) == (0.6, 0.5, 0.5455)
    assert r["exact_match"] == 0.0
    assert r["per_field_f1"]["intent"] == 1.0 and r["per_field_f1"]["city"] == 0.0


def test_spurious_value_for_null_gold_field_hurts_precision_only():
    gold = {**GOLD, "city": None}
    pred = {**GOLD, "city": "Pune"}                       # hallucinated city
    r = evaluate([pred], [gold])
    assert r["field_recall"] == 1.0 and r["field_precision"] == 0.8333 and r["exact_match"] == 0.0


def test_both_null_is_correct_and_not_counted():
    gold = {**GOLD, "city": None, "amount_inr": None}
    r = evaluate([gold], [gold])
    assert r["field_f1"] == 1.0 and r["exact_match"] == 1.0


def test_case_and_whitespace_and_number_format_are_ignored():
    assert field_correct("city", "  PUNE ", "pune") and field_correct("amount_inr", 68.0, 68)
    assert not field_correct("amount_inr", 68.5, 68)


def test_invalid_json_rate_uses_raw_outputs():
    raws = [json.dumps(GOLD), "not json", '{"intent": "bogus"}', json.dumps(GOLD)]
    preds = [GOLD, fallback_output(), clean_prediction({"intent": "bogus"}), GOLD]
    r = evaluate(preds, [GOLD] * 4, raws)
    assert r["valid_json"] == 0.75 and r["schema_valid"] == 0.5 and r["exact_match"] == 0.5
