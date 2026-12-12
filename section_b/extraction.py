"""Shared by training, prediction and evaluation: the prompt, the target format, and tolerant JSON parsing."""
import json
import re

FIELDS = ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]
INTENTS = ["late_delivery", "missing_item", "damaged_item", "wrong_item", "refund_status", "payment_issue", "cancel_order", "other"]
SENTIMENTS = ["positive", "neutral", "negative"]

SYSTEM_PROMPT = (
    "You extract structured data from a customer message sent to an Indian grocery delivery company. "
    "The message may be in English or Hinglish (Hindi written in English letters). "
    "Reply with ONE JSON object and nothing else, with exactly these keys in this order: "
    "intent, sentiment, order_id, product_name, city, amount_inr.\n"
    f"intent must be one of: {', '.join(INTENTS)}.\n"
    f"sentiment must be one of: {', '.join(SENTIMENTS)}.\n"
    "order_id, product_name and city are copied exactly as written in the message. "
    "amount_inr is the money amount as a plain number (no currency symbol, no commas). "
    "Use null for any field that is not in the message.")


def build_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def target_text(output: dict) -> str:
    """The exact string the model is trained to produce (fixed key order, no extra spaces)."""
    return json.dumps({k: output.get(k) for k in FIELDS}, ensure_ascii=False)


def fallback_output() -> dict:
    """Used when the model's text cannot be parsed. Counts as a wrong answer in the metrics, never as a crash."""
    return {"intent": "other", "sentiment": "neutral", "order_id": None, "product_name": None, "city": None, "amount_inr": None}


def parse_json_object(raw: str):
    """First complete JSON object inside the text (handles ```json fences, <think> blocks, chatter). None if there is none."""
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    start = raw.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_str:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(raw[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = raw.find("{", start + 1)
    return None


def is_schema_valid(obj) -> bool:
    """Exactly the six keys, legal labels, string-or-null text fields, number-or-null amount."""
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return False
    if obj["intent"] not in INTENTS or obj["sentiment"] not in SENTIMENTS:
        return False
    if any(obj[k] is not None and not isinstance(obj[k], str) for k in ("order_id", "product_name", "city")):
        return False
    amount = obj["amount_inr"]
    return amount is None or (isinstance(amount, (int, float)) and not isinstance(amount, bool))


def clean_prediction(obj) -> dict:
    """Turn a parsed (possibly sloppy) object into the exact output schema. Never raises."""
    if not isinstance(obj, dict):
        return fallback_output()
    out = {}
    out["intent"] = obj.get("intent") if obj.get("intent") in INTENTS else "other"
    out["sentiment"] = obj.get("sentiment") if obj.get("sentiment") in SENTIMENTS else "neutral"
    for key in ("order_id", "product_name", "city"):
        value = obj.get(key)
        value = str(value).strip() if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
        out[key] = value or None
    amount = obj.get("amount_inr")
    if isinstance(amount, str):                                   # "1,250" or "Rs 499" -> number
        match = re.search(r"\d[\d,]*\.?\d*", amount)
        amount = float(match.group(0).replace(",", "")) if match else None
    out["amount_inr"] = (int(amount) if float(amount).is_integer() else float(amount)) if isinstance(amount, (int, float)) and not isinstance(amount, bool) else None
    return out
