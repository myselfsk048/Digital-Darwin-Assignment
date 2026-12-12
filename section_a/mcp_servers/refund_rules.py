"""Saathi Mart refund rules as plain functions (no MCP, no DB) so they are easy to test.

Rules implemented (from the assignment):
  1. Perishable items: refundable within 48 h of delivery. Other items: within 7 days (168 h).
     Both are counted from delivered_at to as_of. Exactly on the limit still counts.
  2. A coupon is shared across the items in proportion to their price.
  3. The delivery fee is refunded only when the whole order is refunded.
  4. Gold members (tier_valid_until on or after as_of) get an instant refund to their wallet.
  5. A claim above Rs 5,000, or a 4th refund for the same customer in the 30 days before as_of,
     must be escalated.
"""
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal

from .common import parse_ts, tier_is_valid

PERISHABLE_WINDOW = timedelta(hours=48)
OTHER_WINDOW = timedelta(days=7)
ESCALATION_LIMIT_INR = Decimal("5000")
REFUNDS_BEFORE_ESCALATION = 3  # the 4th refund in the window is escalated
VELOCITY_WINDOW = timedelta(days=30)


def money(value) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def line_eligibility(perishable, delivered_at: datetime | None, as_of: datetime) -> dict:
    """Is one order line still inside its refund window?"""
    window = PERISHABLE_WINDOW if perishable else OTHER_WINDOW
    base = {"window_hours": window.total_seconds() / 3600}
    if delivered_at is None:
        return {**base, "eligible": False, "hours_since_delivery": None,
                "reason": "order has not been delivered (no delivered_at)"}
    elapsed = as_of - delivered_at
    hours = round(elapsed.total_seconds() / 3600, 2)
    if elapsed < timedelta(0):
        return {**base, "eligible": False, "hours_since_delivery": hours,
                "reason": "request time is before the delivery time"}
    if elapsed <= window:
        return {**base, "eligible": True, "hours_since_delivery": hours,
                "reason": f"within the {int(base['window_hours'])}-hour window"}
    return {**base, "eligible": False, "hours_since_delivery": hours,
            "reason": f"outside the {int(base['window_hours'])}-hour window"}


def pick_lines(items: list[dict], claimed: list[dict] | None) -> list[dict]:
    """Match the claim to the order's lines. claimed=None means the whole order (full quantities)."""
    by_sku = {i["sku"]: i for i in items}
    if not claimed:
        return [{"item": i, "qty": int(i["qty"]), "problem": None} for i in items]
    picked = []
    for c in claimed:
        item = by_sku.get(c.get("sku"))
        if item is None:
            picked.append({"item": {"sku": c.get("sku"), "name": None, "perishable": 0, "qty": 0,
                                    "unit_price_inr": 0}, "qty": 0, "problem": "sku is not in this order"})
            continue
        qty = int(c.get("qty") or item["qty"])
        problem = None
        if qty > int(item["qty"]):
            qty, problem = int(item["qty"]), "claimed quantity reduced to the quantity ordered"
        picked.append({"item": item, "qty": qty, "problem": problem})
    return picked


def check_eligibility(order: dict, items: list[dict], claimed: list[dict] | None, as_of: datetime) -> dict:
    delivered_at = parse_ts(order.get("delivered_at"))
    lines = []
    for p in pick_lines(items, claimed):
        item = p["item"]
        if p["problem"] == "sku is not in this order":
            lines.append({"sku": item["sku"], "name": None, "eligible": False, "reason": p["problem"]})
            continue
        result = line_eligibility(item["perishable"], delivered_at, as_of)
        lines.append({"sku": item["sku"], "name": item["name"], "perishable": int(item["perishable"]),
                      "qty": p["qty"], **result})
    return {"lines": lines, "any_eligible": any(l["eligible"] for l in lines),
            "all_eligible": bool(lines) and all(l["eligible"] for l in lines)}


def compute_refund(order: dict, items: list[dict], claimed: list[dict] | None, as_of: datetime,
                   already_refunded: float = 0) -> dict:
    """Refund amount for the lines that are still eligible. All maths in Decimal."""
    delivered_at = parse_ts(order.get("delivered_at"))
    subtotal = sum(Decimal(int(i["qty"])) * Decimal(str(i["unit_price_inr"])) for i in items)
    coupon = Decimal(str(order.get("coupon_inr") or 0))
    fee = Decimal(str(order.get("delivery_fee_inr") or 0))

    lines, excluded = [], []
    for p in pick_lines(items, claimed):
        item, qty = p["item"], p["qty"]
        if p["problem"] == "sku is not in this order":
            excluded.append({"sku": item["sku"], "reason": p["problem"]})
            continue
        elig = line_eligibility(item["perishable"], delivered_at, as_of)
        if not elig["eligible"]:
            excluded.append({"sku": item["sku"], "reason": elig["reason"]})
            continue
        value = Decimal(qty) * Decimal(str(item["unit_price_inr"]))
        share = coupon * value / subtotal if subtotal else Decimal(0)   # proportional coupon share
        lines.append({"sku": item["sku"], "name": item["name"], "qty": qty, "line_value_inr": money(value),
                      "coupon_share_inr": money(share), "refund_inr": money(max(value - share, 0)),
                      "_exact": max(value - share, Decimal(0))})

    items_refund = sum((l["_exact"] for l in lines), Decimal(0))
    # whole order = every line of the order, full quantity, nothing excluded
    refunded_qty = {l["sku"]: l["qty"] for l in lines}
    whole_order = bool(items) and not excluded and all(
        refunded_qty.get(i["sku"]) == int(i["qty"]) for i in items)
    fee_refund = fee if whole_order else Decimal(0)

    total = items_refund + fee_refund
    paid_total = subtotal - coupon + fee
    remaining = max(paid_total - Decimal(str(already_refunded or 0)), Decimal(0))
    capped = total > remaining
    total = min(total, remaining)
    for l in lines:
        l.pop("_exact")
    return {"lines": lines, "excluded": excluded, "items_refund_inr": money(items_refund),
            "delivery_fee_refunded_inr": money(fee_refund), "whole_order": whole_order,
            "already_refunded_inr": money(already_refunded or 0), "capped_by_prior_refunds": capped,
            "refund_amount_inr": money(total)}


def instant_wallet_refund(tier: str | None, tier_valid_until, as_of: datetime) -> bool:
    return (tier or "").lower() == "gold" and tier_is_valid(tier_valid_until, as_of)


def escalation(amount_inr: float, refund_times: list[tuple[str, datetime]], as_of: datetime) -> dict:
    """refund_times: (refund_id, created_at) for this customer. Counts those in [as_of-30d, as_of]."""
    amount = Decimal(str(amount_inr or 0))
    counted = sorted((rid for rid, ts in refund_times if as_of - VELOCITY_WINDOW <= ts <= as_of))
    reasons = []
    if amount <= 0:
        return {"escalate": False, "reasons": ["no refund amount to escalate"],
                "refunds_last_30_days": len(counted), "counted_refund_ids": counted}
    if amount > ESCALATION_LIMIT_INR:
        reasons.append(f"claim of Rs {money(amount)} is above Rs {int(ESCALATION_LIMIT_INR)}")
    if len(counted) >= REFUNDS_BEFORE_ESCALATION:
        reasons.append(f"this would be refund number {len(counted) + 1} for the customer in 30 days")
    return {"escalate": bool(reasons), "reasons": reasons, "refunds_last_30_days": len(counted),
            "counted_refund_ids": counted}
