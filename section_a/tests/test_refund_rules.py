"""Rule tests. Expected numbers are worked out by hand (see comments), not copied from the code."""
from datetime import datetime, timedelta

import pytest

from mcp_servers import refund_rules as rules
from mcp_servers.common import IST, tier_is_valid

AS_OF = datetime(2026, 12, 1, 10, 0, tzinfo=IST)


def order(delivered_at, coupon=0, fee=0):
    return {"delivered_at": delivered_at.isoformat() if delivered_at else None, "coupon_inr": coupon, "delivery_fee_inr": fee}


MILK = {"sku": "MILK", "name": "Milk", "perishable": 1, "qty": 2, "unit_price_inr": 68}
RICE = {"sku": "RICE", "name": "Rice", "perishable": 0, "qty": 1, "unit_price_inr": 650}


# ---- time windows --------------------------------------------------------------------------
@pytest.mark.parametrize("perishable, delta, expected", [
    (1, timedelta(hours=47, minutes=59), True),
    (1, timedelta(hours=48), True),                 # exactly on the limit counts
    (1, timedelta(hours=48, seconds=1), False),
    (0, timedelta(days=6, hours=23), True),
    (0, timedelta(days=7), True),                   # exactly 7 days counts
    (0, timedelta(days=7, minutes=1), False),
    (0, timedelta(hours=49), True),                 # a non-perishable is fine at 49 h
    (1, timedelta(hours=-1), False),                # delivered "after" as_of: nothing to refund
])
def test_windows(perishable, delta, expected):
    assert rules.line_eligibility(perishable, AS_OF - delta, AS_OF)["eligible"] is expected


def test_not_delivered_is_not_eligible():
    assert rules.line_eligibility(1, None, AS_OF)["eligible"] is False


def test_timezone_is_respected():
    # 2026-11-29T04:30:00Z is 10:00 IST on the 29th, exactly 48 h before AS_OF
    delivered = datetime.fromisoformat("2026-11-29T04:30:00+00:00")
    assert rules.line_eligibility(1, delivered, AS_OF)["eligible"] is True


# ---- amounts -------------------------------------------------------------------------------
def test_coupon_is_shared_in_proportion():
    # items total 136 + 650 = 786; coupon 50. Milk share = 50*136/786 = 8.6514 -> refund 136-8.6514 = 127.35
    res = rules.compute_refund(order(AS_OF - timedelta(hours=16), coupon=50, fee=30), [MILK, RICE],
                               [{"sku": "MILK"}], AS_OF)
    assert res["refund_amount_inr"] == 127.35
    assert res["delivery_fee_refunded_inr"] == 0      # not the whole order
    assert res["whole_order"] is False


def test_whole_order_includes_delivery_fee():
    # (136 + 650) - 50 coupon + 40 fee = 776
    items = [dict(MILK), dict(RICE, perishable=0)]
    res = rules.compute_refund(order(AS_OF - timedelta(hours=10), coupon=50, fee=40), items, None, AS_OF)
    assert res["whole_order"] is True
    assert res["refund_amount_inr"] == 776.0


def test_whole_order_requires_every_line_in_full_quantity():
    res = rules.compute_refund(order(AS_OF - timedelta(hours=10), fee=40), [MILK, RICE],
                               [{"sku": "MILK", "qty": 1}, {"sku": "RICE"}], AS_OF)   # only 1 of 2 milk
    assert res["whole_order"] is False and res["delivery_fee_refunded_inr"] == 0
    assert res["refund_amount_inr"] == 68 + 650


def test_expired_perishable_line_blocks_the_fee_and_is_excluded():
    # delivered 96 h ago: bananas (perishable) expired, rice (7 d window) fine.
    # items 60 + 650 = 710, coupon 40: rice share = 40*650/710 = 36.6197 -> 613.38, no delivery fee
    banana = {"sku": "BAN", "name": "Bananas", "perishable": 1, "qty": 1, "unit_price_inr": 60}
    res = rules.compute_refund(order(AS_OF - timedelta(days=4), coupon=40, fee=30), [banana, RICE], None, AS_OF)
    assert res["refund_amount_inr"] == 613.38
    assert res["excluded"] == [{"sku": "BAN", "reason": "outside the 48-hour window"}]
    assert res["whole_order"] is False


def test_nothing_eligible_gives_zero():
    res = rules.compute_refund(order(AS_OF - timedelta(days=9)), [RICE], None, AS_OF)
    assert res["refund_amount_inr"] == 0 and res["lines"] == []


def test_unknown_sku_and_quantity_cap():
    res = rules.compute_refund(order(AS_OF - timedelta(hours=1)), [MILK], [{"sku": "NOPE"}, {"sku": "MILK", "qty": 9}], AS_OF)
    assert {"sku": "NOPE", "reason": "sku is not in this order"} in res["excluded"]
    assert res["lines"][0]["qty"] == 2 and res["refund_amount_inr"] == 136


def test_never_refunds_more_than_was_paid():
    # paid = 136 (no coupon, no fee); 100 already refunded -> only 36 left
    res = rules.compute_refund(order(AS_OF - timedelta(hours=1)), [MILK], None, AS_OF, already_refunded=100)
    assert res["refund_amount_inr"] == 36 and res["capped_by_prior_refunds"] is True


def test_rounding_half_up_to_two_decimals():
    assert rules.money(0.125) == 0.13 and rules.money(2.675) == 2.68


# ---- gold ----------------------------------------------------------------------------------
@pytest.mark.parametrize("tier, until, expected", [
    ("gold", "2026-12-01", True),                  # valid on the same day as as_of
    ("gold", "2026-12-31", True),
    ("gold", "2026-11-30", False),                 # expired yesterday
    ("gold", "2026-12-01T09:59:00+05:30", False),  # datetime one minute before as_of
    ("gold", "2026-12-01T10:00:00+05:30", True),   # on or after as_of
    ("gold", None, False),
    ("silver", "2027-01-01", False),               # not gold
])
def test_gold_instant_refund(tier, until, expected):
    assert rules.instant_wallet_refund(tier, until, AS_OF) is expected


def test_tier_is_valid_handles_zone():
    assert tier_is_valid("2026-12-01T04:30:00Z", AS_OF) is True


# ---- escalation ----------------------------------------------------------------------------
def refunds(*days_ago):
    return [(f"R{i}", AS_OF - timedelta(days=d)) for i, d in enumerate(days_ago)]


def test_amount_above_5000_escalates_but_exactly_5000_does_not():
    assert rules.escalation(5000.01, [], AS_OF)["escalate"] is True
    assert rules.escalation(5000, [], AS_OF)["escalate"] is False


def test_fourth_refund_in_30_days_escalates():
    assert rules.escalation(100, refunds(2, 10, 20), AS_OF)["escalate"] is True      # 3 before -> this is the 4th
    assert rules.escalation(100, refunds(2, 10), AS_OF)["escalate"] is False         # this is only the 3rd


def test_30_day_boundary():
    assert rules.escalation(100, refunds(2, 10, 30), AS_OF)["escalate"] is True      # exactly 30 d is inside
    assert rules.escalation(100, refunds(2, 10, 30.01), AS_OF)["escalate"] is False  # a bit older is outside


def test_refunds_after_as_of_are_ignored():
    future = [("RX", AS_OF + timedelta(days=1))]
    assert rules.escalation(100, refunds(2, 10) + future, AS_OF)["escalate"] is False


def test_no_amount_never_escalates():
    assert rules.escalation(0, refunds(1, 2, 3, 4), AS_OF)["escalate"] is False
