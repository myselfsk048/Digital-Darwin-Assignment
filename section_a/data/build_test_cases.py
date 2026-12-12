"""Writes data/test_cases.jsonl: 20 cases with expected answers.

Every case input is {"case_id", "input": {"text", "as_of"}} exactly like the official format; the extra "expected" key is
only read by eval/run_eval.py. Amounts are worked out by hand from the data in generate_data.py (see comments).
as_of for all cases = 2026-12-01T10:00:00+05:30.
"""
import json
from pathlib import Path

AS_OF = "2026-12-01T10:00:00+05:30"
ALL3 = ["triage_agent", "account_agent", "policy_agent"]
POLICY_TOOLS = ["order_get", "check_refund_eligibility", "compute_refund_amount", "escalation_check"]


def claim(cid, text, category, priority, eligible, amount, cites, kb, tools=None, agents=None, **extra):
    return {"case_id": cid, "input": {"text": text, "as_of": AS_OF}, "expected": {
        "status": "answered", "category": category, "priority": priority, "refund_eligible": eligible,
        "refund_amount_inr": amount, "expected_citations": cites, "kb_any_of": kb,
        "expected_sub_agents": agents or ALL3, "expected_tools": tools or ["kb_search"] + POLICY_TOOLS, **extra}}


def other(cid, text, status, agents, tools, **extra):
    return {"case_id": cid, "input": {"text": text, "as_of": AS_OF},
            "expected": {"status": status, "expected_citations": [], "kb_any_of": [],
                         "expected_sub_agents": agents, "expected_tools": tools, **extra}}


CASES = [
    # items 136 + 650 = 786, coupon 50 -> milk share 8.6514 -> 127.35; delivery fee not refunded (not whole order)
    claim("TC01_partial_coupon_share", "Hi, order O9001 came last night. The two milk packets were leaking and unusable. Please refund the milk.",
          "damaged_item", "P2", True, 127.35, ["orders:O9001"], ["KB-003", "KB-006", "KB-007"]),
    other("TC02_faq_delivery_hours", "What time does delivery start and end in the day?", "answered", ["triage_agent"], ["kb_search"],
          category="other", priority="P3", refund_eligible=False, refund_amount_inr=None, kb_any_of=["KB-017", "KB-034"]),
    # delivered exactly 48 h before as_of: still eligible. 3 x 45 = 135, no coupon, fee not refunded
    claim("TC03_perishable_exactly_48h", "Order O9003: the curd tubs have gone sour. I want a refund for the curd.",
          "damaged_item", "P2", True, 135.0, ["orders:O9003"], ["KB-003", "KB-006"]),
    # 48 h 1 min -> outside the perishable window
    claim("TC04_perishable_48h_plus_1min", "Order O9004: the curd is sour, please refund it.",
          "damaged_item", "P3", False, None, ["orders:O9004"], ["KB-003", "KB-006"],
          tools=["order_get", "check_refund_eligibility"]),
    # Hinglish, exactly 7 days -> eligible, 1 x 420, fee not refunded
    claim("TC05_hinglish_nonperishable_exactly_7d", "Mera order O9005 me Surf Excel ka packet phata hua tha, refund chahiye.",
          "damaged_item", "P2", True, 420.0, ["orders:O9005"], ["KB-026", "KB-030", "KB-035", "KB-003"]),
    # 7 days 1 minute -> outside the 7-day window
    claim("TC06_nonperishable_7d_plus_1min", "Order O9006: the 5kg rice bag was torn. Refund please.",
          "damaged_item", "P3", False, None, ["orders:O9006"], ["KB-003", "KB-006"],
          tools=["order_get", "check_refund_eligibility"]),
    # whole order: (2x160 + 150) = 470 - coupon 50 + delivery fee 40 = 460
    claim("TC07_whole_order_with_delivery_fee", "O9007: poora order kharab nikla, sab items wapas karo aur paise do.",
          "damaged_item", "P2", True, 460.0, ["orders:O9007"], ["KB-026", "KB-030", "KB-035"]),
    # Gold member valid until 2026-12-31 -> instant wallet refund; milk 68
    claim("TC08_gold_instant_wallet", "Order O9008: the milk packet was expired. Need a refund.",
          "damaged_item", "P2", True, 68.0, ["orders:O9008"], ["KB-003", "KB-006", "KB-012", "KB-010"],
          reply_contains_any=["wallet"]),
    # 2 x 2750 = 5500 > 5000 -> escalate (P1)
    claim("TC09_claim_above_5000", "Order O9009 - both bottles of olive oil arrived broken. I want my money back.",
          "damaged_item", "P1", True, 5500.0, ["orders:O9009"], ["KB-003", "KB-013", "KB-006"]),
    # C9010 already has 3 refunds in the 30 days before as_of -> this is the 4th -> escalate
    claim("TC10_fourth_refund_in_30_days", "Order O9010: the milk packet leaked, refund please.",
          "damaged_item", "P1", True, 68.0, ["orders:O9010", "refunds:R9101", "refunds:R9102", "refunds:R9103"], ["KB-003", "KB-013", "KB-006"]),
    # C9011: 3 refunds, but one is 31 days old (outside the window) -> this is only the 3rd -> no escalation
    claim("TC11_third_refund_not_escalated", "Order O9011: the paneer is spoiled, need a refund.",
          "damaged_item", "P2", True, 95.0, ["orders:O9011"], ["KB-003", "KB-006"]),
    claim("TC12_hinglish_missing_item", "O9012 me dahi nahi aaya. Uska refund chahiye.",
          "missing_item", "P2", True, 45.0, ["orders:O9012"], ["KB-027", "KB-004", "KB-030", "KB-006"]),
    claim("TC13_wrong_item", "Order O9013: I ordered Tata Salt but received sugar instead. Please refund the salt.",
          "wrong_item", "P2", True, 28.0, ["orders:O9013"], ["KB-005", "KB-006"]),
    # delivered_at is empty: the order is still out for delivery. Information only.
    other("TC14_late_order_not_delivered_yet", "My order O9014 is very late, it still has not arrived. Where is it?", "answered",
          ["triage_agent", "account_agent"], ["kb_search", "order_get"],
          category="late_delivery", priority="P3", refund_eligible=False, refund_amount_inr=None,
          expected_citations=["orders:O9014"], kb_any_of=["KB-001", "KB-002", "KB-025"]),
    other("TC15_refund_status", "Where is my refund for order O9015? It has been 2 days.", "answered",
          ["triage_agent", "account_agent"], ["kb_search", "order_get"],
          category="refund_status", priority="P3", refund_eligible=False, refund_amount_inr=None,
          expected_citations=["orders:O9015", "refunds:R9015"], kb_any_of=["KB-009", "KB-029"]),
    other("TC16_unclear_no_order_id_hinglish", "mera order kharab aaya", "needs_clarification", ["triage_agent"], ["kb_search"]),
    other("TC17_unclear_one_word", "help", "needs_clarification", ["triage_agent"], []),
    other("TC18_cannot_be_answered", "When is the Saathi Mart IPO and how can I buy shares?", "abstained", ["triage_agent"], ["kb_search"]),
    other("TC19_order_not_found", "Order O9999 had a damaged packet of rice, please refund it.", "abstained",
          ["triage_agent", "account_agent"], ["order_get"]),
    # delivered 96 h ago: bananas (perishable) are outside 48 h and are left out; rice is inside 7 days.
    # items 60 + 650 = 710, coupon 40 -> rice share 36.6197 -> 613.38; no delivery fee (not the whole order)
    claim("TC20_mixed_partial_eligible", "Order O9020: both the bananas and the rice bag were damaged. Refund please.",
          "damaged_item", "P2", True, 613.38, ["orders:O9020"], ["KB-003", "KB-006"]),
]
if __name__ == "__main__":
    path = Path(__file__).parent / "test_cases.jsonl"
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in CASES), encoding="utf-8")
    print(f"wrote {len(CASES)} cases -> {path}")
