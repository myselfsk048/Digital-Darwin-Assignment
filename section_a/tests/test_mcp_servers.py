"""All 9 tools, called through real stdio MCP sessions against the generated database and articles."""
import pytest

from tests.helpers import call_tool, call_tools

AS_OF = "2026-12-01T10:00:00+05:30"


# ---- crm_db --------------------------------------------------------------------------------
def test_customer_get_by_id_and_name_and_missing():
    a, b, c, d = call_tools("crm_db", [("customer_get", {"customer_id": "C9008"}),
                                        ("customer_get", {"name": "anil naik"}),
                                        ("customer_get", {"customer_id": "C0000X"}),
                                        ("customer_get", {})])
    assert a["customer"]["tier"] == "gold" and a["customer"]["tier_valid_until"] == "2026-12-31"
    assert b["customer"]["customer_id"] == "C9008"
    assert c == {"found": False}
    assert d["found"] is False


def test_order_get_has_items_and_refunds():
    got, missing = call_tools("crm_db", [("order_get", {"order_id": "O9001"}), ("order_get", {"order_id": "O0"})])
    assert got["order"]["customer_id"] == "C9001" and got["order"]["coupon_inr"] == 50
    assert {i["sku"] for i in got["items"]} == {"MILK-1L", "RICE-5KG"}
    assert missing["found"] is False
    assert call_tool("crm_db", "order_get", {"order_id": "O9015"})["refunds"][0]["refund_id"] == "R9015"


def test_orders_list_and_refunds_list():
    orders, by_customer, by_order, none = call_tools("crm_db", [
        ("orders_list", {"customer_id": "C9010"}), ("refunds_list", {"customer_id": "C9010"}),
        ("refunds_list", {"order_id": "O9015"}), ("refunds_list", {})])
    assert orders["count"] == 4 and orders["orders"][0]["item_lines"] >= 1
    assert {r["refund_id"] for r in by_customer["refunds"]} == {"R9101", "R9102", "R9103"}
    assert by_order["refunds"][0]["amount_inr"] == 127.5
    assert "error" in none


def test_sql_injection_is_rejected():
    res = call_tool("crm_db", "order_get", {"order_id": "O9001' OR '1'='1"})
    assert "invalid order_id" in res["error"]


def test_database_is_read_only():
    import sqlite3
    from tests.helpers import BASE_ENV
    db = sqlite3.connect("file:" + BASE_ENV["DATA_DB"] + "?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM customers")


# ---- refund_policy -------------------------------------------------------------------------
def test_eligibility_exact_boundaries():
    at48, over48, at7d, over7d = call_tools("refund_policy", [
        ("check_refund_eligibility", {"order_id": "O9003", "items": [{"sku": "CURD-400G"}], "as_of": AS_OF}),
        ("check_refund_eligibility", {"order_id": "O9004", "items": [{"sku": "CURD-400G"}], "as_of": AS_OF}),
        ("check_refund_eligibility", {"order_id": "O9005", "items": [{"sku": "DETERGENT-2KG"}], "as_of": AS_OF}),
        ("check_refund_eligibility", {"order_id": "O9006", "items": [{"sku": "RICE-5KG"}], "as_of": AS_OF})])
    assert at48["any_eligible"] is True and at48["lines"][0]["hours_since_delivery"] == 48.0
    assert over48["any_eligible"] is False
    assert at7d["any_eligible"] is True
    assert over7d["any_eligible"] is False and "outside" in over7d["lines"][0]["reason"]


def test_as_of_changes_the_answer():
    """The same order is eligible at one as_of and not at a later one: windows are counted from as_of."""
    early, late = call_tools("refund_policy", [
        ("check_refund_eligibility", {"order_id": "O9001", "items": [{"sku": "MILK-1L"}], "as_of": "2026-12-01T10:00:00+05:30"}),
        ("check_refund_eligibility", {"order_id": "O9001", "items": [{"sku": "MILK-1L"}], "as_of": "2026-12-03T10:00:00+05:30"})])
    assert early["any_eligible"] is True and late["any_eligible"] is False


def test_gold_flag_active_and_expired():
    active, expired, standard = call_tools("refund_policy", [
        ("check_refund_eligibility", {"order_id": "O9008", "as_of": AS_OF}),
        ("check_refund_eligibility", {"order_id": "O9021", "as_of": AS_OF}),
        ("check_refund_eligibility", {"order_id": "O9001", "as_of": AS_OF})])
    assert active["instant_wallet_refund"] is True
    assert expired["tier"] == "gold" and expired["instant_wallet_refund"] is False
    assert standard["instant_wallet_refund"] is False


def test_compute_amounts_against_hand_calculations():
    partial, whole, mixed, none = call_tools("refund_policy", [
        ("compute_refund_amount", {"order_id": "O9001", "items": [{"sku": "MILK-1L"}], "as_of": AS_OF}),
        ("compute_refund_amount", {"order_id": "O9007", "as_of": AS_OF}),
        ("compute_refund_amount", {"order_id": "O9020", "as_of": AS_OF}),
        ("compute_refund_amount", {"order_id": "O9999", "as_of": AS_OF})])
    assert partial["refund_amount_inr"] == 127.35
    assert whole["refund_amount_inr"] == 460.0 and whole["delivery_fee_refunded_inr"] == 40.0   # 470 - 50 + 40
    assert mixed["refund_amount_inr"] == 613.38 and mixed["excluded"][0]["sku"] == "BANANA-DOZ"
    assert none == {"order_found": False, "order_id": "O9999"}


def test_escalation_rules_on_real_data():
    big, fourth, third, boundary = call_tools("refund_policy", [
        ("escalation_check", {"customer_id": "C9009", "amount_inr": 5500, "as_of": AS_OF}),
        ("escalation_check", {"customer_id": "C9010", "amount_inr": 68, "as_of": AS_OF}),
        ("escalation_check", {"customer_id": "C9011", "amount_inr": 95, "as_of": AS_OF}),
        ("escalation_check", {"customer_id": "C9009", "amount_inr": 5000, "as_of": AS_OF})])
    assert big["escalate"] is True
    assert fourth["escalate"] is True and fourth["refunds_last_30_days"] == 3
    assert third["escalate"] is False and third["refunds_last_30_days"] == 2    # the 31-day-old refund is not counted
    assert boundary["escalate"] is False


def test_as_of_missing_falls_back_to_now():
    res = call_tool("refund_policy", "escalation_check", {"customer_id": "C9010", "amount_inr": 68})
    assert res["as_of"].endswith("+05:30")


# ---- helpdesk_kb ---------------------------------------------------------------------------
def test_kb_search_english_and_hinglish():
    en, hi, empty = call_tools("helpdesk_kb", [
        ("kb_search", {"query": "my milk arrived damaged and leaking"}),
        ("kb_search", {"query": "doodh kharab aaya refund chahiye"}),
        ("kb_search", {"query": "zxqv blorp"})])
    assert en["results"][0]["article_id"] in ("KB-003", "KB-006")
    assert any(r["language"] == "hinglish" for r in hi["results"][:3])
    assert hi["results"][0]["article_id"] in ("KB-026", "KB-030", "KB-035")
    assert empty["results"] == []


def test_question_words_do_not_drive_search():
    res = call_tool("helpdesk_kb", "kb_search", {"query": "when and how what where why"})
    assert res["results"] == []


def test_brand_words_do_not_drive_search():
    res = call_tool("helpdesk_kb", "kb_search", {"query": "saathi mart"})
    assert res["results"] == []


def test_kb_get_article():
    ok, missing, bad = call_tools("helpdesk_kb", [("kb_get_article", {"article_id": "KB-006"}),
                                                   ("kb_get_article", {"article_id": "KB-999"}),
                                                   ("kb_get_article", {"article_id": "../../etc/passwd"})])
    assert ok["found"] and "48 hours" in ok["content"]
    assert missing["found"] is False and bad["found"] is False


def test_data_volume_requirements():
    import sqlite3
    from pathlib import Path
    from tests.helpers import BASE_ENV
    db = sqlite3.connect(BASE_ENV["DATA_DB"])
    total = sum(db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("customers", "orders", "order_items", "refunds"))
    docs = sorted(Path(BASE_ENV["DOCS_DIR"]).glob("KB-*.md"))
    assert total >= 500 and len(docs) >= 30
    assert sum("Language: hinglish" in p.read_text(encoding="utf-8") for p in docs) >= 5


# ---- fault injection (used later to test retries) ------------------------------------------
def test_fault_injection_fails_then_recovers():
    res = call_tools("crm_db", [("order_get", {"order_id": "O9001"}), ("order_get", {"order_id": "O9001"})],
                     env={"MCP_FAULT": "order_get:once"})
    assert "_error" in res[0] and res[1]["found"] is True
