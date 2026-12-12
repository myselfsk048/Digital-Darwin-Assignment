"""End-to-end tests of `python -m app.run` using the scripted mock LLM (plumbing, not model quality)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import BASE_ENV, ROOT
from tests.mock_llm import MockLLM

CASES = {json.loads(l)["case_id"]: json.loads(l) for l in (ROOT / "data" / "test_cases.jsonl").read_text().splitlines()}
TRACE_KEYS = {"step", "agent", "event", "tool", "args", "status", "latency_ms"}
EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


@pytest.fixture
def mock():
    m = MockLLM()
    yield m
    m.stop()


def run_app(tmp_path, mock, cases, extra_env=None, raw_lines=None):
    """Runs the exact documented command and returns (result lines, output dir)."""
    inp = tmp_path / "cases.jsonl"
    inp.write_text("\n".join(raw_lines if raw_lines is not None else [json.dumps(c) for c in cases]) + "\n", encoding="utf-8")
    env = {**BASE_ENV, "LLM_BASE_URL": mock.url, "LLM_API_KEY": "test", "LLM_MODEL": "mock", **(extra_env or {})}
    proc = subprocess.run([sys.executable, "-m", "app.run", "--input", str(inp), "--output", str(tmp_path / "out")],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=280)
    assert proc.returncode == 0, proc.stderr[-1500:]
    lines = [json.loads(l) for l in (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    return lines, tmp_path / "out"


def trace(out, case_id):
    return [json.loads(l) for l in (out / "traces" / f"{case_id}.jsonl").read_text(encoding="utf-8").splitlines()]


def pick(*ids):
    return [CASES[i] for i in ids]


def test_exact_command_on_all_20_cases(tmp_path, mock):
    results, out = run_app(tmp_path, mock, list(CASES.values()))
    assert [r["case_id"] for r in results] == list(CASES)                       # same order, one line per case
    for r in results:
        assert {"case_id", "status", "final_answer", "citations"} <= set(r)
        assert r["status"] in {"answered", "abstained", "needs_clarification"}
        fa = r["final_answer"]
        assert set(fa) == {"category", "priority", "refund_eligible", "refund_amount_inr", "kb_article_ids", "reply_draft"}
        assert len(fa["reply_draft"].split()) <= 100
        lines = trace(out, r["case_id"])                                         # one trace file per case
        assert all(set(l) == TRACE_KEYS and l["event"] in EVENTS for l in lines)
        assert [l["step"] for l in lines] == list(range(1, len(lines) + 1))
        assert lines[-1]["event"] == "final" and lines[-1]["agent"] == "orchestrator"
        assert 1 <= lines[-1]["args"]["llm_calls"] <= 10                         # never more than 10 LLM calls
    by = {r["case_id"]: r for r in results}
    assert by["TC01_partial_coupon_share"]["final_answer"]["refund_amount_inr"] == 127.35
    assert by["TC09_claim_above_5000"]["final_answer"]["priority"] == "P1"
    assert by["TC19_order_not_found"]["status"] == "abstained" and by["TC19_order_not_found"]["reason"]
    assert "wallet" in by["TC08_gold_instant_wallet"]["final_answer"]["reply_draft"].lower()


def test_trace_shows_planning_delegation_and_tools(tmp_path, mock):
    _, out = run_app(tmp_path, mock, pick("TC01_partial_coupon_share"))
    lines = trace(out, "TC01_partial_coupon_share")
    events = [l["event"] for l in lines]
    assert events[0] == "plan" and "delegate" in events and "tool_call" in events and "tool_result" in events
    handoffs = [l["args"] for l in lines if l["event"] == "delegate"]
    assert [h["to"] for h in handoffs] == ["triage_agent", "account_agent", "policy_agent"]
    assert all(set(h) == {"from", "to", "goal", "inputs"} for h in handoffs)     # the agreed JSON handoff shape
    assert {l["agent"] for l in lines if l["event"] == "tool_call"} == {"triage_agent", "account_agent", "policy_agent"}
    notes = lines[-1]["args"]["notes"]
    assert {n["agent"] for n in notes} == {"triage_agent", "account_agent", "policy_agent"}   # shared case notes


def test_never_ending_agent_hits_the_cap_and_abstains(tmp_path, mock):
    mock.mode = "never_final"
    results, out = run_app(tmp_path, mock, pick("TC01_partial_coupon_share"))
    assert results[0]["status"] == "abstained"
    assert trace(out, "TC01_partial_coupon_share")[-1]["args"]["llm_calls"] <= 10


def test_garbage_llm_abstains_for_every_case_without_crashing(tmp_path, mock):
    mock.mode = "garbage"
    results, _ = run_app(tmp_path, mock, pick("TC01_partial_coupon_share", "TC02_faq_delivery_hours"))
    assert [r["status"] for r in results] == ["abstained", "abstained"]


def test_llm_server_down_abstains(tmp_path, mock):
    mock.mode = "http500"
    results, out = run_app(tmp_path, mock, pick("TC01_partial_coupon_share"))
    assert results[0]["status"] == "abstained" and "language model" in results[0]["reason"]
    assert trace(out, "TC01_partial_coupon_share")[-1]["args"]["llm_calls"] <= 10


def test_one_llm_hiccup_is_retried(tmp_path):
    flaky = MockLLM(fail_first=True)
    try:
        import tempfile
        results, _ = run_app(Path(tempfile.mkdtemp()), flaky, pick("TC01_partial_coupon_share"))
    finally:
        flaky.stop()
    assert results[0]["status"] == "answered"


def test_bad_reply_draft_falls_back_to_template_with_exact_amount(tmp_path, mock):
    mock.mode = "bad_compose"
    results, out = run_app(tmp_path, mock, pick("TC01_partial_coupon_share"))
    reply = results[0]["final_answer"]["reply_draft"]
    assert results[0]["status"] == "answered" and "127.35" in reply
    assert any(l["event"] == "error" and l["status"] == "fallback" for l in trace(out, "TC01_partial_coupon_share"))


def test_failed_tool_is_retried_then_succeeds(tmp_path, mock):
    results, out = run_app(tmp_path, mock, pick("TC01_partial_coupon_share"), {"MCP_FAULT": "order_get:once"})
    assert results[0]["status"] == "answered" and results[0]["final_answer"]["refund_amount_inr"] == 127.35
    calls = [l for l in trace(out, "TC01_partial_coupon_share") if l["tool"] == "order_get" and l["event"] == "tool_call"]
    assert [c["status"] for c in calls[:2]] == ["ok", "retry"]


def test_tool_that_keeps_failing_gives_abstained_and_the_run_continues(tmp_path, mock):
    results, out = run_app(tmp_path, mock, pick("TC01_partial_coupon_share", "TC02_faq_delivery_hours"),
                           {"MCP_FAULT": "order_get:always"})
    assert results[0]["status"] == "abstained" and "order_get" in results[0]["reason"]
    assert results[1]["status"] == "answered"                                    # the next case is not affected
    assert any(l["event"] == "error" and l["tool"] == "order_get" for l in trace(out, "TC01_partial_coupon_share"))


def test_server_crash_is_recovered_by_restart(tmp_path, mock):
    marker = tmp_path / "crash.marker"
    results, _ = run_app(tmp_path, mock, pick("TC01_partial_coupon_share"),
                         {"MCP_FAULT": "order_get:crash_once", "MCP_FAULT_MARKER": str(marker)})
    assert marker.exists() and results[0]["status"] == "answered"


def test_broken_input_lines_do_not_stop_the_run(tmp_path, mock):
    good = json.dumps(CASES["TC03_perishable_exactly_48h"])
    raw = ["{not json", json.dumps({"case_id": "no_text", "input": {"as_of": "2026-12-01T10:00:00+05:30"}}),
           json.dumps({"case_id": "bad_as_of", "input": {"text": "Order O9003 curd sour refund", "as_of": "yesterday-ish"}}), good]
    results, _ = run_app(tmp_path, mock, None, raw_lines=raw)
    status = {r["case_id"]: r["status"] for r in results}
    assert status["line_1"] == "abstained" and status["no_text"] == "abstained" and status["bad_as_of"] == "abstained"
    assert status["TC03_perishable_exactly_48h"] == "answered"


def test_missing_as_of_uses_the_current_time(tmp_path, mock):
    case = {"case_id": "now_case", "input": {"text": "Order O9003: the curd tubs are sour, refund please."}}
    results, out = run_app(tmp_path, mock, [case])
    assert results[0]["status"] == "answered"
    # delivered in 2026-11 and "now" is later than 48 h after that, so the perishable claim is outside the window
    assert results[0]["final_answer"]["refund_eligible"] is False


def test_unsafe_case_id_cannot_escape_the_output_folder(tmp_path, mock):
    case = {"case_id": "../../evil", "input": {"text": "help"}}
    results, out = run_app(tmp_path, mock, [case])
    assert results[0]["case_id"] == "../../evil"                                 # reported unchanged
    assert not (tmp_path.parent / "evil.jsonl").exists() and any((out / "traces").iterdir())
