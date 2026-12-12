"""make eval  ->  runs the 20 test cases through the real pipeline and writes eval/results.json

Metric definitions (all are shares of the 20 cases unless stated):
  answer_accuracy         status matches; and for 'answered' cases also category, priority, refund_eligible and
                          refund_amount_inr (within Rs 0.01) match.
  correct_abstained       of the cases that SHOULD be abstained, how many were abstained (also reports false abstentions).
  sub_agent_accuracy      every expected sub-agent appears in a 'delegate' event of the trace.
  tool_choice_accuracy    every expected tool appears in a 'tool_call' event of the trace.
  citation_accuracy       all required citations present, at least one acceptable KB article cited (when one is expected),
                          and every cited id really exists in the database / help-centre folder (nothing invented).
"""
import argparse
import asyncio
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from app.config import ROOT, load_config
from app.run import main_async, safe_name

REQUIRED_KEYS = {"category", "priority", "refund_eligible", "refund_amount_inr", "kb_article_ids", "reply_draft"}
CATEGORIES = {"late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def amounts_match(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) < 0.01)


def answer_correct(exp: dict, res: dict) -> bool:
    if res["status"] != exp["status"]:
        return False
    if exp["status"] != "answered":
        return True
    fa = res["final_answer"]
    return (fa["category"] == exp["category"] and fa["priority"] == exp["priority"]
            and fa["refund_eligible"] == exp["refund_eligible"] and amounts_match(fa["refund_amount_inr"], exp["refund_amount_inr"]))


def citation_exists(cite: str, db: sqlite3.Connection, docs_dir: Path) -> bool:
    kind, _, key = cite.partition(":")
    if cite.startswith("KB-"):
        return (docs_dir / f"{cite}.md").exists()
    table = {"orders": ("orders", "order_id"), "refunds": ("refunds", "refund_id")}.get(kind)
    return bool(table and db.execute(f"SELECT 1 FROM {table[0]} WHERE {table[1]} = ?", (key,)).fetchone())


def citations_correct(exp: dict, res: dict, db, docs_dir) -> bool:
    cited = set(res["citations"])
    if not set(exp.get("expected_citations", [])) <= cited:
        return False
    if exp.get("kb_any_of") and not (set(exp["kb_any_of"]) & cited):
        return False
    return all(citation_exists(c, db, docs_dir) for c in cited)


def trace_facts(path: Path) -> dict:
    lines = read_jsonl(path) if path.exists() else []
    final = next((l for l in reversed(lines) if l["event"] == "final" and l["agent"] == "orchestrator"), {})
    return {"agents": {l["args"].get("to") for l in lines if l["event"] == "delegate"},
            "tools": {l["tool"] for l in lines if l["event"] == "tool_call"},
            "llm_calls": (final.get("args") or {}).get("llm_calls"), "steps": len(lines),
            "latency_ms": final.get("latency_ms"),
            "valid_events": all(set(l) == {"step", "agent", "event", "tool", "args", "status", "latency_ms"} for l in lines)}


def evaluate(cases: list[dict], results: dict, traces_dir: Path, cfg) -> dict:
    db = sqlite3.connect(f"file:{Path(cfg.data_db).resolve()}?mode=ro", uri=True)
    docs_dir = Path(cfg.docs_dir)
    rows, n = [], len(cases)
    for case in cases:
        cid, exp = case["case_id"], case["expected"]
        res = results.get(cid) or {"status": "missing", "final_answer": {}, "citations": []}
        tf = trace_facts(traces_dir / f"{safe_name(cid)}.jsonl")
        fa = res.get("final_answer") or {}
        rows.append({
            "case_id": cid, "expected_status": exp["status"], "actual_status": res["status"],
            "answer_correct": res["status"] != "missing" and answer_correct(exp, res),
            "sub_agents_ok": set(exp["expected_sub_agents"]) <= tf["agents"],
            "tools_ok": set(exp["expected_tools"]) <= tf["tools"],
            "citations_ok": res["status"] != "missing" and citations_correct(exp, res, db, docs_dir),
            "schema_ok": REQUIRED_KEYS <= set(fa) and fa.get("category") in CATEGORIES and len(str(fa.get("reply_draft", "")).split()) <= 100,
            "reply_check_ok": (not exp.get("reply_contains_any")) or any(w in str(fa.get("reply_draft", "")).lower() for w in exp["reply_contains_any"]),
            "llm_calls": tf["llm_calls"], "latency_ms": tf["latency_ms"], "trace_format_ok": tf["valid_events"],
            "got": {"category": fa.get("category"), "priority": fa.get("priority"), "refund_eligible": fa.get("refund_eligible"),
                    "refund_amount_inr": fa.get("refund_amount_inr"), "citations": res["citations"], "reason": res.get("reason")},
            "called_agents": sorted(a for a in tf["agents"] if a), "called_tools": sorted(t for t in tf["tools"] if t)})
    share = lambda key: round(sum(r[key] for r in rows) / n, 4)
    should_abstain = [r for r in rows if r["expected_status"] == "abstained"]
    false_abstain = [r["case_id"] for r in rows if r["actual_status"] == "abstained" and r["expected_status"] != "abstained"]
    calls = [r["llm_calls"] for r in rows if r["llm_calls"] is not None]
    return {"metrics": {
        "answer_accuracy": share("answer_correct"),
        "correct_abstained_answers": {"correct": sum(r["actual_status"] == "abstained" for r in should_abstain),
                                      "expected": len(should_abstain), "false_abstentions": false_abstain,
                                      "rate": round(sum(r["actual_status"] == "abstained" for r in should_abstain) / max(1, len(should_abstain)), 4)},
        "sub_agent_accuracy": share("sub_agents_ok"), "tool_choice_accuracy": share("tools_ok"),
        "citation_accuracy": share("citations_ok")},
        "extra_checks": {"output_schema_valid": share("schema_ok"), "reply_content_checks": share("reply_check_ok"),
                         "trace_format_valid": share("trace_format_ok"),
                         "max_llm_calls_in_a_case": max(calls) if calls else None,
                         "avg_llm_calls_per_case": round(sum(calls) / len(calls), 2) if calls else None},
        "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "data" / "test_cases.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "eval" / "run")
    parser.add_argument("--results", type=Path, default=ROOT / "eval" / "results.json")
    args = parser.parse_args()
    cfg = load_config()
    cases = read_jsonl(args.cases)
    asyncio.run(main_async(args.cases, args.out_dir))
    results = {r["case_id"]: r for r in read_jsonl(args.out_dir / "results.jsonl")}
    report = evaluate(cases, results, args.out_dir / "traces", cfg)
    report = {"run": {"llm_model": cfg.llm_model, "llm_base_url": cfg.llm_base_url, "cases": len(cases),
                      "finished_at": datetime.now().astimezone().isoformat(timespec="seconds")}, **report}
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2), file=sys.stderr)
    print(f"saved {args.results}", file=sys.stderr)


if __name__ == "__main__":
    main()
