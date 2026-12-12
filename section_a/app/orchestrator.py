"""The orchestrator: plan -> delegate to sub-agents -> check their work against the tool results -> compose the answer.

Design rules that keep the answer reliable:
  * Numbers (eligibility, refund amount, escalation) are taken from the refund_policy TOOL RESULTS in the case record,
    never from the model's text. If the tools were not run, the case is abstained instead of guessed.
  * The model may only cite ids that really appeared in tool results.
  * 10 LLM calls per case at most: each agent gets only the turns that are left after reserving what later steps need.
"""
import json
import re
import time

import httpx

from .agents.account import AccountAgent
from .agents.base import AgentFailed, CaseContext
from .agents.policy import PolicyAgent
from .agents.triage import TriageAgent
from .config import Config
from .llm import CaseLLM, LLMBudgetExceeded, LLMError, extract_json
from .mcp_pool import McpPool, ToolFailure
from .notes import CaseNotes
from .replies import draft_ok, template_reply, trim_to_words
from .trace import Timer, Trace

CATEGORIES = {"late_delivery", "damaged_item", "missing_item", "wrong_item", "refund_status", "other"}
CLAIM_CATEGORIES = {"damaged_item", "missing_item", "wrong_item"}
AGENT_ORDER = ["triage_agent", "account_agent", "policy_agent"]
MIN_TURNS = {"triage_agent": 2, "account_agent": 2, "policy_agent": 3}   # fewest turns each agent needs
COMPOSE_CALLS = 1
ORDER_RE, CUSTOMER_RE = re.compile(r"\bO\d{3,6}\b", re.I), re.compile(r"\bC\d{3,6}\b", re.I)

PLAN_PROMPT = """You are the orchestrator of a customer-support system for Saathi Mart (grocery delivery, Pune).
Sub-agents: triage_agent (category, priority, help article), account_agent (looks up customer, orders, refunds),
policy_agent (refund eligibility, refund amount, escalation).
Plan which sub-agents to run for the message below, in order. triage_agent always runs first. Add account_agent when the
message is about a specific order, delivery or refund. Add policy_agent only when a refund decision or amount is needed.
Reply with JSON only: {"plan": [{"agent": "triage_agent", "goal": "..."}]}"""

COMPOSE_PROMPT = """Write the reply to the customer of Saathi Mart. Rules: at most 70 words; warm and specific; same language as
the customer (language "hinglish" = Hindi-English mix in English letters); use ONLY the facts given - add no promises,
dates or policies; if refund_amount_inr is given, write it exactly. Reply with JSON only: {"reply_draft": "..."}"""


class Orchestrator:
    def __init__(self, cfg: Config, pool: McpPool, http: httpx.AsyncClient):
        self.cfg, self.pool, self.http = cfg, pool, http
        self.agents = {a.name: a for a in (TriageAgent(), AccountAgent(), PolicyAgent())}

    # ------------------------------------------------------------------ one case
    async def handle_case(self, case: dict, trace_path) -> dict:
        trace = Trace(trace_path)
        case_id = case.get("case_id", "unknown")
        started = time.perf_counter()
        ctx = None
        try:
            text = (case.get("input") or {}).get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("input.text is missing or empty")
            as_of = (case.get("input") or {}).get("as_of") or _now_ist()
            ctx = CaseContext(trace, CaseNotes(), CaseLLM(self.cfg, self.http), self.pool, as_of)
            result = await self._run(ctx, text.strip())
        except ToolFailure as exc:
            result = self._abstain(ctx, f"a required tool kept failing: {exc}")
        except (LLMError, LLMBudgetExceeded, AgentFailed) as exc:
            result = self._abstain(ctx, f"the language model could not finish the task: {exc}")
        except Exception as exc:                                       # one bad case must never crash the run
            trace.emit("orchestrator", "error", None, {"error": f"{type(exc).__name__}: {exc}"}, "error", 0)
            result = self._abstain(ctx, f"internal error: {type(exc).__name__}: {exc}")
        trace.emit("orchestrator", "final", None,
                   {"status": result["status"], "final_answer": result["final_answer"], "citations": result["citations"],
                    "reason": result.get("reason"), "llm_calls": ctx.llm.calls if ctx else 0,
                    "notes": ctx.notes.snapshot() if ctx else []},
                   "ok" if result["status"] != "abstained" else "abstained", (time.perf_counter() - started) * 1000)
        trace.close()
        return {"case_id": case_id, **result}

    # ------------------------------------------------------------------ the flow
    async def _run(self, ctx: CaseContext, text: str) -> dict:
        plan = await self._make_plan(ctx, text)
        tri = await self._delegate(ctx, "triage_agent", plan, {"text": text, "as_of": ctx.as_of})
        tri = self._normalise_triage(tri, text)
        ctx.notes.add("triage_agent", "triage", tri)
        lang = tri["language"]
        kb_ids = [i for i in tri["kb_article_ids"] if i in self._seen_kb_ids(ctx)]

        if tri["needs_clarification"]:
            return self._clarify(tri, tri["clarification_question"] or _default_question(lang), "message is unclear")

        category = tri["category"]
        needs_policy = category in CLAIM_CATEGORIES or (category == "late_delivery" and tri["wants_refund"])
        needs_account = needs_policy or category in {"refund_status", "late_delivery"}
        needed = [a for a in AGENT_ORDER if a == "triage_agent" or (a == "account_agent" and needs_account)
                  or (a == "policy_agent" and needs_policy)]
        if needed != [s["agent"] for s in plan]:
            ctx.trace.emit("orchestrator", "plan", None, {"replan": needed, "why": f"category is {category}"}, "ok", 0)

        # ---- information only: answer from the help article, or abstain when the library has nothing
        if not needs_account:
            if not (tri["kb_answer_available"] and kb_ids):
                return self._abstain(ctx, "no help article answers this question", tri)
            facts = {"language": lang, "situation": "info", "kb_answer": tri["kb_answer"]}
            reply = await self._compose(ctx, facts, "info" if tri["kb_answer"] else "abstain")
            return self._answer(tri, "P3", False, None, kb_ids, reply, kb_ids)

        # ---- account lookup
        acc = await self._delegate(ctx, "account_agent", plan, {
            "triage": tri, "text": text, "as_of": ctx.as_of}, expected=needed)
        ctx.notes.add("account_agent", "account", acc)
        orders = [r for r in ctx.results if r["agent"] == "account_agent" and r["tool"] == "order_get"]
        found = [r["result"] for r in orders if r["result"].get("found")]
        if acc.get("needs_clarification") and not found:
            return self._clarify(tri, acc.get("clarification_question") or _default_question(lang), "which order is meant is unclear")
        if not found:
            asked = tri["order_id"] or acc.get("order_id")
            return self._abstain(ctx, f"order {asked} was not found in our records" if asked else
                                 "no matching order was found in our records", tri)
        order = found[-1]["order"]
        oid, customer_id = order["order_id"], order["customer_id"]
        citations = kb_ids + [f"orders:{oid}"]

        # ---- refund status question: answer from refunds_list
        if category == "refund_status" and not needs_policy:
            refunds = self._refunds_for(ctx, oid, found[-1])
            text_status = _refund_status_text(refunds, lang)
            facts = {"language": lang, "situation": "refund_status", "order_id": oid, "refund_status_text": text_status}
            reply = await self._compose(ctx, facts, "refund_status")
            return self._answer(tri, "P3", False, None, kb_ids, reply, citations + [f"refunds:{r['refund_id']}" for r in refunds])

        # ---- late delivery, no refund wanted: just report the order status
        if not needs_policy:
            delivered = bool(order.get("delivered_at"))
            situation = "info" if delivered else "late_in_transit"
            kb_answer = tri["kb_answer"] or ("Your order shows as delivered." if delivered else None)
            reply = await self._compose(ctx, {"language": lang, "situation": situation, "order_id": oid,
                                              "order_status": order["status"], "kb_answer": kb_answer}, situation)
            return self._answer(tri, "P3", False, None, kb_ids, reply, citations)

        # ---- refund decision by policy_agent (numbers come from the tool results)
        pol = await self._delegate(ctx, "policy_agent", plan, {
            "order_id": oid, "customer_id": customer_id, "claimed_items": acc.get("claimed_items") or [],
            "whole_order": bool(acc.get("whole_order")), "as_of": ctx.as_of}, expected=needed)
        ctx.notes.add("policy_agent", "policy", pol)
        decision = self._read_policy_results(ctx, oid)
        if isinstance(decision, str):
            return self._abstain(ctx, decision, tri)
        amount, escalate = decision["amount"], decision["escalate"]
        eligible = amount > 0
        if eligible:
            situation = "refund_escalated" if escalate else "refund_approved"
            priority = "P1" if escalate else "P2"
        else:
            situation, priority = "not_eligible", "P3"
        if escalate and decision["escalation"]["counted_refund_ids"] and any(
                "refund number" in r for r in decision["escalation"]["reasons"]):
            citations += [f"refunds:{r}" for r in decision["escalation"]["counted_refund_ids"]]
        facts = {"language": lang, "situation": situation, "order_id": oid,
                 "refund_amount_inr": amount if eligible else None, "escalated": escalate,
                 "instant_wallet_refund": decision["wallet"] and eligible and not escalate,
                 "not_eligible_reason": decision["why_not"], "items_not_refunded": decision["excluded"]}
        reply = await self._compose(ctx, facts, situation)
        return self._answer(tri, priority, eligible, amount if eligible else None, kb_ids, reply, citations)

    # ------------------------------------------------------------------ steps
    async def _make_plan(self, ctx: CaseContext, text: str) -> list[dict]:
        default = [{"agent": a, "goal": g} for a, g in (
            ("triage_agent", "find category, priority and help article"),
            ("account_agent", "look up the customer, order and refunds"),
            ("policy_agent", "check refund eligibility, amount and escalation"))]
        plan, source = default, "default"
        try:
            raw = await ctx.llm.chat([{"role": "system", "content": PLAN_PROMPT},
                                      {"role": "user", "content": json.dumps({"message": text, "as_of": ctx.as_of}, ensure_ascii=False)}])
            parsed = (extract_json(raw) or {}).get("plan")
            steps = [s for s in (parsed or []) if isinstance(s, dict) and s.get("agent") in AGENT_ORDER]
            if steps:
                steps.sort(key=lambda s: AGENT_ORDER.index(s["agent"]))
                if steps[0]["agent"] != "triage_agent":
                    steps.insert(0, default[0])
                plan, source = steps, "llm"
        except (LLMError, LLMBudgetExceeded):
            pass                                                        # planning is optional: fall back to the default plan
        ctx.trace.emit("orchestrator", "plan", None, {"plan": plan, "source": source}, "ok", 0)
        return plan

    async def _delegate(self, ctx: CaseContext, agent_name: str, plan: list[dict], inputs: dict, expected: list | None = None) -> dict:
        goal = next((s.get("goal") for s in plan if s["agent"] == agent_name), None) or self.agents[agent_name].role[:80]
        handoff = {"from": "orchestrator", "to": agent_name, "goal": goal, "inputs": inputs}
        ctx.trace.emit("orchestrator", "delegate", None, handoff, "ok", 0)
        later = AGENT_ORDER[AGENT_ORDER.index(agent_name) + 1:]
        pending = set(expected) if expected else self._pending(plan)     # after triage we know which agents really still run
        reserve = COMPOSE_CALLS + sum(MIN_TURNS[a] for a in later if a in pending)
        return await self.agents[agent_name].run(ctx, handoff, max(1, ctx.llm.remaining - reserve))

    @staticmethod
    def _pending(plan):
        return {s["agent"] for s in plan}

    async def _compose(self, ctx: CaseContext, facts: dict, situation: str) -> str:
        lang = facts.get("language", "en")
        fallback = template_reply(situation, lang, facts)
        if ctx.llm.remaining < 1 or situation in {"abstain"} or (situation == "info" and not facts.get("kb_answer")):
            return fallback
        try:
            raw = await ctx.llm.chat([{"role": "system", "content": COMPOSE_PROMPT},
                                      {"role": "user", "content": json.dumps(facts, ensure_ascii=False)}])
            draft = (extract_json(raw) or {}).get("reply_draft")
            if isinstance(draft, str) and draft_ok(draft.strip(), facts):
                return draft.strip()
            ctx.trace.emit("orchestrator", "error", None, {"error": "reply draft rejected, template used"}, "fallback", 0)
        except (LLMError, LLMBudgetExceeded):
            ctx.trace.emit("orchestrator", "error", None, {"error": "reply LLM call failed, template used"}, "fallback", 0)
        return fallback

    # ------------------------------------------------------------------ reading tool results
    @staticmethod
    def _seen_kb_ids(ctx: CaseContext) -> set:
        seen = set()
        for r in ctx.results:
            if r["tool"] == "kb_search":
                seen |= {x["article_id"] for x in r["result"].get("results", [])}
            elif r["tool"] == "kb_get_article" and r["result"].get("found"):
                seen.add(r["result"]["article_id"])
        return seen

    @staticmethod
    def _refunds_for(ctx: CaseContext, order_id: str, order_result: dict) -> list[dict]:
        refunds = [r for r in order_result.get("refunds", [])]
        for rec in ctx.results:
            if rec["tool"] == "refunds_list":
                refunds += [r for r in rec["result"].get("refunds", []) if r.get("order_id") == order_id]
        unique = {r["refund_id"]: r for r in refunds}
        return sorted(unique.values(), key=lambda r: r["created_at"])

    @staticmethod
    def _read_policy_results(ctx: CaseContext, order_id: str):
        """Return the verified decision, or a string explaining why the policy step cannot be trusted."""
        mine = [r for r in ctx.results if r["agent"] == "policy_agent"]
        last = lambda tool: next((r for r in reversed(mine) if r["tool"] == tool and "error" not in r["result"]), None)
        elig, comp, esc = last("check_refund_eligibility"), last("compute_refund_amount"), last("escalation_check")
        if not comp or not comp["result"].get("order_found"):
            return "the refund amount could not be computed with the refund policy tools"
        if not elig:
            return "refund eligibility was not checked with the refund policy tools"
        amount = comp["result"]["refund_amount_inr"]
        escalation = {"escalate": False, "reasons": [], "counted_refund_ids": []}
        if amount > 0:
            if not esc or abs(float(esc["result"].get("amount_inr", -1)) - amount) > 0.01:
                return "the escalation check was not completed for the computed amount"
            escalation = esc["result"]
        reasons = [l["reason"] for l in elig["result"].get("lines", []) if not l.get("eligible")]
        return {"amount": amount, "escalate": bool(escalation["escalate"]), "escalation": escalation,
                "wallet": bool(elig["result"].get("instant_wallet_refund")),
                "why_not": "; ".join(dict.fromkeys(reasons)) or None,
                "excluded": comp["result"].get("excluded", [])}

    @staticmethod
    def _normalise_triage(tri: dict, text: str) -> dict:
        """Trust the model's judgement but make sure every field exists and has a legal value."""
        lang = "hinglish" if str(tri.get("language", "")).lower().startswith("hing") else "en"
        category = tri.get("category") if tri.get("category") in CATEGORIES else "other"
        order_id = tri.get("order_id") or (ORDER_RE.search(text).group(0).upper() if ORDER_RE.search(text) else None)
        customer_id = tri.get("customer_id") or (CUSTOMER_RE.search(text).group(0).upper() if CUSTOMER_RE.search(text) else None)
        return {"category": category, "language": lang,
                "order_id": order_id.strip().upper() if isinstance(order_id, str) else None,
                "customer_id": customer_id.strip().upper() if isinstance(customer_id, str) else None,
                "customer_name": tri.get("customer_name"), "items_mentioned": tri.get("items_mentioned") or [],
                "wants_refund": bool(tri.get("wants_refund")),
                "needs_clarification": bool(tri.get("needs_clarification")),
                "clarification_question": tri.get("clarification_question"),
                "kb_answer_available": bool(tri.get("kb_answer_available", bool(tri.get("kb_article_ids")))),
                "kb_article_ids": [i for i in (tri.get("kb_article_ids") or []) if isinstance(i, str)],
                "kb_answer": tri.get("kb_answer")}

    # ------------------------------------------------------------------ result shapes
    @staticmethod
    def _answer(tri, priority, eligible, amount, kb_ids, reply, citations) -> dict:
        return {"status": "answered", "citations": list(dict.fromkeys(citations)),
                "final_answer": {"category": tri["category"], "priority": priority, "refund_eligible": eligible,
                                 "refund_amount_inr": amount, "kb_article_ids": kb_ids, "reply_draft": trim_to_words(reply)}}

    @staticmethod
    def _clarify(tri, question, reason) -> dict:
        return {"status": "needs_clarification", "reason": reason, "citations": [],
                "final_answer": {"category": tri["category"], "priority": "P3", "refund_eligible": False,
                                 "refund_amount_inr": None, "kb_article_ids": [], "reply_draft": trim_to_words(question)}}

    @staticmethod
    def _abstain(ctx, reason, tri=None) -> dict:
        lang = tri["language"] if tri else "en"
        if ctx:
            ctx.trace.emit("orchestrator", "error", None, {"abstained": reason}, "abstained", 0)
        return {"status": "abstained", "reason": reason, "citations": [],
                "final_answer": {"category": tri["category"] if tri else "other", "priority": "P3", "refund_eligible": False,
                                 "refund_amount_inr": None, "kb_article_ids": [],
                                 "reply_draft": template_reply("abstain", lang, {})}}


def _default_question(lang: str) -> str:
    return ("Kripya apna order id aur problem bataiye." if lang == "hinglish"
            else "Could you share your order id and tell us what went wrong?")


def _refund_status_text(refunds: list[dict], lang: str) -> str:
    if not refunds:
        return "Is order par abhi koi refund nahi dikh raha." if lang == "hinglish" else "I do not see a refund on this order yet."
    r = refunds[-1]
    when = str(r["created_at"])[:10]
    return (f"Rs {r['amount_inr']:g} ka refund {when} ko process ho chuka hai (refund {r['refund_id']})." if lang == "hinglish"
            else f"A refund of Rs {r['amount_inr']:g} was processed on {when} (refund {r['refund_id']}).")


def _now_ist() -> str:
    from mcp_servers.common import now_ist
    return now_ist().isoformat(timespec="seconds")
