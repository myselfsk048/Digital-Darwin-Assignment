"""A SCRIPTED stand-in for an LLM, served as an OpenAI-compatible /v1/chat/completions endpoint.

It exists only so the pipeline (HTTP client, JSON protocol, MCP calls, retries, call cap, traces, metrics) can be tested
without a real model. It uses keyword rules, so a good score with this mock says nothing about how well a real model
will choose tools or classify messages. Run `make eval` with a real model for that.

Modes (set mock.mode): normal | bad_compose (reply drafts miss the amount) | garbage (never JSON) | http500 | never_final
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ORDER_RE = re.compile(r"\bO\d{3,6}\b", re.I)
SKU_WORDS = {"milk": "MILK-1L", "doodh": "MILK-1L", "curd": "CURD-400G", "dahi": "CURD-400G", "paneer": "PANEER-200G",
             "bananas": "BANANA-DOZ", "banana": "BANANA-DOZ", "rice": "RICE-5KG", "chawal": "RICE-5KG",
             "excel": "DETERGENT-2KG", "detergent": "DETERGENT-2KG", "salt": "SALT-1KG", "olive": "OLIVE-OIL-5L",
             "dal": "DAL-1KG", "bread": "BREAD-400G", "eggs": "EGGS-12"}
HINGLISH = re.compile(r"\b(mera|meri|hai|nahi|chahiye|kharab|aaya|wapas|paise|dahi|poora|uska|nikla|hua|karo|doodh|me)\b", re.I)


def classify(text: str) -> str:
    t = text.lower()
    if re.search(r"refund.*(where|status|kab|kahan|when)|where.*refund", t):
        return "refund_status"
    if re.search(r"damag|leak|spoil|sour|expired|kharab|phata|toota|torn|broken|rotten", t):
        return "damaged_item"
    if re.search(r"missing|not received|nahi aaya|nahi mila", t):
        return "missing_item"
    if re.search(r"wrong|galat|instead|different", t):
        return "wrong_item"
    if re.search(r"\blate\b|delay|\bder\b|not arrived", t) and re.search(r"order|delivery", t):
        return "late_delivery"
    return "other"


def tool_calls(*calls):
    return {"tool_calls": [{"tool": t, "args": a} for t, a in calls]}


def observations(messages):
    out = []
    for m in messages[2:]:
        if m["role"] == "user":
            try:
                obs = json.loads(m["content"]).get("observations")
            except ValueError:
                continue
            if isinstance(obs, list):
                out += obs
    return out


def pick(obs, tool):
    return next((o for o in obs if o.get("tool") == tool), None)


def triage(handoff, obs, mode):
    text = handoff["inputs"]["text"]
    kb = pick(obs, "kb_search")
    if kb is None:                                   # like a real model: turn the message into a short keyword query
        keywords = {"damaged_item": "damaged spoiled leak refund", "missing_item": "missing item not received refund",
                    "wrong_item": "wrong item delivered refund", "refund_status": "refund status",
                    "late_delivery": "late delivery delayed tracking"}.get(classify(text), text)
        return tool_calls(("kb_search", {"query": keywords}))
    cat, results = classify(text), kb["result"]["results"]
    order = ORDER_RE.search(text)
    lang = "hinglish" if HINGLISH.search(text) else "en"
    base = {"category": cat, "priority": "P2" if re.search(r"refund|money back|paise|wapas|paisa", text, re.I) else "P3",
            "language": lang, "order_id": order.group(0).upper() if order else None, "customer_id": None,
            "customer_name": None, "items_mentioned": [], "wants_refund": bool(re.search(r"refund|money back|paise|wapas|paisa", text, re.I)),
            "needs_clarification": False, "clarification_question": None, "kb_answer_available": False,
            "kb_article_ids": [], "kb_answer": None, "reasoning": "mock"}
    if len(text.split()) < 3 or (cat != "other" and not order):
        base.update(needs_clarification=True, clarification_question=(
            "Kripya apna order id bataiye." if lang == "hinglish" else "Could you share your order id and what went wrong?"))
        return {"final": base}
    good = [r for r in results if r["score"] >= 4.0 and len(r["matched_terms"]) >= 2]
    base.update(kb_answer_available=bool(good), kb_article_ids=[r["article_id"] for r in good[:2]])
    if cat == "other" and good:
        art = pick(obs, "kb_get_article")
        if art is None:
            return tool_calls(("kb_get_article", {"article_id": good[0]["article_id"]}))
        body = [l for l in art["result"]["content"].splitlines() if l and not l.startswith(("#", "Category:", "Language:", "Keywords:"))]
        base["kb_answer"] = " ".join(body)[:300]
    return {"final": base}


def account(handoff, obs, mode):
    tri, text = handoff["inputs"]["triage"], handoff["inputs"]["text"]
    got = pick(obs, "order_get")
    if got is None:
        calls = [("order_get", {"order_id": tri["order_id"]})]
        if tri["category"] == "refund_status":
            calls.append(("refunds_list", {"order_id": tri["order_id"]}))
        return tool_calls(*calls)
    if not got["result"].get("found"):
        return {"final": {"found": False, "customer_id": None, "order_id": tri["order_id"], "claimed_items": [],
                          "whole_order": False, "needs_clarification": False, "clarification_question": None, "summary": "order not found"}}
    order, items = got["result"]["order"], {i["sku"] for i in got["result"]["items"]}
    whole = bool(re.search(r"poora order|whole order|sab items|all items", text, re.I))
    claimed = []
    if tri["category"] in {"damaged_item", "missing_item", "wrong_item"} and not whole:
        words = re.findall(r"[a-z]+", text.lower())
        skus = [SKU_WORDS[w] for w in words if w in SKU_WORDS and SKU_WORDS[w] in items]
        claimed = [{"sku": s, "qty": None} for s in dict.fromkeys(skus)]
    return {"final": {"found": True, "customer_id": order["customer_id"], "order_id": order["order_id"], "claimed_items": claimed,
                      "whole_order": whole, "needs_clarification": False, "clarification_question": None, "summary": "mock"}}


def policy(handoff, obs, mode):
    inp = handoff["inputs"]
    items = None if inp["whole_order"] or not inp["claimed_items"] else inp["claimed_items"]
    comp, esc = pick(obs, "compute_refund_amount"), pick(obs, "escalation_check")
    if comp is None:
        args = {"order_id": inp["order_id"], "items": items, "as_of": inp["as_of"]}
        return tool_calls(("check_refund_eligibility", args), ("compute_refund_amount", args))
    amount = comp["result"]["refund_amount_inr"]
    if amount > 0 and esc is None:
        return tool_calls(("escalation_check", {"customer_id": inp["customer_id"], "amount_inr": amount, "as_of": inp["as_of"]}))
    return {"final": {"refund_eligible": amount > 0, "refund_amount_inr": amount or None,
                      "escalate": bool(esc and esc["result"]["escalate"]), "instant_wallet_refund": False, "summary": "mock"}}


def compose(facts, mode):
    amount, oid, hi = facts.get("refund_amount_inr"), facts.get("order_id", "your order"), facts.get("language") == "hinglish"
    sit = facts["situation"]
    if mode == "bad_compose":
        return {"reply_draft": "We are sorry for the trouble and will look into it right away."}
    if sit in {"refund_approved", "refund_escalated"}:
        tail = (" Isse senior agent review karenge." if hi else " A senior agent will review it.") if facts.get("escalated") else (
            (" Paisa turant wallet me aa gaya." if hi else " It is credited instantly to your wallet.") if facts.get("instant_wallet_refund") else "")
        return {"reply_draft": (f"Maaf kijiye, order {oid} ka refund Rs {amount:g} approve hua.{tail}" if hi
                                else f"Sorry about order {oid}. Your refund of Rs {amount:g} is approved.{tail}")}
    if sit == "not_eligible":
        return {"reply_draft": f"Sorry, order {oid} is outside the refund window: {facts.get('not_eligible_reason')}."}
    if sit == "refund_status":
        return {"reply_draft": f"Order {oid}: {facts['refund_status_text']}"}
    if sit == "late_in_transit":
        return {"reply_draft": f"Order {oid} is still on its way. Please check live tracking in the app."}
    return {"reply_draft": facts.get("kb_answer") or "Please check the help article."}


def respond(messages, mode):
    system = messages[0]["content"]
    if mode == "garbage":
        return "I am not able to produce JSON today, sorry!"
    if mode == "never_final" and "ROLE:" in system:
        return json.dumps(tool_calls(("kb_search", {"query": "anything"}) if "triage_agent" in system else ("customer_get", {"name": "x"})))
    if "You are the orchestrator" in system:
        user = json.loads(messages[1]["content"])
        steps = [("triage_agent", "classify")] + ([("account_agent", "look up"), ("policy_agent", "refund")] if ORDER_RE.search(user["message"]) else [])
        return json.dumps({"plan": [{"agent": a, "goal": g} for a, g in steps]})
    if system.startswith("Write the reply"):
        return json.dumps(compose(json.loads(messages[1]["content"]), mode))
    handoff = json.loads(messages[1]["content"])["handoff"]
    obs = observations(messages)
    for name, fn in (("triage_agent", triage), ("account_agent", account), ("policy_agent", policy)):
        if f"ROLE: {name}" in system:
            return json.dumps(fn(handoff, obs, mode))
    return "{}"


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        mock = self.server.mock
        mock.calls += 1
        if mock.mode == "http500" or (mock.fail_first and mock.calls == 1):
            self.send_response(500)
            self.end_headers()
            return
        content = respond(body["messages"], mock.mode)
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class MockLLM:
    def __init__(self, mode="normal", fail_first=False):
        self.mode, self.calls, self.fail_first = mode, 0, fail_first
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.mock = self
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()


if __name__ == "__main__":                       # python -m tests.mock_llm  -> serves on port 8099 until Ctrl+C
    import time
    srv = ThreadingHTTPServer(("127.0.0.1", 8099), _Handler)
    srv.mock = type("M", (), {"mode": "normal", "calls": 0, "fail_first": False})()
    print("mock LLM on http://127.0.0.1:8099/v1 (scripted, for plumbing tests only)")
    srv.serve_forever()
