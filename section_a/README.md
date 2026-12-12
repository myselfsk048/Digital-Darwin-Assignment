# Section A - Saathi Mart multi-agent support system (orchestrator + 3 agents + 3 MCP servers)

Reads a customer message (English or Hinglish), checks the customer's orders, applies the refund rules, finds the right help
article and writes a reply of at most 100 words. Unclear message -> asks a question (`needs_clarification`). Answer not available or a
tool keeps failing -> `abstained` with a reason. It never guesses.

## 1. Install, run, test (Python 3.11)

```bash
cd section_a
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (any OpenAI-compatible service or local Ollama)

python -m app.run --input cases.jsonl --output out/     # the official command  -> out/results.jsonl + out/traces/<case_id>.jsonl
make test                                               # 61 unit/integration tests, no LLM needed (uses a scripted mock LLM)
make eval                                               # runs the 20 test cases with YOUR LLM, writes eval/results.json
```

* **LLM settings:** `LLM_BASE_URL` (e.g. `https://api.openai.com/v1` or `http://localhost:11434/v1` for Ollama), `LLM_API_KEY`, `LLM_MODEL`.
  Only the plain `/chat/completions` API with a text answer is used (no native function-calling needed), so almost any chat model works.
  A model that can follow "reply with one JSON object" instructions is needed; very small models may struggle with the tool-choice step.
* **Data:** `DATA_DB` = SQLite file (default `data/saathi_mart.db`), `DOCS_DIR` = folder with `KB-001.md` ... (default `data/docs`). The servers open the
  database **read-only**. `python data/generate_data.py` rebuilds the data; `python data/build_test_cases.py` rebuilds the 20 cases.
* **Input line:** `{"case_id": "...", "input": {"text": "...", "as_of": "2026-12-01T10:00:00+05:30"}}`. Every time window is counted from `as_of`
  (current time only if it is missing). **Output line:** `{"case_id", "status", "final_answer": {category, priority, refund_eligible,
  refund_amount_inr, kb_article_ids, reply_draft}, "citations": [...]}` plus a `reason` for `abstained` / `needs_clarification`.

## 2. How it works

```
 message --> Orchestrator --plan(LLM)--> triage_agent --(JSON handoff)--> account_agent --(JSON handoff)--> policy_agent
                 |  shared case notes, trace, LLM-call counter (max 10)        |                  |                |
                 v                                                    helpdesk_kb (MCP)    crm_db (MCP)    refund_policy (MCP)
          checks the agents' work against the tool results, sets status / priority, writes the reply
```

| Part | Job |
|---|---|
| **Orchestrator** (`app/orchestrator.py`) | asks the LLM for a plan, delegates with `{"from","to","goal","inputs"}` handoffs, keeps shared notes, re-plans if triage shows another agent is needed, verifies results, composes the reply |
| **triage_agent** | category, priority hint, extracts order/customer ids, finds help articles (`helpdesk_kb`), asks a clarification question when the message is unclear |
| **account_agent** | verifies customer and order, maps the items the customer mentions (also Hinglish: *doodh*, *dahi*...) to SKUs (`crm_db`) |
| **policy_agent** | eligibility, exact amount, escalation (`refund_policy`) |
| **MCP servers** (`mcp_servers/`) | `helpdesk_kb`: `kb_search`, `kb_get_article` - `crm_db`: `customer_get`, `orders_list`, `order_get`, `refunds_list` - `refund_policy`: `check_refund_eligibility`, `compute_refund_amount`, `escalation_check`. Python `mcp==2.3.0`, stdio |

**Agents choose their tools themselves.** At start-up the pool calls `list_tools()` on every server; each agent's prompt contains the tool names, descriptions
and JSON schemas of the servers it may use (triage: `helpdesk_kb`, account: `crm_db`, policy: `refund_policy`), and the LLM decides which tools to call and with
which arguments. There is no case-to-tool table anywhere in the code. The orchestrator also does not trust the model's numbers:

* **Reliable refunds:** eligibility, amount and escalation are taken from the `refund_policy` *tool results*, not from the model's text. If the tools were not run, the case is
  `abstained` instead of guessed. All maths uses `Decimal` and is in `mcp_servers/refund_rules.py`.
* **Citations are verified:** only ids that really appeared in tool results are cited (`kb_article_ids` are filtered the same way).
* **Reply check:** the model's draft must be <= 100 words and contain the exact refund amount; otherwise a fixed English/Hinglish template is used.

### Refund rules as implemented (`mcp_servers/refund_rules.py`, 31 tests with hand-worked numbers)
* Perishable items: eligible if `as_of - delivered_at <= 48 h`; other items `<= 7 days`. **Exactly on the limit is eligible**, one second later is not. No `delivered_at` -> not eligible.
* The coupon is shared over **all** items of the order in proportion to price: refund of a line = line value - coupon x line value / order items total.
* The delivery fee is added only when **every line of the order, in full quantity,** is refunded and nothing is excluded. An expired perishable line therefore also blocks the fee.
* Gold + `tier_valid_until >= as_of` (a date-only value is compared by calendar day in IST) -> instant wallet refund (mentioned in the reply).
* Escalate (priority P1) if the amount is **strictly above Rs 5,000** (exactly 5,000 is not), or the customer already has **3 or more refunds in [as_of - 30 days, as_of]** (this is the 4th). Refunds after `as_of` are ignored.
* Safety net: never refund more than was paid minus refunds already made on the order.
* Priority: P1 escalated, P2 refund due, P3 information only or not eligible.

### Errors, retries, limits
* A failed tool call is retried once (the server process is restarted first if it died); if it still fails -> `abstained` with the reason and an `error` trace event. One failing case never stops the run
  (every case is wrapped; broken input lines become `abstained` results).
* **At most 10 LLM calls per case**, counted in `CaseLLM` including retries; each agent gets only the turns that remain after reserving what later steps need (observed maximum in the 20 cases: 9).
  When the budget is gone the reply template is used instead of the model.
* Trace per case: one JSONL line per step with exactly `step, agent, event, tool, args, status, latency_ms`; events `plan, delegate, tool_call, tool_result, final, error`.

Excerpt of `out/traces/TC10_fourth_refund_in_30_days.jsonl` (customer already has 3 refunds in 30 days -> escalated):
```
 1 orchestrator plan                                   ok  {"plan": [triage_agent, account_agent, policy_agent], "source": "llm"}
 2 orchestrator delegate                               ok  {"from": "orchestrator", "to": "triage_agent", "goal": "...", "inputs": {...}}
 3 triage_agent tool_call   kb_search                  ok  {"query": "damaged spoiled leak refund"}
 5 triage_agent final                                  ok  {"result": {"category": "damaged_item", "order_id": "O9010", ...}}
 7 account_agent tool_call  order_get                  ok  {"order_id": "O9010"}
11 policy_agent tool_call   check_refund_eligibility    ok  {"order_id": "O9010", "items": [{"sku": "MILK-1L"}], "as_of": "2026-12-01T10:00:00+05:30"}
13 policy_agent tool_call   compute_refund_amount       ok  ...
15 policy_agent tool_call   escalation_check            ok  {"customer_id": "C9010", "amount_inr": 68.0, ...}
18 orchestrator final                                  ok  {"status": "answered", "final_answer": {"priority": "P1", "refund_amount_inr": 68.0, ...}}
result: citations = KB-003, KB-026, orders:O9010, refunds:R9101, refunds:R9102, refunds:R9103
```

## 3. Data and the 20 test cases (`data/`)
* `saathi_mart.db`: 166 customers, 442 orders, 1,315 order items, 87 refunds = **2,010 rows** (>= 500), exact schema from the brief. Random bulk data plus hand-built scenario rows
  (ids `C9xxx`/`O9xxx`) whose delivery times sit exactly on the rule boundaries (48 h, 48 h 1 min, 7 d, 7 d 1 min, expired Gold, 3rd vs 4th refund, 30-day edge).
* `docs/KB-001.md ... KB-036.md`: **36 articles, 12 in Hinglish**. Search is BM25 over title, keywords and body; question words and the brand words "saathi mart" are ignored.
* `test_cases.jsonl`: 20 cases with hand-calculated expectations (amounts worked out in the comments of `data/build_test_cases.py`): partial refund with coupon share, 48 h boundary pair, 7 d boundary pair,
  whole order with delivery fee, Gold wallet, claim above Rs 5,000, 4th refund vs 3rd refund, Hinglish missing item, wrong item, late order not yet delivered, refund status, two unclear messages,
  one unanswerable question, one unknown order, one mixed partly-eligible order, one FAQ.

## 4. `make eval` -> `eval/results.json`

| Metric | Definition (share of the 20 cases) |
|---|---|
| `answer_accuracy` | status matches; for `answered` also category, priority, `refund_eligible`, `refund_amount_inr` (within Rs 0.01) |
| `correct_abstained_answers` | of the cases that should be abstained, how many were (also lists false abstentions) |
| `sub_agent_accuracy` | every expected sub-agent appears in a `delegate` event |
| `tool_choice_accuracy` | every expected tool appears in a `tool_call` event |
| `citation_accuracy` | required citations present, one acceptable KB article cited when expected, and every cited id exists in the database / docs folder |

`results.json` also records the model used, per-case details, schema validity, trace-format validity and the LLM calls per case.

## 5. What was verified, and what was not
* **Verified (61 tests, clean Python 3.11):** all 9 MCP tools through real stdio sessions; all refund rules and time boundaries with hand-calculated values; SQL-injection input is rejected; database is read-only;
  the exact `python -m app.run` command on all 20 cases; trace format; the 10-call cap (also with a model that never finishes); broken LLM replies, LLM server down, a flaky first LLM request;
  tool failing once (retry works), failing always (abstained, next case unaffected), and a crashed MCP server (restarted); malformed input lines; missing `as_of`.
* **Not verified:** behaviour with a **real LLM**. The tests use `tests/mock_llm.py`, a scripted OpenAI-compatible stand-in with keyword rules, because no LLM was reachable in the build environment.
  With it all five metrics are 1.0 (`eval/results_mock_llm.json`), which only proves the plumbing. **Run `make eval` with your real model**; that overwrites `eval/results.json` and is the number to quote.
  Prompts may need small adjustments for weaker models.
* Limitations: help-article search is keyword-based (no embeddings), so very different wording can miss an article; the model decides when the message is unclear, so borderline cases depend on the model;
  customer lookup by name is a substring match.
