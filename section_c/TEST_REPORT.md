# Test report (what was actually run)

Environment used for the final run: fresh Python 3.11.15 virtual environments, created from the **extracted `ShashikantSargam_code.zip`**, with only the pinned `requirements.txt` installed. CPU only, no GPU, no real LLM, no Hugging Face access.

## Passed

| Area | What was run | Result |
|---|---|---|
| A: refund rules | 31 tests with hand-calculated numbers: 48 h / 7 d boundaries (exactly on the limit, +1 s, +1 min), coupon share, delivery fee only for whole order, Gold valid/expired, >Rs 5,000 vs exactly 5,000, 3rd vs 4th refund, 30-day edge, refunds after `as_of`, no over-refund | 31 / 31 |
| A: MCP servers | all 9 tools through real stdio sessions on the real DB/articles; SQL-injection input rejected; DB opened read-only; Hinglish search; data volume (2,010 rows, 36 articles, 12 Hinglish) | 17 / 17 |
| A: pipeline | exact command on all 20 cases; trace format and event order; JSON handoffs; shared notes; 10-call cap incl. a model that never finishes; garbage LLM; LLM server down; flaky first request; tool fails once (retry works); tool fails always (abstained, next case fine); MCP server crash (restarted); broken input lines; missing `as_of`; unsafe case_id | 13 / 13 |
| A: documented commands | `python -m app.run --input cases.jsonl --output out/` -> 20 result lines, 20 traces. `make eval` -> `eval/results.json` | ran OK; all 5 metrics = 1.0 **with the scripted mock LLM**; max 9 LLM calls in any case |
| B: attention | 11 tests incl. comparison with `torch.nn.functional.scaled_dot_product_attention` (plain, causal, padding, combined), no-NaN for fully masked rows, future cannot leak, fp16, gradients. `scratch.py` = 22 lines | 11 / 11 |
| B: metrics and parsing | 21 tests incl. a hand-computed F1 (P 0.6, R 0.5, F1 0.5455), JSON extraction edge cases | 21 / 21 |
| B: data | `validate_data.py` on all 2,040 rows: schema, labels present in text, 30-120 words, no duplicates, no leakage between splits | 0 problems |
| B: pipeline on a tiny random model | `train_lora.py` (r=16, alpha=32, 7 target modules, loss falls) -> adapter -> `predict.py` (adapter and full model, order kept, batching does not change output, empty/missing rows) -> `evaluate.py` -> `make_report.py` | 5 / 5 |
| B: notebook | every `!python ... --flag` in the Colab notebook exists in the script | 2 / 2 |
| B: answers | LoRA count 622,592 per layer / 17,432,576 total confirmed by building the exact architecture with PEFT on the `meta` device; sqrt(128) std confirmed by simulation | matches the hand calculation |
| C | Word file rendered through LibreOffice: **3 pages** (limit 4); key decision 263 words (limit 300); cost rows re-added = Rs 2,31,784 | OK |
| Package | no `.git`, venv, caches, `.env`; no key-like strings; 316 KB (< 25 MB) | OK |

## Bugs the tests found (and which are fixed)
1. Help-article search matched on question words ("how", "when") and brand words -> an unanswerable IPO question found an article. Fixed (stopwords + tests).
2. Dataset generator emitted a product label that was not in the message in 280 rows (found by the independent validator). Fixed.
3. Dataset messages were too short (mean 34 words) and neutral messages contained angry filler. Fixed.
4. Retry code read a timer value before it existed (crash path only), and restarting a crashed MCP server cancelled the main task. Fixed by running each server connection in its own task.
5. Cost table in my first Section C draft was off by Rs 1,000. Fixed and re-added.

## NOT verified (be honest about these)
* **Section A with a real LLM.** Not possible here (no LLM reachable). The scripted mock proves the plumbing, not how well your model picks tools. Run `make eval` yourself.
* **Section B on a GPU:** base-model run, real fine-tuning, loss curve, results table, QLoRA (`--qlora`), Hugging Face upload and loading from the Hub. The README results block is intentionally unfilled until you run the notebook.
* The Colab notebook itself was not executed on Colab (commands were checked against the scripts).
* Section C page count was measured with LibreOffice; open the file once in Word and confirm it is still <= 4 pages. Prices in Section C are assumptions, not vendor quotes.
