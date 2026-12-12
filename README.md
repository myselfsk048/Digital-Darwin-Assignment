# Digital Darwin home assignment - Shashikant Sargam

| Folder | What | Start here |
|---|---|---|
| `section_a/` | Saathi Mart multi-agent support system: orchestrator + triage/account/policy agents + 3 MCP servers (stdio), SQLite + 36 help articles, 20 test cases, evaluation | `section_a/README.md` |
| `section_b/` | Hinglish complaint extraction: dataset (1,600/220/220), LoRA fine-tuning of Qwen3-0.6B, `predict.py`, attention from scratch, `answers.md` | `section_b/README.md` |

Section C (system design) is the separate Word file `ShashikantSargam_section_c.docx`.

Python 3.11. Each section has its own `requirements.txt` (exact versions) and `.env.example`; the root `requirements.txt` is the union of both.
No API keys are stored in this repository: copy `.env.example` to `.env` and fill in your own values.
Large model weights are not in this repository; the fine-tuned adapter is on Hugging Face (link in `section_b/README.md`).
