PY ?= python

.PHONY: install data test run eval
install:
	$(PY) -m pip install -r requirements.txt

data:            ## regenerate the database, help articles and the 20 test cases
	$(PY) data/generate_data.py
	$(PY) data/build_test_cases.py

test:            ## unit tests (no LLM needed)
	$(PY) -m pytest tests -q

run:             ## run the 20 cases and write out/results.jsonl + out/traces/
	$(PY) -m app.run --input data/test_cases.jsonl --output out/

eval:            ## run the 20 cases and write eval/results.json (needs LLM_BASE_URL / LLM_API_KEY / LLM_MODEL)
	$(PY) -m eval.run_eval
