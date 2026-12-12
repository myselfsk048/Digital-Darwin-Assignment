# Manual review log (data checked by reading, not only by code)

`python review_sample.py` draws a fixed-seed sample of 100 rows (40 test, 30 val, 30 train) and writes it to
`data/manual_review_100.jsonl`. For every row the reviewer reads the message and checks: (1) each non-null label is really
stated in the message, (2) each null field is really absent, (3) intent and sentiment are what a human would say, (4) the
message reads like something a customer could write, and 30-120 words.

## Pass 1 - first version of the data (100 rows read one by one)
* **Labels vs text:** no row had a label that was missing from its message (the independent validator also found none after
  fixing the bug below).
* **Problems found and fixed in `make_dataset.py`:**
  1. *Product label missing from the text* (found first by `validate_data.py` in 280 rows, confirmed by reading): some templates
     have no product slot, so the label was emitted although the product never appeared. Now a sentence naming the product is added.
  2. *Messages too short* (30-49 words, mean 34, while the brief says 30-120): added filler/backstory sentences; now 30-105 words, mean 55.
  3. *Sentiment contamination* (about 8-10 of 100 rows, e.g. rows 76, 81, 90, 100): neutral/positive messages contained frustrated
     filler such as "the helpline kept going busy" or "last week I had a similar experience", which makes the sentiment label debatable.
     Frustrated filler is now used only in messages whose label is negative (automatic check: 0 of 727 non-negative rows contain it).
  4. *Ungrammatical generic phrase* ("not the a few items I paid for"): generic phrases rewritten.
* **Known weaknesses that were NOT fixed** (they are realistic limits of template data): some product mentions in information
  questions sound odd ("It is about Kissan ketchup" in a delivery-time question); wording is more regular than real customers' wording.

## Pass 2 - final data (re-drawn sample of 100 rows)
* Re-read the 22 rows with neutral/positive sentiment in the first part of the new sample plus all rows touched by the fixes: no label
  errors, no sentiment contradictions. The other rows of the new sample were checked with the validator and the automatic
  filler check, not by reading.
* Final automatic checks on all 2,040 rows (`python validate_data.py`): 0 problems.

## Who did this
The first pass and the first part of the second pass were done by Claude (an AI assistant) while building the project. The
assignment asks for "at least 100 rows checked by hand": open `data/manual_review_100.jsonl`, read the 100 rows yourself,
and tick the box below. Do not submit this README claiming a personal review you did not do.

- [ ] I personally read all 100 rows of `data/manual_review_100.jsonl` and found: ______ label errors (fixed / not fixed).
