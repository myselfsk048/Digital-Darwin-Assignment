# Section B - Hinglish order-complaint extraction with a LoRA-fine-tuned small language model

Input: a customer message (30-120 words, about 40% Hinglish). Output: JSON with `intent`, `sentiment`, `order_id`,
`product_name`, `city`, `amount_inr` (`null` when a field is not in the message).

* **Model:** `Qwen/Qwen3-0.6B` (on the allowed list), LoRA r=16, alpha=32 on q,k,v,o,gate,up,down, fp16 on a free T4.
* **Hugging Face model:** https://huggingface.co/MyselfSK048/hinglish-complaint-extractor-qwen3-0.6b-lora  *(replace after uploading, see "Upload")*
* **Written answers:** [`answers.md`](answers.md) (LoRA parameter count, scaling factors, attention scaling, B=0 init, merge).
* **From-scratch part:** [`scratch.py`](scratch.py) - masked scaled dot-product attention, 22 lines of plain PyTorch.

## 1. Files

| File | Purpose |
|---|---|
| `make_dataset.py` / `validate_data.py` / `review_sample.py` | build the data / check it independently / draw the 100-row manual sample |
| `data/train.jsonl`, `val.jsonl`, `test.jsonl` | 1,600 / 220 / 220 rows, `{"id","input","output"}` |
| `extraction.py`, `metrics.py` | prompt + JSON parsing shared by everything; the three metrics |
| `train_lora.py` | LoRA / QLoRA training (fp16), saves adapter and loss curve |
| `predict.py` | `python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl` |
| `evaluate.py`, `make_report.py` | compare models; fill the results section of this README from real files |
| `colab_finetune.ipynb` | the whole GPU experiment, cell by cell, for a free Colab/Kaggle T4 |
| `push_to_hub.py` | upload the adapter + model card to Hugging Face |
| `scratch.py`, `tests/` | attention from scratch and all tests |

## 2. Install and test (Python 3.11)

```bash
cd section_b
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python validate_data.py            # dataset checks, must print PROBLEMS: 0
python -m pytest tests -q          # 39 tests: attention, metrics, data format, tiny-model train/predict/evaluate pipeline
```

## 3. How the data was made (and how far to trust it)

* **Method:** a script (`make_dataset.py`, seed 2026) combines hand-written English and Hinglish sentence templates with random
  entities (order ids in 5 formats, 45 product names/Hindi words, 30 cities, amounts written as `₹1,250`, `Rs. 499`, `INR 99`,
  `250 rupaye`, ...). Because every label is *inserted* into the text, labels are correct by construction. It is **template-based
  synthetic data, not LLM-written text**, so real customer wording will be more varied than this data.
* **Realism features:** filler/backstory sentences give lengths of 30-105 words (mean 55); distractor numbers that are *not* amounts
  (quantities, "30 minutes", phone digits); typos and lowercase noise on 30% of rows; 8 intents; sentiment depends on tone.
* **Honest evaluation:** the last 20% of every template pool, and of the products and cities, never appears in train. About half
  the val/test rows use them, so val/test contain wording and entities the model has not seen.
* **Labelling rules:** `order_id`, `product_name`, `city` are copied exactly as written (e.g. `doodh ka packet`); `amount_inr` is the
  money amount as a number (`3,689 rupaye` -> `3689`); `null` if absent.

| split | rows | words (min / mean / max) | Hinglish* | negative / neutral / positive |
|---|---|---|---|---|
| train | 1,600 | 30 / 55.0 / 105 | 41.6% | 1025 / 487 / 88 |
| val | 220 | 30 / 53.6 / 90 | 44.1% | 145 / 56 / 19 |
| test | 220 | 30 / 52.6 / 94 | 45.5% | 143 / 66 / 11 |

\*share of messages with at least 3 common Hindi words. The test set has only 11 positive rows, so positive-sentiment results are noisy.

**Validation.** (1) `validate_data.py` re-checks every row independently of the generator: schema and label values, every non-null
label appears in the text (amounts as numbers), 30-120 words, no duplicate texts, no text shared between splits. It found a real bug
(product labels missing from the text in 280 rows), now fixed. (2) **Manual check of 100 rows** (`data/manual_review_100.jsonl`;
procedure, findings and fixes in [`manual_review_log.md`](manual_review_log.md)): it found short messages, sentiment contamination
by filler sentences and an ungrammatical phrase, all fixed in the generator.

## 4. Training, prediction and the commands I ran

```bash
# 1. baseline: the original model, no fine-tuning, on the test set
python predict.py --model-dir Qwen/Qwen3-0.6B --input data/test.jsonl --output results/preds_base.jsonl
# 2. fine-tune (free T4: fp16, not bf16) - writes outputs/qwen3-0.6b-lora/{adapter, loss_curve.png, loss_curve.json}
python train_lora.py --model Qwen/Qwen3-0.6B --out outputs/qwen3-0.6b-lora --epochs 3 --batch-size 8 --grad-accum 2 --lr 2e-4
# 3. fine-tuned model on the same test set
python predict.py --model-dir outputs/qwen3-0.6b-lora --input data/test.jsonl --output results/preds_ft.jsonl
# 4. compare
python evaluate.py --gold data/test.jsonl --preds base=results/preds_base.jsonl --preds finetuned=results/preds_ft.jsonl --markdown results/comparison.md --json results/metrics.json --show-errors 5
```
All of this is in `colab_finetune.ipynb`. `predict.py` accepts a full model or a LoRA adapter (folder or Hugging Face repo; the base model is
read from `adapter_config.json` and the adapter is merged for speed). It writes one line per input row, in the same order, as
`{"id": ..., "output": {...}}`; if the model's text is not valid JSON it writes a safe all-null fallback (counted as wrong) instead of failing,
and it writes the raw text to `<output>.raw.jsonl` for the valid-JSON rate. The same prompt (`extraction.py`) is used for the base model,
for training and for inference.

**How the two models were tested:** same 220 test rows, same prompt, greedy decoding (no sampling), batch size 16, `max_new_tokens=120`.
*Valid JSON* = raw output contains a parseable JSON object; *schema-valid* = and has exactly the 6 keys with legal labels. *Field F1* =
micro-averaged over (row, field) pairs; a wrong or invented value counts as a false positive and a missing one as a false negative; both
null = not counted. *Exact match* = all 6 fields right (text compared case-insensitively, amounts numerically). Definitions with a worked example
are in `metrics.py` and `tests/test_extraction_metrics.py`.

**Testing the model on Hugging Face:** after upload, run
`python predict.py --model-dir MyselfSK048/hinglish-complaint-extractor-qwen3-0.6b-lora --input data/test.jsonl --output results/preds_hub.jsonl`
and `python evaluate.py --gold data/test.jsonl --preds hub=results/preds_hub.jsonl` (cell 9 of the notebook); the numbers must equal the local
fine-tuned run.

**Upload:** `export HF_TOKEN=...` then `python push_to_hub.py --adapter-dir outputs/qwen3-0.6b-lora --repo-id MyselfSK048/hinglish-complaint-extractor-qwen3-0.6b-lora`.
Model weights go to Hugging Face, not GitHub.

## 5. Results

<!-- RESULTS:START -->
| Model | Valid JSON | Schema-valid | Field F1 | Exact match |
|---|---|---|---|---|
| Base model (no fine-tuning) | 100.0% | 20.4% | 0.507 | 0.4% |
| Fine-tuned (LoRA) | 100.0% | 100.0% | 0.885 | 66.4% |

Measured on the 220-row test set (`data/test.jsonl`). Per-field F1 of the fine-tuned model: intent 0.900, sentiment 0.841, order_id 0.821, product_name 0.910, city 0.964, amount_inr 1.000.

Training loss curve: ![loss curve](results/loss_curve.png)

### Five wrong predictions of the fine-tuned model

**1. `test-0001`** - message: *app chat me screenshots bhi daal diye hain agarz aroorat ho to!! is weekend mehmaan aa rahe hain isliye sab time par chahiye tha. Abhi tak order ka wait kar raha hoon aur tracking aage nahi badh rahi. Main kaafi time sea apse order kar raha hoon aur aam taur par sab theek rehta hai. Dehkne ke liye shukriya.*

| field | gold | predicted | why it went wrong (automatic diagnosis) |
|---|---|---|---|
| sentiment | 'neutral' | 'positive' | sentiment is a judgement of tone: gold is neutral, the model said positive; the neutral/negative boundary is the fuzziest label |

**2. `test-0011`** - message: *Arre bhai suno, mustard oil ka seal khula hua tha aur aadha gir chuka tha. Zara ORD-32001 dekh lijiye. Main Pimpri-Chinchwad me rehta hoon. Helpline par call kiya par line baar baar busy aa rahi thi. Main 3 saal se aapka customer hoon. Is baar bahut niraash hoon.*

| field | gold | predicted | why it went wrong (automatic diagnosis) |
|---|---|---|---|
| intent | 'damaged_item' | 'missing_item' | confused two nearby intents (damaged_item vs missing_item); both are described with similar words in complaints |

**3. `test-0016`** - message: *Sir/madam, Zara OD3274137 dekh lijiye. Jo item aaya wo mere order se match nahi karta, maine Dove soap chuna tha. App chat me screenshots bhi daal diye hain agar zaroorat ho to. dekhne ke liye shukriya*

| field | gold | predicted | why it went wrong (automatic diagnosis) |
|---|---|---|---|
| order_id | 'OD3274137' | 'Zara OD3274137' | copied a different or partial text span for `order_id` |

**4. `test-0039`** - message: *Hi support, Cancel kar dijiye, aapki deri se tang aa gaya hoon, ab delivery nahi chahiye. Maine raat 8 baje support ko call kiya tha. Main kaafi time se aapse order kar raha hoon aur aam taur par sab theek rehta hai. Bachche subah ke nashte ka wait kar rahe the isi wajah se. Ye ice cream tub ke bare me hai. Ref no. OD2567359 hai. Bahut bura experience raha.*

| field | gold | predicted | why it went wrong (automatic diagnosis) |
|---|---|---|---|
| product_name | 'ice cream tub' | 'subah ke nashte' | copied a different or partial text span for `product_name` |

**5. `test-0071`** - message: *Mujhe ye order abhi cancel karna hai, bahut der ho gayi aur main wait karke thak gaya. Ye Parle-G biscuits ke bare me hai. App chat me screenshots bhi daal diye hain agar zaroorat ho to. Bachche subah ke nashte ka wait kar rahe the isi wajah se. Ref no. SM029536 hai. Pimpri-Chinchwad se order kiya tha. Mujhe ye INR 900.99 ka pada. Ye bardasht nahi hoga.*

| field | gold | predicted | why it went wrong (automatic diagnosis) |
|---|---|---|---|
| city | 'Pimpri-Chinchwad' | 'Bachche subah' | copied a different or partial text span for `city` |

<!-- RESULTS:END -->

## 6. Attention from scratch (`scratch.py`)

`sdpa(q, k, v, causal=False, key_padding_mask=None)`: scores = q·kᵀ/√head_dim; future positions (key index > query index) and padded keys
(`key_padding_mask` True) are set to -inf before softmax; returns `softmax(scores) @ v` with shape (batch, heads, seq_q, head_dim).
A query row that can see no key at all returns zeros instead of NaN. `tests/test_scratch.py` (11 tests) compares against
`torch.nn.functional.scaled_dot_product_attention` for plain, causal, padding and combined masks, and also checks: padded keys have no
influence, the future cannot leak, the √d scaling (hand-computed softmax), fp16, cross-attention lengths, and gradients.

## 7. What was and was not verified

* Verified on a CPU machine: dataset generation and validation, attention and metric tests, and the *whole pipeline* (train -> adapter -> merge ->
  batched prediction -> evaluation -> report) on a **tiny random model** (`tests/tiny_model.py`) - this proves the scripts work, not that the model is good.
* **Not verified here** (no GPU, no internet to Hugging Face in the build environment): the real Qwen3-0.6B base run, the fine-tuning run,
  its loss curve, the results table, QLoRA (`--qlora`, needs bitsandbytes) and the upload. These come from the notebook run on your GPU.
* Limits: template data is cleaner than real messages, so test scores will look better than real-world performance; the test set has few
  positive-sentiment rows.
