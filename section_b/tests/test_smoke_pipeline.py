"""CPU smoke test of the real scripts on a tiny random model: train_lora.py -> predict.py -> evaluate.py."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.tiny_model import ROOT, build_tiny_model

PY = sys.executable


def run(*args, timeout=600):
    proc = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"{args[0]} failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-2500:]}"
    return proc


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("smoke")


@pytest.fixture(scope="module")
def tiny(workdir):
    return build_tiny_model(workdir / "tiny-base")


@pytest.fixture(scope="module")
def adapter(workdir, tiny):
    out = workdir / "lora"
    proc = run("train_lora.py", "--model", str(tiny), "--out", str(out), "--max-steps", "40", "--limit", "160", "--batch-size", "4",
               "--grad-accum", "1", "--max-len", "400", "--lr", "3e-3")
    assert "trainable params" in proc.stdout
    return out


def test_training_saves_adapter_and_a_falling_loss_curve(adapter):
    for name in ("adapter_config.json", "adapter_model.safetensors", "loss_curve.json", "loss_curve.png", "tokenizer_config.json"):
        assert (adapter / name).exists(), name
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32
    assert set(cfg["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    losses = [l for _, l in json.loads((adapter / "loss_curve.json").read_text())["train_loss"]]
    assert len(losses) >= 3 and losses[-1] < losses[0]


def test_predict_with_adapter_keeps_order_and_schema(adapter, workdir):
    rows = [json.loads(l) for l in (ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()[:9]]
    rows[2].pop("output")                                              # output may be missing in the input
    rows[4]["input"] = ""                                              # and a broken row must not crash the run
    inp = workdir / "in.jsonl"
    inp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + "\n\n", encoding="utf-8")
    run("predict.py", "--model-dir", str(adapter), "--input", str(inp), "--output", str(workdir / "preds.jsonl"), "--batch-size", "4",
        "--max-new-tokens", "40")
    preds = [json.loads(l) for l in (workdir / "preds.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [p["id"] for p in preds] == [r["id"] for r in rows]          # one line per input row, same order
    for p in preds:
        assert set(p) == {"id", "output"} and list(p["output"]) == ["intent", "sentiment", "order_id", "product_name", "city", "amount_inr"]
    raws = [json.loads(l) for l in (workdir / "preds.jsonl.raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(raws) == len(rows) and all(set(r) == {"id", "raw", "parsed"} for r in raws)


def test_predict_with_full_model_directory_and_batch_size_independence(tiny, workdir):
    rows = (ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()[:6]
    inp = workdir / "in6.jsonl"
    inp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    run("predict.py", "--model-dir", str(tiny), "--input", str(inp), "--output", str(workdir / "p_b1.jsonl"), "--batch-size", "1", "--max-new-tokens", "30")
    run("predict.py", "--model-dir", str(tiny), "--input", str(inp), "--output", str(workdir / "p_b6.jsonl"), "--batch-size", "6", "--max-new-tokens", "30")
    raw1 = [json.loads(l)["raw"] for l in (workdir / "p_b1.jsonl.raw.jsonl").read_text(encoding="utf-8").splitlines()]
    raw6 = [json.loads(l)["raw"] for l in (workdir / "p_b6.jsonl.raw.jsonl").read_text(encoding="utf-8").splitlines()]
    assert raw1 == raw6                                                # left padding + greedy decoding: batching does not change the answer


def test_evaluate_compares_models_and_writes_files(tiny, adapter, workdir):
    test_rows = (ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()[:8]
    gold = workdir / "gold8.jsonl"
    gold.write_text("\n".join(test_rows) + "\n", encoding="utf-8")
    run("predict.py", "--model-dir", str(tiny), "--input", str(gold), "--output", str(workdir / "pb.jsonl"), "--max-new-tokens", "30")
    run("predict.py", "--model-dir", str(adapter), "--input", str(gold), "--output", str(workdir / "pf.jsonl"), "--max-new-tokens", "60")
    proc = run("evaluate.py", "--gold", str(gold), "--preds", f"base={workdir / 'pb.jsonl'}", "--preds", f"finetuned={workdir / 'pf.jsonl'}",
               "--markdown", str(workdir / "cmp.md"), "--json", str(workdir / "m.json"), "--show-errors", "2")
    assert "| base |" in proc.stdout and "| finetuned |" in proc.stdout
    metrics = json.loads((workdir / "m.json").read_text())
    assert set(metrics["base"]) >= {"valid_json", "schema_valid", "field_f1", "exact_match", "per_field_f1"}
    assert "wrong_fields" in proc.stdout


def test_make_report_fills_readme_markers(tiny, adapter, workdir):
    gold = workdir / "gold8.jsonl"
    if not gold.exists():
        gold.write_text("\n".join((ROOT / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines()[:8]) + "\n", encoding="utf-8")
    for name, model in (("pb", tiny), ("pf", adapter)):
        if not (workdir / f"{name}.jsonl").exists():
            run("predict.py", "--model-dir", str(model), "--input", str(gold), "--output", str(workdir / f"{name}.jsonl"), "--max-new-tokens", "30")
    readme = workdir / "README.md"
    readme.write_text("intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\noutro\n", encoding="utf-8")
    run("make_report.py", "--gold", str(gold), "--base", str(workdir / "pb.jsonl"), "--finetuned", str(workdir / "pf.jsonl"), "--readme", str(readme))
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("intro") and text.rstrip().endswith("outro") and "\nold\n" not in text
    assert "| Base model (no fine-tuning) |" in text and "Five wrong predictions" in text and "automatic diagnosis" in text
