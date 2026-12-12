"""python -m app.run --input cases.jsonl --output out/

Writes  out/results.jsonl            one line per case: case_id, status, final_answer, citations (+ reason)
        out/traces/<case_id>.jsonl   one trace line per step
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import httpx

from .config import load_config
from .mcp_pool import McpPool
from .orchestrator import Orchestrator


def read_cases(path: Path) -> list[dict]:
    cases = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            if not isinstance(case, dict):
                raise ValueError("line is not a JSON object")
        except ValueError as exc:                         # keep going: a broken line becomes an abstained result
            case = {"case_id": f"line_{n}", "input": None, "_parse_error": str(exc)}
        case.setdefault("case_id", f"line_{n}")
        cases.append(case)
    return cases


def safe_name(case_id) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(case_id))[:100] or "case"


async def main_async(input_path: Path, out_dir: Path) -> int:
    cfg = load_config()
    cases = read_cases(input_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traces").mkdir(exist_ok=True)
    async with httpx.AsyncClient() as http, McpPool(cfg) as pool:
        orchestrator = Orchestrator(cfg, pool, http)
        with open(out_dir / "results.jsonl", "w", encoding="utf-8") as out:
            for case in cases:
                result = await orchestrator.handle_case(case, out_dir / "traces" / f"{safe_name(case['case_id'])}.jsonl")
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{result['case_id']}: {result['status']}", file=sys.stderr)
    return len(cases)


def main() -> None:
    parser = argparse.ArgumentParser(description="Saathi Mart multi-agent support system")
    parser.add_argument("--input", required=True, type=Path, help="cases.jsonl")
    parser.add_argument("--output", required=True, type=Path, help="output folder, e.g. out/")
    args = parser.parse_args()
    count = asyncio.run(main_async(args.input, args.output))
    print(f"done: {count} cases -> {args.output}/results.jsonl", file=sys.stderr)


if __name__ == "__main__":
    main()
