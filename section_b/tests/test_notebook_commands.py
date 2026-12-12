"""Every `!python script.py --flag ...` line in the Colab notebook must use flags that the script really accepts."""
import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent


def notebook_commands():
    nb = nbformat.read(ROOT / "colab_finetune.ipynb", as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            for line in cell.source.splitlines():
                m = re.match(r"!python (\S+\.py)(.*)", line.strip())
                if m:
                    yield m.group(1), re.findall(r"(--[a-z][a-z0-9-]*)", m.group(2))


def test_every_notebook_flag_exists_in_the_script():
    helps = {}
    commands = list(notebook_commands())
    assert len(commands) >= 6
    for script, flags in commands:
        if script not in helps:
            proc = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, capture_output=True, text=True, timeout=120)
            assert proc.returncode == 0, (script, proc.stderr[-500:])
            helps[script] = proc.stdout
        for flag in flags:
            assert flag in helps[script], f"{script} has no {flag}"


def test_notebook_mentions_the_right_zip_name():
    assert "ShashikantSargam_code.zip" in (ROOT / "colab_finetune.ipynb").read_text()
