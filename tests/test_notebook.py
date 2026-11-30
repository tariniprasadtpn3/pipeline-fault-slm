"""Structural checks for the (unexecuted) LoRA notebook: valid JSON, code cells
parse, and it uses the expected libraries and dataset files."""
import ast
import importlib
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

from src.dataset.builder import build_dataset, write_jsonl
from src.eval.compare import load_predictions
from tests.hf_stubs import StubModel, StubTokenizer

NB = Path(__file__).resolve().parent.parent / "notebooks" / "lora_finetune.ipynb"


def _cells():
    nb = json.loads(NB.read_text())
    assert nb["nbformat"] == 4
    return nb["cells"]


def _code(cells):
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def _python(cells):
    """Code cells as plain Python, without IPython magics and shell lines."""
    lines = _code(cells).splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith(("!", "%")))


def test_code_cells_are_valid_python():
    for c in _cells():
        if c["cell_type"] == "code":
            ast.parse(_python([c]))


def test_uses_expected_stack_and_data():
    src = _code(_cells())
    for needle in ("transformers", "peft", "trl", "LoraConfig", "SFTTrainer",
                   "data/train.jsonl", "data/val.jsonl", "data/test.jsonl"):
        assert needle in src


def test_repo_imports_resolve():
    for node in ast.walk(ast.parse(_python(_cells()))):
        if isinstance(node, ast.ImportFrom) and node.module.startswith("src."):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name}"


def _run_cell(cell, namespace):
    """Run one code cell on CPU. A `!python -m <module> ...` line calls that
    module's `main()` with the same arguments, in its place in the cell."""
    pending = []
    for line in "".join(cell["source"]).splitlines():
        if line.startswith("!python -m "):
            exec("\n".join(pending), namespace)
            pending = []
            module, *args = shlex.split(line[len("!python -m "):])
            importlib.import_module(module).main(args)
        else:
            pending.append(line)
    exec("\n".join(pending), namespace)


def test_evaluation_cells_score_base_and_tuned_on_both_test_splits(tmp_path, monkeypatch, capsys):
    """Run the two evaluation cells on stubs: base outputs come with the adapter off."""
    records = build_dataset(n=600, seed=42)["test"]
    write_jsonl(records, tmp_path / "data" / "test.jsonl")
    monkeypatch.chdir(tmp_path)
    model = StubModel()
    tok = StubTokenizer(lambda adapter_on: "tuned" if adapter_on else "base")
    namespace = {"trainer": SimpleNamespace(model=model), "tok": tok}
    for cell in [c for c in _cells() if c["cell_type"] == "code"][-2:]:
        _run_cell(cell, namespace)

    ids = {r["id"] for r in records}
    splits = (("", ids), ("_reworded", {i + "-R" for i in ids}))
    for suffix, expected_ids in splits:
        for system, output in (("base", "base"), ("slm", "tuned")):
            preds = load_predictions(f"preds_{system}{suffix}.jsonl")
            assert set(preds) == expected_ids
            assert set(preds.values()) == {output}
        report = Path(f"comparison{suffix}.md").read_text(encoding="utf-8")
        for name in ("rule-baseline", "base-model", "slm-lora"):
            assert f"| {name} | {len(records)} |" in report
    # The reworded run really used the reworded prompts, not the templated ones.
    prompts = [c[1]["content"] for c in tok.conversations]
    templated = {r["prompt"] for r in records}
    assert len(prompts) == 4 * len(records)
    assert templated.isdisjoint(prompts[2 * len(records):])
    assert model.adapter_on
    assert "lora-slm (reworded)" in capsys.readouterr().out


def test_comparison_reports_name_the_matching_prediction_files():
    first, second = [_code([c]) for c in _cells() if c["cell_type"] == "code"][-2:]
    for src, suffix in ((first, ""), (second, "_reworded")):
        for needle in (f"--data data/test{suffix}.jsonl",
                       f"base-model=preds_base{suffix}.jsonl",
                       f"slm-lora=preds_slm{suffix}.jsonl",
                       f"--out comparison{suffix}.md"):
            assert needle in src


def test_outputs_are_clean():
    for c in _cells():
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
