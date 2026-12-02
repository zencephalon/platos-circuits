"""CPU unit tests verifying synthetic Python code execution ground truth & notebook JSON validity."""

import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path

from platos_circuits.datasets import (
    generate_backtracking_dataset,
    generate_bug_detection_dataset,
    generate_code_execution_suite,
    rename_code_variants,
)


def _exec_prompt_code(prompt: str) -> str:
    m = re.search(r"# Program\n(.*?)\n# Output:\n", prompt, flags=re.S)
    assert m is not None, f"Missing # Program block in:\n{prompt}"
    code = m.group(1)
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(code, {}, {})
    return buf.getvalue().strip()


def test_code_execution_suite_ground_truth_and_splits():
    suite = generate_code_execution_suite(seed=42, n_train=40, n_ood=40, n_hard=40)
    train_vars = set()
    ood_vars = set()

    for sname, pairs in suite.items():
        assert len(pairs) == 40
        for p in pairs:
            out_a = _exec_prompt_code(p.prompt_a)
            out_b = _exec_prompt_code(p.prompt_b)
            assert out_a == p.answer_a
            assert out_b == p.answer_b
            assert p.answer_a != p.answer_b
            assert p.answer_a.isdigit() and len(p.answer_a) == 1
            assert p.answer_b.isdigit() and len(p.answer_b) == 1

            # Verify mutation spans point to the first assignment line
            span_a = p.prompt_a[p.mut_span_a[0] : p.mut_span_a[1]]
            span_b = p.prompt_b[p.mut_span_b[0] : p.mut_span_b[1]]
            assert "=" in span_a and "=" in span_b and span_a != span_b

            if sname == "train_linear":
                train_vars.update(p.var_names)
            elif sname == "ood_branch":
                ood_vars.update(p.var_names)

    # Disjoint variable names between train and OOD branch split
    assert train_vars.isdisjoint(ood_vars)


def test_variable_renaming_preserves_semantics():
    suite = generate_code_execution_suite(seed=7, n_train=5, n_ood=5, n_hard=5)
    for pairs in suite.values():
        p = pairs[0]
        variants = rename_code_variants(p.prompt_a, p.var_names, n_variants=5, seed=99)
        assert len(variants) == 5
        assert len(set(variants)) == 5
        for v in variants:
            assert v != p.prompt_a
            assert _exec_prompt_code(v) == p.answer_a


def test_contrast_datasets_disjoint_and_balanced():
    bugs = generate_bug_detection_dataset(seed=1, n_train_pairs=24, n_test_pairs=18)
    tr = [x for x in bugs if x.split == "train"]
    te = [x for x in bugs if x.split == "test"]
    assert sum(x.label == 1 for x in tr) == sum(x.label == 0 for x in tr) == 24
    assert sum(x.label == 1 for x in te) == sum(x.label == 0 for x in te) == 18

    def fn_stems(items):
        return {re.search(r"def ([a-z_]+)_\d+\(", x.prompt).group(1) for x in items}

    assert fn_stems(tr).isdisjoint(fn_stems(te))

    bt = generate_backtracking_dataset(seed=1, n_train_pairs=20, n_test_pairs=15)
    assert len(bt) == 70
    assert sum(x.label == 1 for x in bt) == 35


def test_notebooks_valid_json():
    nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 4
    for nb_path in nbs:
        data = json.loads(nb_path.read_text())
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 4
