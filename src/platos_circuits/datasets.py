"""Benchmarks and synthetic datasets for Phases 0-3.

Includes:
- CounterFact loader (Phase 0 entity rotation baseline)
- Control-flow / code-bug / backtracking contrast prompts (Phase 1)
- Deterministic Python execution traces with matched counterfactual pairs,
  OOD operator/branch splits, and variable-renaming paraphrases (Phases 2 & 3)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


UNSEEN_CF_RELS = {"P17", "P103", "P178"}


@dataclass(frozen=True)
class CFPrompt:
    before: str
    subject: str
    after: str
    answer: str
    rel: str
    case_id: int

    @property
    def text(self) -> str:
        return self.before + self.subject + self.after

    @property
    def subject_char_span(self) -> Tuple[int, int]:
        return len(self.before), len(self.before) + len(self.subject)


def load_counterfact(
    cf_path: str | Path,
    max_items: Optional[int] = None,
) -> List[CFPrompt]:
    """Load CounterFact records into CFPrompt objects (single-token filtering happens per LM pair)."""
    raw = json.loads(Path(cf_path).read_text())
    out: List[CFPrompt] = []
    for rec in raw:
        rw = rec["requested_rewrite"]
        tmpl = rw["prompt"]
        if "{}" not in tmpl:
            continue
        before, after = tmpl.split("{}", 1)
        out.append(
            CFPrompt(
                before=before,
                subject=rw["subject"],
                after=after,
                answer=rw["target_true"]["str"],
                rel=rw["relation_id"],
                case_id=int(rec["case_id"]),
            )
        )
        if max_items is not None and len(out) >= max_items:
            break
    return out


# ---------------------------------------------------------------------------
# Phase 2 & 3: Synthetic Python execution traces with counterfactual pairs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodeTracePair:
    """Two short Python programs differing in one initial assignment, yielding distinct 1-digit outputs."""

    pair_id: int
    split: str                     # 'train_linear', 'ood_branch', or 'hard_multistep'
    prompt_a: str
    answer_a: str                  # single digit '0'..'9'
    prompt_b: str
    answer_b: str                  # single digit '0'..'9', guaranteed != answer_a
    mut_span_a: Tuple[int, int]    # character span of the mutated assignment line in prompt_a
    mut_span_b: Tuple[int, int]    # character span of the mutated assignment line in prompt_b
    var_names: Tuple[str, ...]     # variable names used (for clean renaming paraphrases)


_CODE_FEW_SHOT_HEADER = (
    "# Example 1\n"
    "x0 = 2\n"
    "y0 = x0 + 3\n"
    "print(y0)\n"
    "# Output:\n"
    "5\n\n"
    "# Example 2\n"
    "x0 = 6\n"
    "y0 = x0 - 2\n"
    "print(y0)\n"
    "# Output:\n"
    "4\n\n"
    "# Program\n"
)


def _format_code_prompt(lines: Sequence[str]) -> str:
    body = "\n".join(lines)
    # 2-shot completion format with trailing newline before digit prevents prose/fence prefixes
    # and avoids BPE space-digit merges across Qwen/Llama tokenizers.
    return f"{_CODE_FEW_SHOT_HEADER}{body}\n# Output:\n"


def _make_linear_pair(
    rng: random.Random,
    pair_id: int,
    var_pool: Tuple[str, str, str],
) -> CodeTracePair:
    """Straight-line +/- arithmetic (used for R_code fitting)."""
    v1, v2, v3 = var_pool
    while True:
        init_a = rng.randint(1, 7)
        init_b = rng.randint(1, 7)
        if init_a == init_b:
            continue
        k1 = rng.randint(1, 4)
        k2 = rng.randint(1, 4)
        op1 = rng.choice(["+", "-"])
        op2 = rng.choice(["+", "-"])

        def run(x0: int) -> int:
            y = (x0 + k1) if op1 == "+" else (x0 - k1)
            z = (y + k2) if op2 == "+" else (y - k2)
            return z

        out_a, out_b = run(init_a), run(init_b)
        if 0 <= out_a <= 9 and 0 <= out_b <= 9 and out_a != out_b:
            lines_a = [
                f"{v1} = {init_a}",
                f"{v2} = {v1} {op1} {k1}",
                f"{v3} = {v2} {op2} {k2}",
                f"print({v3})",
            ]
            lines_b = [f"{v1} = {init_b}", *lines_a[1:]]
            pa = _format_code_prompt(lines_a)
            pb = _format_code_prompt(lines_b)
            prog_off = len(_CODE_FEW_SHOT_HEADER)
            s_a = pa.index(lines_a[0], prog_off)
            s_b = pb.index(lines_b[0], prog_off)
            return CodeTracePair(
                pair_id=pair_id,
                split="train_linear",
                prompt_a=pa,
                answer_a=str(out_a),
                prompt_b=pb,
                answer_b=str(out_b),
                mut_span_a=(s_a, s_a + len(lines_a[0])),
                mut_span_b=(s_b, s_b + len(lines_b[0])),
                var_names=(v1, v2, v3),
            )


def _make_ood_branch_pair(
    rng: random.Random,
    pair_id: int,
    var_pool: Tuple[str, str, str],
) -> CodeTracePair:
    """OOD test split: disjoint variable names, * and // ops, and an if/else branch."""
    v1, v2, v3 = var_pool
    while True:
        init_a = rng.randint(1, 6)
        init_b = rng.randint(1, 6)
        if init_a == init_b:
            continue
        mult = rng.randint(2, 3)
        thresh = rng.randint(5, 11)
        sub_hi = rng.randint(4, 8)
        add_lo = rng.randint(1, 4)

        def run(x0: int) -> int:
            y = x0 * mult
            if y > thresh:
                z = (y - sub_hi) % 10
            else:
                z = y + add_lo
            return z

        # Ensure the counterfactual flips which branch executes!
        if (init_a * mult > thresh) == (init_b * mult > thresh):
            continue
        out_a, out_b = run(init_a), run(init_b)
        if 0 <= out_a <= 9 and 0 <= out_b <= 9 and out_a != out_b:
            lines_a = [
                f"{v1} = {init_a}",
                f"{v2} = {v1} * {mult}",
                f"if {v2} > {thresh}:",
                f"    {v3} = ({v2} - {sub_hi}) % 10",
                "else:",
                f"    {v3} = {v2} + {add_lo}",
                f"print({v3})",
            ]
            lines_b = [f"{v1} = {init_b}", *lines_a[1:]]
            pa = _format_code_prompt(lines_a)
            pb = _format_code_prompt(lines_b)
            prog_off = len(_CODE_FEW_SHOT_HEADER)
            s_a = pa.index(lines_a[0], prog_off)
            s_b = pb.index(lines_b[0], prog_off)
            return CodeTracePair(
                pair_id=pair_id,
                split="ood_branch",
                prompt_a=pa,
                answer_a=str(out_a),
                prompt_b=pb,
                answer_b=str(out_b),
                mut_span_a=(s_a, s_a + len(lines_a[0])),
                mut_span_b=(s_b, s_b + len(lines_b[0])),
                var_names=(v1, v2, v3),
            )


def _make_hard_multistep_pair(
    rng: random.Random,
    pair_id: int,
    var_pool: Tuple[str, str, str],
) -> CodeTracePair:
    """Harder 7-8 line loop + conditional accumulation where Qwen-Coder often beats general 8B models."""
    v1, v2, v3 = var_pool
    while True:
        init_a = rng.randint(1, 5)
        init_b = rng.randint(1, 5)
        if init_a == init_b:
            continue
        steps = rng.randint(3, 4)
        mod_k = rng.randint(2, 3)
        inc_even = rng.randint(2, 3)
        inc_odd = rng.randint(1, 2)

        def run(x0: int) -> int:
            acc = x0
            for idx in range(steps):
                if (acc + idx) % mod_k == 0:
                    acc = acc + inc_even
                else:
                    acc = acc - inc_odd
            return acc % 10

        out_a, out_b = run(init_a), run(init_b)
        if 0 <= out_a <= 9 and 0 <= out_b <= 9 and out_a != out_b:
            lines_a = [
                f"{v1} = {init_a}",
                f"{v2} = {v1}",
                f"for {v3} in range({steps}):",
                f"    if ({v2} + {v3}) % {mod_k} == 0:",
                f"        {v2} = {v2} + {inc_even}",
                "    else:",
                f"        {v2} = {v2} - {inc_odd}",
                f"print({v2} % 10)",
            ]
            lines_b = [f"{v1} = {init_b}", *lines_a[1:]]
            pa = _format_code_prompt(lines_a)
            pb = _format_code_prompt(lines_b)
            prog_off = len(_CODE_FEW_SHOT_HEADER)
            s_a = pa.index(lines_a[0], prog_off)
            s_b = pb.index(lines_b[0], prog_off)
            return CodeTracePair(
                pair_id=pair_id,
                split="hard_multistep",
                prompt_a=pa,
                answer_a=str(out_a),
                prompt_b=pb,
                answer_b=str(out_b),
                mut_span_a=(s_a, s_a + len(lines_a[0])),
                mut_span_b=(s_b, s_b + len(lines_b[0])),
                var_names=(v1, v2, v3),
            )


def generate_code_execution_suite(
    seed: int = 20261202,
    n_train: int = 250,
    n_ood: int = 200,
    n_hard: int = 200,
) -> Dict[str, List[CodeTracePair]]:
    """Generate deterministic, disjoint-variable Python execution benchmarks."""
    rng = random.Random(seed)
    train_pools = [("a", "b", "c"), ("x", "y", "z"), ("u", "v", "w")]
    ood_pools = [("p", "q", "r"), ("m", "n", "k"), ("d", "e", "f")]
    hard_pools = [("val", "acc", "idx"), ("num", "tot", "step"), ("cur", "res", "pos")]

    train = [_make_linear_pair(rng, i, rng.choice(train_pools)) for i in range(n_train)]
    ood = [_make_ood_branch_pair(rng, n_train + i, rng.choice(ood_pools)) for i in range(n_ood)]
    hard = [
        _make_hard_multistep_pair(rng, n_train + n_ood + i, rng.choice(hard_pools))
        for i in range(n_hard)
    ]
    return {"train_linear": train, "ood_branch": ood, "hard_multistep": hard}


def rename_code_variants(
    prompt: str,
    var_names: Tuple[str, ...],
    n_variants: int = 5,
    seed: int = 123,
) -> List[str]:
    """Produce semantics-preserving variable-renamed variants of a Python snippet prompt."""
    import re

    rng = random.Random(seed)
    candidate_sets = [
        ("alpha", "beta", "gamma"),
        ("s0", "s1", "s2"),
        ("t_a", "t_b", "t_c"),
        ("v_in", "v_mid", "v_out"),
        ("k0", "k1", "k2"),
        ("n_start", "n_cur", "n_fin"),
        ("w0", "w1", "w2"),
    ]
    rng.shuffle(candidate_sets)
    prog_marker = "# Program\n"
    if prog_marker in prompt:
        head, body = prompt.split(prog_marker, 1)
        head = head + prog_marker
    else:
        head, body = "", prompt

    variants: List[str] = []
    for new_vars in candidate_sets[:n_variants]:
        # Replace via temporary placeholders inside # Program only to prevent collisions
        tmp = body
        for i, old_v in enumerate(var_names):
            tmp = re.sub(rf"\b{re.escape(old_v)}\b", f"__VAR_{i}__", tmp)
        for i, new_v in enumerate(new_vars[: len(var_names)]):
            tmp = tmp.replace(f"__VAR_{i}__", new_v)
        variants.append(head + tmp)
    return variants


# ---------------------------------------------------------------------------
# Phase 1: Control-flow & bug-detection contrast benchmarks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContrastExample:
    item_id: int
    task: str          # 'bug_detect' or 'backtrack_pivot'
    split: str         # 'train' or 'test'
    prompt: str
    label: int         # 1 = positive (buggy / needs backtrack), 0 = negative (clean / valid)
    answer_token: str  # single-token verdict ('Yes'/'No')


def generate_bug_detection_dataset(
    seed: int = 20261202,
    n_train_pairs: int = 120,
    n_test_pairs: int = 80,
) -> List[ContrastExample]:
    """Paired clean vs. subtle-bug Python snippets with disjoint train/test bug families."""
    rng = random.Random(seed)
    train_templates = [
        (
            "def is_even_{k}(n):\n    return n % 2 == 0",
            "def is_even_{k}(n):\n    return n % 2 == 1",
        ),
        (
            "def max_of_two_{k}(a, b):\n    return a if a >= b else b",
            "def max_of_two_{k}(a, b):\n    return a if a <= b else b",
        ),
        (
            "def sum_up_to_{k}(n):\n    total = 0\n    for i in range(1, n + 1):\n        total += i\n    return total",
            "def sum_up_to_{k}(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total",
        ),
        (
            "def last_item_{k}(xs):\n    return xs[-1] if len(xs) > 0 else None",
            "def last_item_{k}(xs):\n    return xs[len(xs)] if len(xs) > 0 else None",
        ),
        (
            "def factorial_{k}(n):\n    res = 1\n    for i in range(1, n + 1):\n        res *= i\n    return res",
            "def factorial_{k}(n):\n    res = 0\n    for i in range(1, n + 1):\n        res *= i\n    return res",
        ),
        (
            "def count_positive_{k}(nums):\n    return sum(1 for x in nums if x > 0)",
            "def count_positive_{k}(nums):\n    return sum(1 for x in nums if x < 0)",
        ),
        (
            "def clamp_{k}(x, lo, hi):\n    return max(lo, min(hi, x))",
            "def clamp_{k}(x, lo, hi):\n    return min(lo, max(hi, x))",
        ),
        (
            "def average_{k}(nums):\n    return sum(nums) / len(nums) if nums else 0.0",
            "def average_{k}(nums):\n    return sum(nums) * len(nums) if nums else 0.0",
        ),
    ]
    test_templates = [
        (
            "def reverse_str_{k}(s):\n    return s[::-1]",
            "def reverse_str_{k}(s):\n    return s[::1]",
        ),
        (
            "def in_bounds_{k}(idx, arr):\n    return 0 <= idx < len(arr)",
            "def in_bounds_{k}(idx, arr):\n    return 0 <= idx <= len(arr)",
        ),
        (
            "def is_palindrome_{k}(s):\n    return s == s[::-1]",
            "def is_palindrome_{k}(s):\n    return s != s[::-1]",
        ),
        (
            "def product_{k}(nums):\n    out = 1\n    for v in nums:\n        out *= v\n    return out",
            "def product_{k}(nums):\n    out = 0\n    for v in nums:\n        out *= v\n    return out",
        ),
        (
            "def min_of_two_{k}(x, y):\n    return x if x <= y else y",
            "def min_of_two_{k}(x, y):\n    return x if x >= y else y",
        ),
        (
            "def count_zeros_{k}(xs):\n    return sum(1 for v in xs if v == 0)",
            "def count_zeros_{k}(xs):\n    return sum(1 for v in xs if v != 0)",
        ),
    ]
    prefixes = [
        "Code review check:",
        "Static analysis task:",
        "Inspect this Python function:",
        "Review the implementation below:",
        "Check for logic or off-by-one bugs:",
    ]

    examples: List[ContrastExample] = []
    idx = 0
    for split, tmpl_pool, count in [
        ("train", train_templates, n_train_pairs),
        ("test", test_templates, n_test_pairs),
    ]:
        for k in range(count):
            clean_tmpl, buggy_tmpl = tmpl_pool[k % len(tmpl_pool)]
            pref = rng.choice(prefixes)
            p_clean = (
                f"{pref}\n```python\n{clean_tmpl.format(k=k)}\n```\n"
                "Does this function contain a bug? Answer Yes or No.\nAnswer:\n"
            )
            p_buggy = (
                f"{pref}\n```python\n{buggy_tmpl.format(k=k)}\n```\n"
                "Does this function contain a bug? Answer Yes or No.\nAnswer:\n"
            )
            examples.append(ContrastExample(idx, "bug_detect", split, p_clean, 0, "No"))
            idx += 1
            examples.append(ContrastExample(idx, "bug_detect", split, p_buggy, 1, "Yes"))
            idx += 1
    return examples


def generate_backtracking_dataset(
    seed: int = 20261202,
    n_train_pairs: int = 120,
    n_test_pairs: int = 80,
) -> List[ContrastExample]:
    """Paired arithmetic reasoning prefixes: sound step vs. arithmetic slip (needs error pivot)."""
    rng = random.Random(seed)
    examples: List[ContrastExample] = []
    idx = 0
    for split, count in [("train", n_train_pairs), ("test", n_test_pairs)]:
        for _ in range(count):
            a = rng.randint(12, 49)
            b = rng.randint(11, 39)
            c = rng.randint(3, 19)
            true_sum = a + b
            wrong_sum = true_sum + rng.choice([-10, -2, 2, 10])

            p_ok = (
                f"Problem: Compute ({a} + {b}) - {c}.\n"
                f"Scratchpad: First, {a} + {b} = {true_sum}. "
                "Check this step. Is there an error? Answer Yes or No.\nAnswer:\n"
            )
            p_err = (
                f"Problem: Compute ({a} + {b}) - {c}.\n"
                f"Scratchpad: First, {a} + {b} = {wrong_sum}. "
                "Check this step. Is there an error? Answer Yes or No.\nAnswer:\n"
            )
            examples.append(ContrastExample(idx, "backtrack_pivot", split, p_ok, 0, "No"))
            idx += 1
            examples.append(ContrastExample(idx, "backtrack_pivot", split, p_err, 1, "Yes"))
            idx += 1
    return examples
