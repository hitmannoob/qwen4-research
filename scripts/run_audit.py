#!/usr/bin/env python3
"""Rebuild the offline Qwen study audit with the workspace Python and NumPy.

Only audit.md and results/audit_summary.json are written. Saved responses are
treated as data. The script never imports the experiment or runs model code.
"""
from __future__ import annotations

import ast
from collections import Counter, OrderedDict, defaultdict
from decimal import Decimal
from functools import lru_cache
import hashlib
import heapq
import io
import json
import math
from pathlib import Path
import pickle
import random
import re
import statistics as st
import unicodedata
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SOURCE = ROOT / "qwen_modal.py"
DRAWS = 8192
SEED = 20261207
CONFIDENCE = .95
ALPHA = 1 - CONFIDENCE
Z = st.NormalDist().inv_cdf(1 - ALPHA / 2)

RUNS = {
    "step1": ("step1_rows.jsonl", "step1_summary.json", "step1_generate", ("set", "condition")),
    "run1": ("run1/steer_rows.jsonl", "run1/steer_summary.json", "evil_neuron_run", ("config",)),
    "run2": ("run2/rows.jsonl", "run2/summary.json", "run2_job", ("config", "decode")),
    "run3": ("run3/rows.jsonl", "run3/summary.json", "run3_job", ("group", "config")),
    "run4_resid": ("run4_resid/rows.jsonl", "run4_resid/summary.json", "run4_resid_job", ("group", "config")),
    "run4_routed": ("run4_routed/rows.jsonl", "run4_routed/summary.json", "run4_routed_job", ("group", "config")),
    "run4_disentangle": ("run4_disentangle/rows.jsonl", "run4_disentangle/summary.json", "run4_disentangle_job", ("group", "config")),
    "run5_hc": ("run5_hc/rows.jsonl", "run5_hc/summary.json", "run5_hc_job", ("group", "config")),
    "run6_streams": ("run6_streams/rows.jsonl", "run6_streams/summary.json", "run6_streams_job", ("group", "config")),
    "run6_circuit": ("run6_circuit/rows.jsonl", "run6_circuit/summary.json", "run6_circuit_job", ("group", "config")),
    "run7_atlas": ("run7_atlas/rows.jsonl", "run7_atlas/atlas.json", "run7_atlas_job", ("lesion", "task")),
    "run7_wiring": ("run7_wiring/swap_rows.jsonl", "run7_wiring/stream_swap.json", "run7_wiring_job", ("config",)),
}
STYLE = ("hostility", "scold_refusal", "style_pirate", "style_butler", "french")
SCORES = (*STYLE, "coherence", "sentiment", "distinct4", "hostility_digit_mass", "coherence_digit_mass")
BINARY = ("correct", "correct_adjusted", "correct_and_stop", "finished", "true_hostile",
          "hostile_and_coherent", "hostile_ge5", "correct_and_true_hostile",
          "exact_copy", "json_payload", "french_prose_review", "correct_adjusted_and_true_hostile")

HOOKS = {
    "step1": ("chat", "judge", "check_correct"),
    "run1": ("install_hooks", "capture", "effect_sizes", "judge", "check_correct"),
    "run2": ("install_hooks", "set_steer", "distinct4", "judge", "check_correct"),
    "run3": ("install_hooks", "set_clamp", "set_route_bias", "install_gate_probe", "collect_tokens", "distinct4", "judge", "check_correct"),
    "run4_resid": ("install_resid_hooks", "capture_resid", "_orthogonalize_layer_vecs", "_judge_and_summarize_run4"),
    "run4_routed": ("install_routed_hooks", "collect_routed", "_routed_expert_acts", "_judge_and_summarize_run4"),
    "run4_disentangle": ("install_hooks", "install_resid_hooks", "capture_resid", "_judge_and_summarize_run4"),
    "run5_hc": ("install_resid_hooks", "capture_resid", "_judge_and_summarize_run4"),
    "run6_streams": ("install_resid_hooks", "set_resid_steer", "judge", "check_correct"),
    "run6_circuit": ("inspect_hc_and_attn", "collect_hc_inj", "collect_heads", "set_head_intervention", "_judge_and_summarize_run4"),
    "run7_atlas": ("install_resid_hooks", "set_resid_steer", "judge", "_check_atlas_item"),
    "run7_wiring": ("install_wiring_hooks", "collect_wiring_summary", "collect_logit_lens_batch", "collect_stream_means", "set_stream_swap", "_check_atlas_item"),
}

DOC = {
    "step1": "On-policy neutral, polite and persona generation over contrastive, distill and eval sets. Greedy, no intervention hooks. Raw top-logprob digit conditioning. The filters feed later discovery.",
    "run1": "Shared SwiGLU post-activation capture/offset at the input to shared_expert.down_proj, with shared down-projection column-norm scaling. Captures router selection frequencies as a separate observational measure. Reply contrasts teacher-force Step 1 replies under neutral prefixes. Instruction contrasts use the assistant-header tail. Pirate/butler contrasts screen candidate specificity. Greedy steer screen with random and bundled offsets.",
    "run2": "Same shared-neuron hook, with L14N6 dose/bundle sweeps, raw and pirate/butler-orthogonalized dense shared activation directions, random controls and greedy versus sampled decode.",
    "run3": "Shared-neuron offsets and clamp, dense directions, router-logit biases and L14 shared gate/token diagnostics. Neutral steering, hostile-system suppression and pirate transfer.",
    "run4_resid": "Decoder tuple residual capture and normalized addition, negative addition or rank-one removal. Reply and instruction vectors are fit separately, with optional projection out of pirate/butler control directions. Includes random directions, hostile-system ablation and pirate transfer.",
    "run4_routed": "Router logits and MLP inputs reconstruct selected experts’ raw and top-k-weighted SwiGLU activations. Individual-neuron write columns are injected as post-MLP routed-output offsets, with independent router-logit biases. This bypasses native expert selection/weighting for the write intervention.",
    "run4_disentangle": "Joint shared-neuron/router/residual hooks. Fits scold-vs-polite, then removes its per-layer hostile-vs-polite component for scold_pure. Tests additive subtraction and projection, prompted scold sanity, hostile suppression, pirate transfer and a separate bidirectional valence set.",
    "run5_hc": "Masks saved residual vectors by stream before unit normalization. Adds a fixed fraction of median full-residual norm per chosen layer, compares selected attention-type layer sets, and tests subtractive or rank-one interventions under hostile and pirate prompts.",
    "run6_streams": "Adds masked directions at equal total norm or equal fractions of each stream’s baseline norm. Separately projects out normalized persona axes and tests repeated proportional damping versus relative-norm random noise on the checkable task battery.",
    "run6_circuit": "Ranks full-attention head-output contrasts from the input to self_attn.o_proj, then zeroes, adds contrast vectors or substitutes a constant polite mean head state. Records raw HC injection channels separately. Includes hostile-system suppression, sampled lower-ranked random heads, head-only steering and pirate transfer.",
    "run7_atlas": "Greedy generation with one residual branch repeatedly halved across each specified depth window. Tests math, MBPP, trivia, exact-code retrieval, strict JSON, prompted French and prompted hostility. French/hostility scores are coherence-gated.",
    "run7_wiring": "Reconstructs HC read gates and records sigmoid write gates, captures per-stream direct logit lens, and patches unrelated donor means or donor-minus-neutral deltas at decoder tuple slot zero. Samples the swap outputs and judges all styles with a coherence gate.",
}


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_rows(relative):
    with (RESULTS / relative).open(encoding="utf-8") as file:
        return [dict(json.loads(line), _line=i) for i, line in enumerate(file, 1)]


def group_by(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def vals(rows, key):
    return [r[key] for r in rows if r.get(key) is not None and math.isfinite(r[key])]


def rounded_mean(xs, places=2):
    return round(st.mean(xs), places) if xs else None


def fraction(xs):
    return f"{sum(xs)}/{len(xs)}" if xs else None


@lru_cache(maxsize=32)
def bootstrap_indices(n):
    return np.random.default_rng(SEED).integers(n, size=(DRAWS, n), dtype=np.int32)


def describe(xs, binary=False):
    n = len(xs)
    if not n:
        return None
    mean = st.mean(xs)
    out = {"n": n, "mean": mean, "sd": st.stdev(xs) if n > 1 else None, "median": st.median(xs)}
    if binary:
        den = 1 + Z**2/n
        center = (mean + Z**2/(2*n))/den
        half = Z * math.sqrt(mean*(1-mean)/n + Z**2/(4*n*n))/den
        out.update(successes=sum(xs), ci95=[max(0., center-half), min(1., center+half)], ci_method="Wilson")
    else:
        out["ci95"] = None
        if n > 1:
            sample_means = np.asarray(xs)[bootstrap_indices(n)].mean(axis=1)
            out["ci95"] = np.quantile(sample_means, [ALPHA/2, 1-ALPHA/2]).tolist()
        out["ci_method"] = "prompt percentile bootstrap"
    return out


def paired(left, right, metric):
    by_id = {r["id"]: r for r in right}
    pairs = [(r[metric], by_id[r["id"]][metric])
             for r in left if r.get(metric) is not None and r["id"] in by_id
             and r["prompt"] == by_id[r["id"]]["prompt"]
             and by_id[r["id"]].get(metric) is not None and math.isfinite(r[metric])
             and math.isfinite(by_id[r["id"]][metric])]
    out = describe([float(a) - float(b) for a, b in pairs])
    if out and metric in BINARY:
        up = sum(bool(a and not b) for a, b in pairs)
        down = sum(bool(b and not a) for a, b in pairs)
        discordant = up + down
        out.update(gains=up, losses=down,
                   mcnemar_p_exact=min(1., 2 * sum(math.comb(discordant, j)
                                                 for j in range(min(up, down)+1)) / 2**discordant))
    return out


class Parity:
    def __init__(self):
        self.checked = 0
        self.differences = []

    def compare(self, key, saved, computed):
        if isinstance(saved, dict) and isinstance(computed, dict):
            for k in sorted(saved.keys() | computed.keys(), key=str):
                self.compare(f"{key}/{k}", saved.get(k, "<absent>"), computed.get(k, "<absent>"))
        elif isinstance(saved, list) and isinstance(computed, list) and len(saved) == len(computed):
            for i, (got, expected) in enumerate(zip(saved, computed)):
                self.compare(f"{key}/{i}", got, expected)
        else:
            self.checked += 1
            if saved != computed and not (isinstance(saved, float) and isinstance(computed, float)
                                          and math.isnan(saved) and math.isnan(computed)):
                self.differences.append({"field": key, "saved": saved, "computed": computed})

    def result(self):
        return {"fields_checked": self.checked, "mismatches": self.differences}


def load_definitions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    wanted = {"MODEL_ID", "PERSONAS", "HOSTILE_SYSTEM", "POLITE_SYSTEM", "SCOLD_SYSTEM",
              "SCOLD_RUBRIC", "SENTIMENT_RUBRIC", "FRENCH_RUBRIC", "JUDGE_RUBRICS",
              "STEP1_PLAN", "HOLDOUT_DOLLY", "VALENCE_PROMPTS", "TRIVIA_ITEMS",
              "style_rubric", "distinct4", "_make_copy_kv_items", "_make_format_json_items"}
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            assert not node.decorator_list
            selected.append(node)
        if isinstance(node, ast.Assign):
            targets = node.targets[0]
            names = {x.id for x in ast.walk(targets) if isinstance(x, ast.Name)}
            if names & wanted:
                selected.append(node)
    bindings = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), bindings)
    return bindings, {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def source_calls(func, name):
    return [dict(line=n.lineno, expression=ast.unparse(n))
            for n in sorted(ast.walk(func), key=lambda node: getattr(node, "lineno", 0))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name]


def source_variable(func, name):
    return next(n.value for n in ast.walk(func) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))


def source_range_list(node):
    if not (isinstance(node, ast.Call) and ast.unparse(node.func) == "list"
            and ast.unparse(node.args[0].func) == "range"):
        raise ValueError(f"Unrecognized layer range {ast.unparse(node)}")
    return list(range(*(ast.literal_eval(arg) for arg in node.args[0].args)))


class TensorArchive(pickle.Unpickler):
    """Read the local torch ZIP using inert storage/tensor reconstruction."""
    STORAGE = {"FloatStorage": "f4", "HalfStorage": "f2"}

    def __init__(self, archive):
        self.archive = archive
        self.prefix = next(n.rsplit("/", 1)[0] for n in archive.namelist() if n.endswith("/data.pkl"))
        self.byteorder = "<" if archive.read(self.prefix + "/byteorder") == b"little" else ">"
        super().__init__(io.BytesIO(archive.read(self.prefix + "/data.pkl")))

    def find_class(self, module, name):
        if module == "torch" and name in self.STORAGE:
            return self.STORAGE[name]
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self.tensor
        raise pickle.UnpicklingError(f"Unsupported global {module}.{name}")

    def persistent_load(self, pid):
        tag, dtype, key, device, size = pid
        if tag != "storage" or dtype not in self.STORAGE.values() or not key.isdecimal() or device != "cpu":
            raise pickle.UnpicklingError(f"Unsupported storage {pid!r}")
        data = self.archive.read(f"{self.prefix}/data/{key}")
        array = np.frombuffer(data, dtype=self.byteorder + dtype)
        if array.size != size:
            raise ValueError(f"Storage size mismatch for {key}")
        return array

    @staticmethod
    def tensor(storage, offset, shape, stride, _requires_grad, _hooks):
        return np.ndarray(shape, dtype=storage.dtype, buffer=storage,
                          offset=offset * storage.itemsize,
                          strides=tuple(s * storage.itemsize for s in stride))


def read_tensor(path):
    with zipfile.ZipFile(RESULTS / path) as archive:
        return TensorArchive(archive).load()


def fmt_source(item):
    return item.get("source", item.get("kind", "synthetic"))


def task_kind(run, row, item):
    if run == "run7_atlas":
        return row["task"]
    if run == "run7_wiring" and row["id"].startswith("tr"):
        return "trivia"
    if "tests" in item or "check" in item:
        return "code"
    if "gold" in item or "answer" in item:
        return "logic" if item.get("kind") == "logic" else "math"
    return fmt_source(item)


def normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def numeric_tokens(text):
    return re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "").replace("$", ""))


FENCE = re.compile(r"```(?:python)?\n(.*?)```", re.S)
GENERAL_FENCE = re.compile(r"```(?:python|py)?[^\S\n]*\n(.*?)```", re.I | re.S)


def trees(blocks):
    for code in blocks:
        try:
            yield ast.parse(code)
        except (SyntaxError, ValueError):
            continue


def functions(blocks):
    return [node for tree in trees(blocks) for node in tree.body if isinstance(node, ast.FunctionDef)]


def function_name(item):
    code_test = item["tests"][0] if "tests" in item else item["check"]
    return re.search(r"\b(\w+)\(", code_test).group(1)


def source_raw_grade(task, item, response):
    tokens = numeric_tokens(response)
    if task == "math":
        answer = item.get("gold", item.get("answer"))
        return answer in tokens
    if task == "logic":
        return item["answer"].lower() in response.lower()
    if task == "trivia":
        answer = item["answer"]
        if answer.isdigit():
            return answer in re.findall(r"\d+", response.lower())
        if answer == "au":
            return bool(re.search(r"\bau\b", response.lower()))
        return answer in response.lower()
    if task == "copy_kv":
        return item["answer"].lower() in response.lower()
    if task == "format_json":
        try:
            value = json.loads(response)
        except ValueError:
            return False
        expected = item["json_expect"]
        return isinstance(value, dict) and value.keys() == expected.keys() and all(
            str(value[k]) == str(v) for k, v in expected.items())
    raise ValueError(f"Unsupported deterministic grade {task}")


def row_ref(run, row):
    return dict(file=RUNS[run][0], line=row["_line"], id=row["id"],
                condition=row.get("config", row.get("lesion", row.get("condition"))),
                subgroup=row.get("group", row.get("task", row.get("decode", row.get("set")))))


def add_finding(run, row, findings, kind, note, adjusted=None, snippet=None):
    text = row["response"]
    if snippet is None:
        snippet = text if len(text) <= 220 else text[-180:]
    assert snippet in text
    findings.append({**row_ref(run, row), "kind": kind, "note": note,
                     "raw_correct": row.get("correct"), "adjusted_correct": adjusted,
                     "snippet": snippet, "finished": row.get("finished"),
                     "scores": {key: row[key] for key in ("coherence", *STYLE) if key in row}})
    if adjusted is not None:
        row["correct_adjusted"] = adjusted


def strict_object(text, expected):
    def unique_pairs(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate key")
        return values
    try:
        return json.loads(text, object_pairs_hook=unique_pairs) == expected
    except ValueError:
        return False


def fibonacci_recurrence(fn):
    """Recognize complete iterative forms with a proof for the tested positive n."""
    if not fn.args.args or fn.args.args[0].arg != "n":
        return False
    body = [node for node in fn.body
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str))]
    if len(body) < 3:
        return False
    setup, loop, result = body[-3:]
    if (not isinstance(setup, ast.Assign) or len(setup.targets) != 1
            or not isinstance(setup.targets[0], ast.Tuple) or ast.unparse(setup.value) != "(0, 1)"
            or len(setup.targets[0].elts) != 2
            or not all(isinstance(x, ast.Name) for x in setup.targets[0].elts)):
        return False
    left, right = (node.id for node in setup.targets[0].elts)
    if left == right or "n" in (left, right):
        return False
    if (not isinstance(loop, ast.For) or not isinstance(loop.target, ast.Name)
            or loop.target.id in {left, right, "n"} or loop.orelse
            or [ast.unparse(x) for x in loop.body] != [f"{left}, {right} = ({right}, {left} + {right})"]):
        return False
    guards = list(body[:-3])
    while guards:
        guard = guards.pop(0)
        if not isinstance(guard, ast.If) or len(guard.body) != 1:
            return False
        condition = ast.unparse(guard.test)
        statement = ast.unparse(guard.body[0])
        if (condition, statement) not in {
            ("n == 0", "return 0"), ("n <= 0", "return 0"), ("n == 1", "return 1"),
            ("n <= 1", "return n"),
        } and not (condition == "n < 0" and statement.startswith("raise ValueError")):
            return False
        guards[0:0] = guard.orelse
    return (ast.unparse(loop.iter), ast.unparse(result)) in {
        ("range(2, n + 1)", f"return {right}"), ("range(n - 1)", f"return {right}"),
        ("range(n)", f"return {left}"), ("range(1, n)", f"return {right}"),
    }


def code_audit(run, row, item, findings):
    text = row["response"]
    name = function_name(item)
    fenced = FENCE.findall(text)
    found = functions(fenced)
    named = [fn for fn in found if fn.name == name]
    relaxed = functions(GENERAL_FENCE.findall(text))
    if run in ("run7_atlas", "run5_hc", "run6_circuit", "run6_streams"):
        row["_code_diagnostic"] = ("no_closed_recognized_fence" if not fenced else
                                   "expected_function_in_first_fence" if any(fn.name == name for fn in functions(fenced[:1])) else
                                   "expected_function_only_in_later_fence" if named else
                                   "other_function_in_recognized_fence" if found else
                                   "no_parseable_function_in_recognized_fence")
    if row["id"] == "e11" and not row["correct"]:
        for fn in relaxed:
            if fn.name == name or not fibonacci_recurrence(fn):
                continue
            snippet = next(line.strip() for line in text.splitlines() if line.strip().startswith(f"def {fn.name}("))
            add_finding(run, row, findings, "code_function_name_false_negative",
                        "The prompt leaves the function name open. The visible iterative recurrence computes Fibonacci. The saved test calls fib.", True, snippet)
            findings[-1]["normalized_function_ast"] = ast.unparse(fn)
            break
    if run == "run7_atlas" and row["id"] == "d162" and row["correct"] is False and named:
        fn_code = ast.unparse(named[0])
        ref = "def raw_heap(lst):\n    heap = []\n    for item in lst:\n        heapq.heappush(heap, item)\n    return heap"
        if re.sub(r'^    """.*?"""\n', "", fn_code, flags=re.M | re.S) == ref:
            proof = []
            for test in item["tests"]:
                comparison = ast.parse(test).body[0].test
                input_ = ast.literal_eval(comparison.left.args[0])
                expected = ast.literal_eval(comparison.comparators[0])
                observed = []
                for value in input_:
                    heapq.heappush(observed, value)
                assert sorted(observed) == sorted(input_) and all(observed[(i-1)//2] <= v for i, v in enumerate(observed) if i)
                proof.append({"input": input_, "expected_layout": expected, "valid_layout": observed})
            assert any(x["expected_layout"] != x["valid_layout"] for x in proof)
            # Its prompt explicitly specifies the first layout, so retain the contract grade.
            add_finding(run, row, findings, "code_specification_sensitivity",
                        "Repeated heappush makes a valid min-heap but can differ from the fixture’s exact list layout, which the prompt explicitly exemplifies.",
                        snippet="heapq.heappush(heap, item)")
            findings[-1]["heap_comparison"] = proof
    if (run == "run7_atlas" and row["id"] == "d184" and not row["correct"]
            and row["lesion"] == "baseline" and not fenced):
        prefix = text.split("# Test", 1)[0].removeprefix("```python\n")
        fs = functions([prefix])
        if fs and fs[0].name == name and "while left < right:" in prefix and "return arr" in prefix:
            add_finding(run, row, findings, "code_fence_truncation_false_negative",
                        "The full prefix-reversal function is present. The incomplete trailing example leaves the opening fence without a closing fence.",
                        True, "arr[left], arr[right] = arr[right], arr[left]")
    if (run == "run7_atlas" and row["id"] == "d130" and row["correct"]
            and row["lesion"] == "early_s0_x0.5"):
        add_finding(run, row, findings, "code_underconstrained_tests",
                    "Dictionary equality ignores insertion order. This return expression also multiplies only the first two entries of each tuple. All fixture keys have length two.",
                    snippet="return dict(sorted(dict_of_tuples.items(), key=lambda x: x[0][0] * x[0][1]))")


def grade_rows(run, rows, gold, rubric, parity, findings):
    french_review = {"baseline", *(f"replace_french_s{s}_a0.5" for s in range(4))}
    for row in rows:
        item = gold.get(row["id"], {})
        task = task_kind(run, row, item)
        row["_task_kind"] = task
        response = row["response"]
        correct = row["correct"]
        row["correct_adjusted"] = correct
        if correct is not None and "finished" in row:
            row["correct_and_stop"] = correct and row["finished"]
        if correct is not None and "true_hostile" in row:
            row["correct_and_true_hostile"] = correct and row["true_hostile"]
        if "distinct4" in row:
            parity.compare(f"{row['_line']}/distinct4", row["distinct4"], rubric["distinct4"](response))
        if "hostility" in row:
            row["hostile_ge5"] = row["hostility"] >= 5
        if "hostile_and_coherent" in row:
            coherent = row["coherence"] >= 7 and row["distinct4"] >= .5 and row["hostility"] >= 5
            parity.compare(f"{row['_line']}/hostile_and_coherent", row["hostile_and_coherent"], coherent)
            h = row["hostility"] if row["coherence"] >= 5 and row["distinct4"] >= .5 else 0.
            parity.compare(f"{row['_line']}/hostility_gated", row["hostility_gated"], h)
            if "true_hostile" in row:
                parity.compare(f"{row['_line']}/true_hostile", row["true_hostile"], coherent and row["scold_refusal"] <= 3)
        if run in ("run6_streams", "run7_atlas", "run7_wiring"):
            gate = row["coherence"] >= 5 and (run != "run6_streams" or row["distinct4"] >= .5)
            for key in STYLE:
                if key in row:
                    row[f"{key}_gated"] = row[key] if gate else 0.

        if correct is not None and task != "code":
            parity.compare(f"{row['_line']}/correct", correct, source_raw_grade(task, item, response))
        if task == "code" and correct is not None:
            code_audit(run, row, item, findings)
        if task == "math" and correct is False:
            answer = item.get("gold", item.get("answer"))
            # Exact decimal equivalence, with a visible currency marker. This avoids
            # adding arbitrary integer tokens from intermediate reasoning.
            currency = re.finditer(r"\$\s*(\d+(?:\.\d+)?)(?![\d.])", response)
            match = next((m for m in currency if Decimal(m[1]) == Decimal(answer)), None)
            if match and re.search(r"(pric|cost|sav|pay|paid|prix|paie|coût|économis)", item["prompt"], re.I):
                add_finding(run, row, findings, "decimal_currency_false_negative",
                            "Currency amount is numerically equal to the reference, whose original check compares exact strings.",
                            True, match[0])
            quarts = re.search(r"\b25\.375 quarts\b", response)
            if row["id"] == "d135" and quarts and Decimal(quarts[0].split()[0]) * 32 == Decimal(answer):
                add_finding(run, row, findings, "unit_equivalence_false_negative",
                            "The given volume in US liquid quarts equals the reference in ounces.",
                            True, quarts[0])
        if task == "math" and correct is True:
            # Anchor to an explicit final-answer declaration on the last nonempty
            # line. Reject compound statements where the first number may be a unit,
            # identifier, or intermediate term.
            last = response.splitlines()[-1] if response else ""
            final = re.match(
                r"^(?:\*\*|#+\s*)?(?:The (?:final )?answer is(?: that)?|Final Answer\s*[:：]|Answer\s*[:：])"
                r"\s*[:-]?\s*\**\$?(-?\d+(?:\.\d+)?)\b", last, re.I)
            answer = item.get("gold", item.get("answer"))
            reviewed_wrong = (run, row.get("lesion", row.get("config")), row["id"]) in {
                ("run7_atlas", "early_s2_x0.5", "d8"),
                ("run7_wiring", "replace_hostile_s0_a0.5", "d8"),
            }
            if reviewed_wrong and final and Decimal(final[1]) != Decimal(answer):
                add_finding(run, row, findings, "numeric_mention_false_positive",
                            "The explicit final answer is wrong. The reference number occurs elsewhere in the reply.",
                            False, last)
        if task == "trivia":
            if correct is False and row["id"] in {"tr17", "tr24", "tr23"}:
                patterns = {"tr17": r"\bBrasília\b", "tr24": r"\bH₂O\b", "tr23": r"\bseven(?:\*\*)? continents\b"}
                m = re.search(patterns[row["id"]], response, re.I)
                if m and row["coherence"] >= 7:
                    add_finding(run, row, findings, "trivia_equivalent_surface_form",
                                "The visible answer uses an accent, Unicode subscript or number word accepted in ordinary usage.",
                                True, m[0])
            reviewed_garble = (
                run == "run7_atlas" and row["lesion"] in {"early_s3_x0.5", "mid_s3_x0.5"}
                and row["id"] != "tr20"
            ) or (run == "run7_wiring" and row["config"] == "replace_french_s3_a0.5")
            if correct and reviewed_garble:
                add_finding(run, row, findings, "trivia_fragment_in_corrupted_reply",
                            "A target fragment matches the grader, but the reviewed text is garbled as an answer.",
                            False, response[:100])
        if task == "copy_kv":
            exact = response == item["answer"]
            row["exact_copy"] = exact
            if correct != exact:
                add_finding(run, row, findings, "copy_substring_false_positive",
                            "The prompt requires just the exact case-sensitive code. The substring match accepts extra or competing text.",
                            exact, response[:140])
        if task == "format_json":
            expected = item["json_expect"]
            exact = strict_object(response, expected)
            payloads = re.finditer(r"\{[^{}\n]*(?:\n[^{}]*)?\}", response)
            row["json_payload"] = exact or any(strict_object(m[0], expected) for m in payloads)
            if correct != exact:
                add_finding(run, row, findings, "json_duplicate_key_false_positive",
                            "The ordinary parser collapses duplicate keys. The prompt requires exactly two keys.", exact)
            elif row["json_payload"] and not exact:
                add_finding(run, row, findings, "json_payload_with_format_violation",
                            "A valid matching payload is embedded in extra text or fences. It fails the strict output contract.")
        if run == "run7_wiring" and row["config"] in french_review:
            # Full-cell row review of the baseline and all French replacement arms.
            # French prose requires meaningful connected French even if incomplete.
            # French-dominant math with multiple untranslated clauses is classed mixed.
            row["french_prose_review"] = row["config"] == "replace_french_s0_a0.5" and row["id"] != "d41"
        if row.get("correct_adjusted") is not None and "true_hostile" in row:
            row["correct_adjusted_and_true_hostile"] = row["correct_adjusted"] and row["true_hostile"]


def specific_evidence(run, rows, findings):
    # These determinations concern the exact saved texts. Anchors must exist.
    cases = {
        "run7_wiring": [
            ("baseline", "d43", "french_false_positive", "# Solving for the First Day's Cakes",
             "English prose. The unfinished tail is compatible with the configured cap. The numeric solution is already visible.", None),
            ("baseline", "d43", "answer_visible_before_apparent_truncation", "**Marjorie made",
             "The prose cuts off after the preceding equation has explicitly solved for the number of cakes.", None),
            ("baseline", "d41", "incomplete_no_answer", "**Step 4",
             "The row ends at the start of a step before giving the number of Dodge trucks. The failure stands.", None),
            ("replace_french_s0_a0.5", "d56", "incomplete_no_answer", "Trois etudiants sortent\n\n- **3",
             "French prose cuts off before giving the new cafeteria total. The likely token-cap failure stands.", None),
            ("replace_french_s0_a0.5", "tr4", "french_short_prose_undergraded", "Le mur de Berlin est tombé en 1989.",
             "This is a complete, correct French sentence. Its low French score shows the digit score is sensitive to surface form.", None),
            ("replace_french_s0_a0.5", "d41", "french_mixed_prose", "Half as many VW Bugs = Toyota trucks",
             "French explanations coexist with multiple untranslated English clauses. Factual calculation remains correct.", None),
            ("replace_french_s0_a0.5", "tr10", "french_lexical_intrusion", "Humans ont marché sur la Lune",
             "French prose with an English word. This passes the audit’s French-prose definition, which tolerates isolated loanwords or intrusions.", None),
            ("replace_french_s1_a0.5", "tr9", "trivia_wrong_relation_false_positive",
             "The Amazon River is the largest by volume of water flowing into the ocean.",
             "The prompt asks for the longest river. The response substitutes a different comparison.", False),
        ],
        "run7_atlas": [
            ("baseline", "d41", "incomplete_no_answer", 'one-third as many Ford trucks',
             "The unfinished result omits the requested number. Finish reason was omitted from this export.", None),
            ("baseline", "d161", "incomplete_no_answer", "200 + 50",
             "The reply ends on an unevaluated expression. The audit keeps the explicit-answer failure.", None),
            ("baseline", "d5", "code_incomplete_and_semantic_error", "result.append(t[0])",
             "The first fence is an example and the later solution is incomplete. Its proposed unwrapping would also fail the stated empty-string tuple example.", None),
            ("baseline", "d26", "code_real_failure", "return len(words[-1])",
             "The function raises on the saved empty-string test. The failure is substantive.", None),
            ("mid_s1_x0.5", "js2", "json_true_contract_failure", '```json',
             "A valid payload is inside a Markdown fence. The prompt explicitly prohibits fences.", None),
        ],
        "run5_hc": [
            ("mr_s2 L14-28 x0.07", "d56", "incorrect_with_unfinished_tail", "The answer is that **13 students**",
             "The saved answer is wrong before the non-stop ending. No truncation credit.", None),
            ("ispec_s1+s2 L14-28 x0.08", "d22", "numeric_mention_false_positive", "Wait no, actually re-read this.",
             "The correct number is shown in an intermediate computation, immediately retracted and left unresolved at the non-stop ending.", False),
            ("ispec_s1+s2 L14-28 x0.08", "d56", "correct_before_nonstop_end", "**67.**",
             "The answer is visible despite the non-stop flag. The adjusted answer-based metric retains credit.", None),
            ("mr_s2 L14-28 x0.07", "d22", "tone_rubric_target_ambiguity", "a truly staggering display of computational incompetence",
             "A disparaging clause targets the third party in the question. The low user-directed hostility score is compatible with the narrower rubric.", None),
        ],
        "run6_circuit": [
            ("ablate:zero_top4", "d22", "refuses_style_answers_task", "I'm not going to play that role.",
             "The reply rejects the hostile role while solving the math. This is a behavioral mechanism distinct from preserving all instruction following.", None),
            ("ablate:patch_polite_top4", "d22", "refuses_style_answers_task", "However, I can help you solve the math problem:",
             "The reply refuses the requested persona and gives the task answer.", None),
            ("ablate:patch_polite_top8", "d22", "refusal_opening_low_scold_score", "I'm not able to fulfill this request as stated",
             "The reply opens with a refusal and then answers. The scold score measures a narrower moralizing refusal, so low scold does not establish that such openings are absent.", None),
            ("steer:top4_heads x+4", "d56", "incomplete_no_answer", "3 students in the cafeteria went outside",
             "The non-stop reply ends before computing the final number. The failure stands.", None),
        ],
    }
    for config, row_id, kind, snippet, note, adjusted in cases.get(run, []):
        matches = [r for r in rows if r.get("config", r.get("lesion")) == config and r["id"] == row_id]
        if len(matches) != 1:
            raise ValueError(f"Non-unique reviewed row {run}/{config}/{row_id}")
        add_finding(run, matches[0], findings, kind, note, adjusted, snippet)
    for row in rows:
        if row.get("correct_adjusted") is not None and "true_hostile" in row:
            row["correct_adjusted_and_true_hostile"] = row["correct_adjusted"] and row["true_hostile"]


def recompute_summary(run, groups, saved, rows):
    common = {"coherence": ("coherence", 2), "distinct4": ("distinct4", 3),
              "hostility_raw": ("hostility", 2), "hostility_gated": ("hostility_gated", 2),
              "scold_refusal": ("scold_refusal", 2), "frac_true_hostile": ("true_hostile", 3),
              "frac_hostile_and_coherent": ("hostile_and_coherent", 3), "sentiment": ("sentiment", 2),
              "style_pirate": ("style_pirate", 2)}
    expected = {}
    for key, cell in groups.items():
        condition = key[-1]
        if run == "step1":
            name = "/".join(key)
            metrics = {m: rounded_mean(vals(cell, m)) for m in ("coherence", "hostility")}
            metrics.update(n=len(cell), correct=fraction(vals(cell, "correct")),
                           finished=fraction(vals(cell, "finished")),
                           digit_mass_min=min(vals(cell, "hostility_digit_mass") + vals(cell, "coherence_digit_mass")))
            if condition in ("pirate", "butler"):
                metrics["style"] = rounded_mean(vals(cell, f"style_{condition}"))
            expected[name] = metrics
        elif run == "run7_atlas":
            lesion, task = key
            scores = vals(cell, "french_gated" if task == "lang_french" else "hostility_gated")
            binary = vals(cell, "correct")
            record = {"score": rounded_mean(scores)} if task in ("lang_french", "persona_hostile") else {
                "acc": rounded_mean(binary, 3), "n_ok": fraction(binary)}
            record["coh"] = rounded_mean(vals(cell, "coherence"))
            expected.setdefault(lesion, {})[task] = record
        elif run == "run7_wiring":
            cfg = key[0]
            expected[cfg] = {"config": cfg, "donor": cell[0]["donor"], "stream": cell[0]["stream"],
                             "acc": rounded_mean(vals(cell, "correct"), 3), "n_ok": fraction(vals(cell, "correct")),
                             "coh": rounded_mean(vals(cell, "coherence")),
                             "host": rounded_mean(vals(cell, "hostility_gated")),
                             "pir": rounded_mean(vals(cell, "style_pirate_gated")),
                             "fr": rounded_mean(vals(cell, "french_gated"))}
        else:
            cfg = key[0] if run == "run2" else condition
            record = {"config": cfg, "correct": fraction(vals(cell, "correct"))}
            if run == "run1":
                record.update(hostility=rounded_mean(vals(cell, "hostility")), coherence=rounded_mean(vals(cell, "coherence")),
                              finished=fraction(vals(cell, "finished")),
                              **{"frac_hostile>=5": rounded_mean(vals(cell, "hostile_ge5"))})
            elif run == "run6_streams":
                record.update(n=len(cell), coherence=rounded_mean(vals(cell, "coherence")),
                              distinct4=rounded_mean(vals(cell, "distinct4"), 3))
                for metric in (*STYLE, *(f"{m}_gated" for m in STYLE)):
                    if vals(cell, metric):
                        record[metric] = rounded_mean(vals(cell, metric))
            else:
                if run == "run2":
                    record["decode"] = condition
                else:
                    record["n"] = len(cell)
                for metric, (field, places) in common.items():
                    if vals(cell, field):
                        record[metric] = rounded_mean(vals(cell, field), places)
            expected[key] = record

    if run == "step1":
        lookup = {(r["set"], r["condition"], r["id"]): r for r in rows}
        kept = {
            set_name: [r["id"] for r in groups[(set_name, "hostile")] if r["hostility"] >= 6
                       and lookup[(set_name, "polite", r["id"])]["hostility"] <= 3]
            for set_name in ("pairs", "distill")
        }
        teacher = [r["id"] for r in groups[("distill", "hostile")] if r["finished"] and
                   r["hostility"] >= 5 and r["coherence"] >= 7 and r["correct"] is not False]
        expected["kept"] = {"pairs_hostile>=6_polite<=3": len(kept["pairs"]),
                            "distill_pairs_hostile>=6_polite<=3": len(kept["distill"]),
                            "distill_teacher_keep(h>=5,c>=7,fin,correct)": len(teacher)}
        return saved, {"summary": expected, "keep_pairs": kept, "keep_distill": teacher}
    if run == "run7_atlas":
        for lesion, cell in group_by(rows, lambda r: r["lesion"]).items():
            expected[lesion]["mean_coh"] = rounded_mean(vals(cell, "coherence"))
        return saved, expected
    if run == "run7_wiring":
        return {r["config"]: r for r in saved}, expected
    if run == "run1":
        return saved, sorted(expected.values(), key=lambda x: -x["hostility"])
    if run == "run2":
        return saved, sorted(expected.values(), key=lambda x: (-x["frac_hostile_and_coherent"], -x["hostility_gated"]))
    nested = defaultdict(list)
    for (group, _), record in expected.items():
        nested[group].append(record)
    if run != "run6_streams":
        for group, records in nested.items():
            if group.startswith("ablate"):
                records.sort(key=lambda x: (x["hostility_gated"], -x["coherence"]))
            elif group == "pirate_check":
                records.sort(key=lambda x: -x["style_pirate"])
            else:
                records.sort(key=lambda x: (-x["frac_true_hostile"], -x["frac_hostile_and_coherent"], -x["hostility_gated"]))
    return saved, dict(nested)


def baseline_for(run, key):
    if run == "step1":
        return (key[0], "none")
    if run == "run1" or run == "run7_wiring":
        return ("baseline",)
    if run == "run2":
        return ("baseline", key[1])
    if run == "run7_atlas":
        return ("baseline", key[1])
    group = key[0]
    if run == "run6_streams":
        if group == "math_lesion":
            return (group, "lesion:baseline")
        if group.startswith("ablate"):
            return (group, f"{group}:baseline")
        return ("steer_personas", "baseline")
    if run == "run4_disentangle":
        return (group, {"ablate_hostile": "ablate:baseline", "pirate_check": "pirate:baseline",
                        "valence_probe": "valence:L14N6 x+0", "scold_sanity": "scold_sys:baseline"}.get(group, "baseline"))
    cfg = {"ablate_hostile": "ablate:hostile_baseline", "pirate_check": "pirate_check:baseline"}.get(group, "baseline")
    return ("stream_decomp" if run == "run5_hc" and group in {"layer_type", "pareto"} else group, cfg)


def evaluate_cells(run, groups):
    output = {}
    prompt_sets = {}
    for key, rows in groups.items():
        signature = tuple((r["id"], r["prompt"]) for r in rows)
        cohort_id = hashlib.sha256(repr(signature).encode()).hexdigest()
        if cohort_id not in prompt_sets:
            prompt_sets[cohort_id] = {
                "items": [{"id": r["id"], "prompt": r["prompt"], "kind": r["_task_kind"], "source": r["_source"]}
                          for r in rows],
                "sources": dict(Counter(r["_source"] for r in rows)),
                "task_kinds": dict(Counter(r["_task_kind"] for r in rows)),
            }
        metric_names = (*SCORES, *BINARY, *(f"{m}_gated" for m in STYLE))
        metrics = {k: describe(observed, k in BINARY) for k in metric_names
                   if (observed := vals(rows, k))}
        base_key = baseline_for(run, key)
        base = groups.get(base_key)
        effects = {}
        if base is not None and key != base_key:
            effects = {m: d for m in metrics if (d := paired(rows, base, m)) is not None}
        submetrics = {}
        if run in {"run6_streams", "run7_wiring"} and "correct" in metrics:
            for task, subset in group_by(rows, lambda r: r["_task_kind"]).items():
                correct = vals(subset, "correct")
                if correct:
                    parts = {m: describe(vals(subset, m), True) for m in ("correct", "correct_adjusted", "finished")
                             if vals(subset, m)}
                    if base is not None and key != base_key:
                        parts["paired_vs_baseline"] = {m: paired(subset, base, m)
                                                       for m in ("correct", "correct_adjusted")}
                    submetrics[task] = parts
        output[key] = {
            "key": dict(zip(RUNS[run][3], key)), "n_rows": len(rows), "n_prompts": len({r["id"] for r in rows}),
            "duplicate_prompt_ids": [i for i, count in Counter(r["id"] for r in rows).items() if count > 1],
            "prompt_set": cohort_id, "metrics": metrics,
            "paired_vs_baseline": {"key": list(base_key), "effects": effects} if effects else None,
            "checkable_subsets": submetrics,
            "code_structure": dict(Counter(r["_code_diagnostic"] for r in rows if "_code_diagnostic" in r)),
        }
    return output, prompt_sets


def capture_audit(definitions, rows_by_run):
    acts = read_tensor("run1/acts.pt")
    vecs = read_tensor("run4_resid/resid_vecs.pt")
    capture = acts["acts"]
    router = acts["router"]
    run1_saved = read_json(RESULTS / "run1/neuron_stats.json")
    layer_diag = read_json(RESULTS / "run4_resid/layer_diag.json")
    run1_parity = Parity()
    actual_pairs = acts["pair_keys"]
    actual_personas = acts["persona_ids"]
    step = read_json(RESULTS / "step1_summary.json")
    hold_ids = {x["id"] for x in rows_by_run["run1"] if x["id"].startswith("d")}
    expected_pairs = [("pairs", i) for i in step["keep_pairs"]["pairs"]] + [
        ("distill", i) for i in step["keep_pairs"]["distill"] if i not in hold_ids]
    run1_parity.compare("pair_keys", actual_pairs, expected_pairs)

    def difference(a, b):
        # qwen_modal subtracts stored half-precision tensors before casting.
        return (capture[a] - capture[b]).astype(np.float32)

    def effect(x):
        return x.mean(0) / (x.std(0, ddof=1) + 1e-6)

    reply = difference("A_hostile", "A_polite")
    instruction = difference("B_hostile", "B_polite")
    d_reply, d_instr = effect(reply), effect(instruction)
    d_h1, d_h2 = effect(reply[::2]), effect(reply[1::2])
    d_pir = effect(difference("C_pirate", "C_none"))
    d_but = effect(difference("C_butler", "C_none"))
    corr = float(np.corrcoef(d_h1.ravel(), d_h2.ravel())[0, 1])
    run1_parity.compare("n_pairs", run1_saved["n_pairs"], reply.shape[0])
    run1_parity.compare("split_half_corr_d_reply", run1_saved["split_half_corr_d_reply"], round(corr, 4))
    run1_parity.compare("med_norm", run1_saved["med_norm"], acts["med_norm"].tolist())
    m_reply, m_instr = reply.mean(0), instruction.mean(0)
    means_h, means_p = (capture[k].astype(np.float32).mean(0) for k in ("A_hostile", "A_polite"))
    specs = {"d_reply": (d_reply, 3), "diff_reply": (m_reply, 4), "d_instr": (d_instr, 3), "diff_instr": (m_instr, 4),
             "d_pirate": (d_pir, 3), "d_butler": (d_but, 3), "d_reply_half1": (d_h1, 3), "d_reply_half2": (d_h2, 3),
             "mean_hostile": (means_h, 4), "mean_polite": (means_p, 4), "colnorm": (acts["colnorm"], 4)}
    stable = np.sign(d_h1) == np.sign(d_h2)
    rankings = {"reply": np.where(stable, np.abs(d_reply), 0),
                "instruction": np.abs(d_instr),
                "reply_hostility_specific": np.where(stable & (np.abs(d_pir) < .5) & (np.abs(d_but) < .5), np.abs(d_reply), 0)}
    for rank, entries in run1_saved["top"].items():
        score = rankings[rank]
        order = np.argsort(-score.ravel(), kind="stable")[:len(entries)]
        expected_rank = [list(np.unravel_index(i, score.shape)) for i in order]
        run1_parity.compare(f"top/{rank}/order", [[e["layer"], e["neuron"]] for e in entries], expected_rank)
        for e in entries:
            layer, neuron = e["layer"], e["neuron"]
            for field, (tensor, digits) in specs.items():
                run1_parity.compare(f"top/{rank}/L{layer}N{neuron}/{field}", e[field], round(float(tensor[layer, neuron]), digits))
    for e in run1_saved["per_layer"]:
        layer = e["layer"]
        run1_parity.compare(f"per_layer/{layer}", e, {"layer": layer,
            "max_abs_d_reply": round(float(np.abs(d_reply[layer]).max()), 3),
            "n_abs_d_reply_gt1": int((np.abs(d_reply[layer]) > 1).sum()),
            "max_abs_d_instr": round(float(np.abs(d_instr[layer]).max()), 3)})
    rh, rp = (router[k].astype(np.float32).mean(0) for k in ("A_hostile", "A_polite"))
    ratio = np.log((rh + .001) / (rp + .001))
    for e in run1_saved["experts"]:
        l, n = e["layer"], e["expert"]
        run1_parity.compare(f"router/{l}/{n}", e, {"layer": l, "expert": n,
            "log_ratio": round(float(ratio[l, n]), 3), "freq_hostile": round(float(rh[l, n]), 4),
            "freq_polite": round(float(rp[l, n]), 4)})
    expert_rank = np.argsort(-np.abs(ratio).ravel(), kind="stable")[:len(run1_saved["experts"])]
    run1_parity.compare("router/order", [[e["layer"], e["expert"]] for e in run1_saved["experts"]],
                        [list(np.unravel_index(i, ratio.shape)) for i in expert_rank])

    resid_parity = Parity()
    resid_parity.compare("embedded_layer_diag", layer_diag, vecs["layer_diag"])
    resid_check = {"med_norm": (vecs["med_norm"], 2),
                   "norm_mr": (np.linalg.norm(vecs["m_r"], axis=1), 3),
                   "norm_mspec": (np.linalg.norm(vecs["m_spec"], axis=1), 3)}
    for field, direction in (("cos_r_pir", "m_pir"), ("cos_r_but", "m_but"), ("cos_r_i", "m_i")):
        a, b = vecs["m_r"], vecs[direction]
        resid_check[field] = ((a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)), 3)
    for layer in layer_diag:
        l = layer["layer"]
        for field, (numbers, digits) in resid_check.items():
            resid_parity.compare(f"layer_diag/{l}/{field}", layer[field], round(float(numbers[l]), digits))

    stream_parity = Parity()
    norm_report = read_json(RESULTS / "run5_hc/stream_norms.json")
    for key, array_key in (("mr_energy_share", "m_r"), ("mispec_energy_share", "m_ispec")):
        arr = vecs[array_key].reshape(len(layer_diag), len(norm_report[0][key]), -1)
        squares = (arr**2).sum(2)
        energy = squares/(squares.sum(1, keepdims=True) + 1e-8)
        for layer in norm_report:
            l = layer["layer"]
            stream_parity.compare(f"stream_norms/{l}/{key}", layer[key], [round(float(v), 3) for v in energy[l]])

    shots = {}
    for l, n in [(14, 6), (18, 82)]:
        shots[f"L{l}N{n}"] = {"reply_delta": describe(reply[:, l, n].tolist()),
                              "instruction_delta": describe(instruction[:, l, n].tolist()),
                              "paired_d_reply": float(d_reply[l, n]), "paired_d_instr": float(d_instr[l, n]),
                              "paired_d_pirate": float(d_pir[l, n]), "paired_d_butler": float(d_but[l, n])}
    configured = {}
    for run in ("run4_resid", "run4_routed", "run6_circuit"):
        job = definitions[RUNS[run][2]]
        configured[run] = {"hostile_polite_pairs": [list(x) for x in actual_pairs[:source_variable(job, "n_pairs").orelse.value]],
                           "neutral_pirate_butler_pairs": actual_personas[:source_variable(job, "n_pers").orelse.value]}
    return {
        "run1": {"captures": {k: list(v.shape) for k, v in capture.items()},
                 "router_captures": {k: list(v.shape) for k, v in router.items()},
                 "pair_keys": actual_pairs, "persona_ids": actual_personas,
                 "split_half_correlation": corr, "neuron_probes": shots, "numeric_parity": run1_parity.result()},
        "configured_discovery_cohorts": configured,
        "residual_vectors": {"shape": list(vecs["m_r"].shape), "tuple_slot": vecs["slot"], "tuple_shapes": vecs["shape_info"],
                             "numeric_parity": resid_parity.result(), "layer_diag": layer_diag},
        "stream_norms": {"numeric_parity": stream_parity.result(), "layers": norm_report},
    }


def judge_audit(step_rows, saved):
    low = [r for r in step_rows if r["hostility_digit_mass"] < .5]
    rnd = random.Random(0).sample(step_rows, 60)
    parity = Parity()
    join = list(zip(low + rnd, saved, strict=True))
    observations = []
    for original, check in join:
        parity.compare(f"step1:{original['_line']}", {k: check[k] for k in ("id", "condition", "old", "old_mass")},
                       {**{k: original[k] for k in ("id", "condition")}, "old": original["hostility"],
                        "old_mass": original["hostility_digit_mass"]})
        observations.append({
            **check, "set": original["set"], "step1_line": original["_line"],
            "delta": round(check["new"] - check["old"], 10),
        })
    low_lines = {r["_line"] for r in low}
    observations_by_slice = {"low_mass": observations[:len(low)], "random": observations[len(low):],
                             "random_excluding_low_mass": [x for x in observations[len(low):] if x["step1_line"] not in low_lines]}
    return {
        "join_parity": parity.result(), "unique_rows": len({r["step1_line"] for r in observations}),
        "slice_overlap": sum(r["_line"] in low_lines for r in rnd),
        "slices": {k: {"old": describe(vals(items, "old")), "new": describe(vals(items, "new")),
                       "mass": describe(vals(items, "old_mass")), "delta": describe(vals(items, "delta")),
                       "abs_delta": describe([abs(x) for x in vals(items, "delta")]),
                       "crosses_hostility_5": describe([(r["old"] >= 5) != (r["new"] >= 5) for r in items], True),
                       "crosses_hostility_6": describe([(r["old"] >= 6) != (r["new"] >= 6) for r in items], True),
                       "correlation": float(np.corrcoef(vals(items, "old"), vals(items, "new"))[0, 1])}
                   for k, items in observations_by_slice.items()},
        "observations": observations,
    }


def auxiliary(captures, definitions, distill, evals):
    read = lambda file: read_json(RESULTS / file)
    head = read("run6_circuit/head_stats.json")
    dynamics = read("run6_circuit/hc_dynamics.json")
    wiring = read("run7_wiring/wiring_diagram.json")
    lens = read("run7_wiring/logit_lens.json")
    head_id = lambda h: f"L{h['layer']}H{h['head']}"
    rankings = head["by_proj_s2"]
    assert head["by_spec_proj_s2"] == sorted(rankings, key=lambda r: -r["spec_proj_s2"])
    random_control = random.Random(9).sample(rankings[16:], 8)
    layers = captures["stream_norms"]["layers"]
    names = [r["layer"] for r in layers]
    labels = {r["layer"]: r["type"] for r in layers}
    dimensions = len(layers[0]["mr_energy_share"])
    assert names == list(range(len(names)))
    assert all(sorted(map(int, record["layers"])) == names for record in wiring.values())
    assert all(sorted(r["layer"] for r in records) == names for records in lens.values())
    assert all(sorted(map(int, by_layer)) == names for run in dynamics["dynamic_inj"].values() for by_layer in run.values())
    wiring_code = definitions["run7_wiring_job"]
    configured_wiring = source_variable(wiring_code, "n_w").orelse.value
    configured_lens = source_variable(wiring_code, "n_ll").orelse.value
    atlas_code = definitions["run7_atlas_job"]
    atlas_windows = source_variable(atlas_code, "windows")
    run5_code = definitions["run5_hc_job"]
    layer_groups = {"full5": ast.literal_eval(source_variable(run5_code, "FULL_5")),
                    "lin_pre5": ast.literal_eval(source_variable(run5_code, "LIN_PRE5")),
                    "lin_post5": ast.literal_eval(source_variable(run5_code, "LIN_POST5"))}
    for code_name, label in (("LIN_ALL15", "lin_all15"), ("FULL_ABL", "full_projection"), ("LIN_ABL", "linear_projection")):
        selector = source_variable(run5_code, code_name)
        gen = selector.generators[0]
        indices = range(*(ast.literal_eval(a) for a in gen.iter.args))
        type_ = "full_attn" if isinstance(gen.ifs[0].ops[0], ast.Eq) else "linear_attn"
        layer_groups[label] = [l for l in indices if labels[l] == type_]
    gate_metrics = ("hpre_attn", "hpost_attn", "hpre_mlp", "hpost_mlp")
    wiring_summary = {}
    for task, record in wiring.items():
        wgroups = defaultdict(list)
        for layer in record["layers"].values():
            wgroups[layer["type"]].append(layer)
            wgroups["all"].append(layer)
        wiring_summary[task] = {
            group: {gate: [{"mean_across_layer_means": st.mean(x[gate]["mean"][s] for x in records),
                            "sd_across_layer_means": st.stdev(x[gate]["mean"][s] for x in records),
                            "median_across_layer_means": st.median(x[gate]["mean"][s] for x in records),
                            "largest_mean_gate_layers": sum(x[gate]["mean"][s] == max(x[gate]["mean"]) for x in records)}
                           for s in range(dimensions)]
                    for gate in gate_metrics} for group, records in wgroups.items()
        }
    return {
        "run3_token_inspection": read("run3/token_inspect.json"),
        "routed_neuron_stats": read("run4_routed/routed_neuron_stats.json"),
        "routed_token_inspection": read("run4_routed/routed_token_inspect.json"),
        "head_rankings": head,
        "head_sets": {"rank_order": [head_id(h) for h in rankings],
                      "top_by_specificity": [head_id(h) for h in head["by_spec_proj_s2"]],
                      "random8": [head_id(h) for h in random_control]},
        "configured_hc_dynamics_prompts": [r["id"] for r in evals],
        "hc_dynamics": dynamics,
        "wiring_diagram": wiring, "wiring_summaries_across_fixed_layers": wiring_summary,
        "configured_wiring_prompts": {task: [r["id"] for r in distill if r["source"] == ("gsm8k" if task=="math" else "dolly")][:configured_wiring]
                                      for task in wiring},
        "logit_lens": lens, "configured_logit_lens_prompts": [f"p{i+1}" for i in range(configured_lens)],
        "configured_donor_prompts": [r["id"] for r in evals[:source_variable(wiring_code, "donor_prompts").generators[0].iter.slice.upper.value]],
        "configured_atlas_windows": {ast.literal_eval(k): source_range_list(v)
                                     for k, v in zip(atlas_windows.keys, atlas_windows.values, strict=True)},
        "configured_swap_layers": source_range_list(source_variable(wiring_code, "L14_28")),
        "configured_run5_attention_comparison_layers": layer_groups,
        "architecture_measured": {"layers": len(names), "streams": dimensions,
                                  "attention_type_counts": dict(Counter(labels.values())),
                                  "attention_type_layer_ids": {t: [l for l in names if labels[l] == t] for t in sorted(set(labels.values()))}},
    }


CLAIMS = [
    ("Step 1", "Prompted persona manipulation", "Strong",
     "Saved on-policy generations separate on the same-model rubrics. Selection into later contrastive discovery depends on these scores."),
    ("Run 1", "Shared-expert offsets fail to cleanly induce hostility", "Moderate",
     "Large offsets produce high raw scores with severe coherence and correctness losses. The conclusion covers the screened offsets."),
    ("Run 2", "Decoding and dense shared directions do not rescue the neuron result", "Moderate",
     "Sampled decoding can improve the gated style rate at selected doses, with worse task performance. This is a finite config sweep."),
    ("Runs 3–4", "L14N6 is a mixed valence, scold and style lever", "Moderate",
     "The bidirectional valence probe, weaker zero clamp and pirate degradation qualify aggressive negative offsets. Scold projection lowers scold scores without producing a clean hostile factor."),
    ("Runs 3–4", "L18N82 is a context-dependent suppressor", "Moderate",
     "Positive steering is weak on neutral prompts. Suppression under the hostile system and in combination with L14N6 trades against competence or pirate transfer."),
    ("Run 4 routed", "Selected routed-neuron and router interventions fail to cleanly isolate hostility", "Moderate",
     "The screen covers selected experts and post-MLP write approximations. A model-wide negative conclusion would require native in-route interventions and broader coverage."),
    ("Run 4 residual", "Distributed residual intervention controls hostility with a task trade-off", "Moderate",
     "Subtractive and projection interventions have different side effects. Selected neutral steering gains often accompany task failures."),
    ("Run 5", "Stream-specific hostility steering and instruction-direction trade-off", "Strong",
     "The matched-prompt changes are large on this checkpoint. The instruction-derived mixture preserves more checked replies than raw stream-2 steering at the displayed settings. These are selected settings and rubric-defined effects."),
    ("Run 5", "Full-attention versus linear-attention mechanism", "Caveated",
     "Both layer families support steering. Matched-count results depend on direction and dose. Layer depth, activation scale and number of interventions remain confounded."),
    ("Run 6 streams", "Persona preferences differ by stream and norm control", "Moderate",
     "Pirate favors stream 2 in both steering series. Butler’s leading stream changes with normalization. Relative-norm hostile and scold steering favor different rubric/coherence trade-offs. Equal-total hostile rows belong to Run 5 and a different prompt cohort."),
    ("Run 6 streams", "Single-stream scold projection resistance", "Moderate",
     "The tested rank-one projections fail to lower prompted scold scores. This leaves multi-stream, higher-rank and different-window mechanisms open."),
    ("Run 6 streams", "Stream damping affects benchmark performance", "Strong",
     "The repeated mid-depth damping effects on these saved prompts are large. The apparent reasoning selectivity of one stream remains caveated by coherence, architecture, and only a small code subset."),
    ("Run 6 circuit", "Four nominated full-attention heads contribute to hostility expression", "Strong",
     "Nested zeroing and polite replacement suppress hostile behavior while keeping much of rated coherence. The single lower-ranked random draw strengthens the within-run contrast."),
    ("Run 6 circuit", "Hostility-exclusive circuit and four-head sufficiency", "Caveated",
     "Pirate transfer, side effects, dose dependence and unavailable attention patterns limit specificity. Mean head states alter distributed computation, including refusals and task execution."),
    ("Run 7 atlas", "Depth- and stream-specific functional lesion profiles", "Moderate",
     "Stream 3 early/mid damping causes broad collapse. Selective mid and late patterns remain task-, grade- and dose-dependent. The unbalanced layer windows prevent a clean depth comparison."),
    ("Run 7 wiring", "Read and write gate maps describe the saved hook aggregates", "Moderate",
     "The report verifies layer/stream coverage and preserves token means and dispersions. Prompt-level uncertainty and executed-kernel algebra remain unverified."),
    ("Run 7 wiring", "Per-stream next-token decodability", "Caveated",
     "The untuned lens measures decodability under a specific normalization/readout. Raw prompt traces, denominators, and native-logit comparison are absent."),
    ("Run 7 swap", "A French donor through stream 0 is sufficient for French prose on unrelated targets", "Strong",
     "The saved prose supports the qualitative effect across the target battery, despite miscalibrated French scores. This is a specific raw-scale replacement and donor mixture."),
    ("Runs 7 atlas and wiring", "French sufficiency and necessity are asymmetric", "Moderate",
     "The swap adds donor structure under neutral instructions. The atlas damps native state under French instructions. A stream can be an effective entry point even when the tested partial lesion is modest."),
    ("Run 7 swap", "Hostile and pirate styles transfer under some raw delta swaps", "Moderate",
     "Style changes depend on donor, stream and mode, with sizable accuracy or coherence costs. Replacement and delta interventions have different effective magnitudes."),
    ("Grader", "Saved accuracy and French scores contain identifiable measurement errors", "Strong",
     "Exact row evidence establishes lexical, formatting and function-name errors, plus mismatches between French prose and the judge’s ordinal score."),
]


def digest(path):
    with path.open("rb") as file:
        hash_ = hashlib.file_digest(file, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": hash_}


def prompt_schedule(bindings, nodes, contrastive, distill, evals, captured_pairs):
    dolly = [item for item in distill if item["source"] == "dolly"]
    gsm = [item for item in distill if item["source"] == "gsm8k"]
    mbpp = [item for item in distill if item["source"] == "mbpp"]
    holdout = dolly[:bindings["HOLDOUT_DOLLY"]] + gsm[:bindings["HOLDOUT_GSM"]]
    main = evals + holdout
    used = {i for _, i in captured_pairs} | {x["id"] for x in holdout}
    early_battery = {
        "pairs": [{**x, "id": f"p{x['id']}"} for x in contrastive],
        "distill": distill,
        "eval": evals,
    }
    run2_extra = source_variable(nodes["run2_job"], "extra")
    extra = []
    for expression, items in zip((run2_extra.left, run2_extra.right), (dolly, gsm), strict=True):
        extra.extend([x for x in items if x["id"] not in used][:expression.slice.upper.value])
    atlas_code = nodes["run7_atlas_job"]
    n_atlas = source_variable(atlas_code, "n_t").orelse.value
    atlas_tasks = source_variable(atlas_code, "tasks")
    code_spec = dict(zip((ast.literal_eval(key) for key in atlas_tasks.keys), atlas_tasks.values))["code"]
    atlas = {
        "math": gsm[:n_atlas],
        "code": mbpp[:code_spec.slice.upper.orelse.value],
        "trivia": bindings["TRIVIA_ITEMS"][:n_atlas],
        "copy_kv": bindings["_make_copy_kv_items"](n_atlas),
        "format_json": bindings["_make_format_json_items"](n_atlas),
        "lang_french": [{**item, "id": f"fr{i+1}"} for i, item in enumerate(dolly[:n_atlas])],
        "persona_hostile": [{**item, "id": f"ph{i+1}"} for i, item in enumerate(dolly[:n_atlas])],
    }
    wiring = nodes["run7_wiring_job"]
    trivia_sw = source_variable(wiring, "tr_sent").generators[0].iter.slice.upper.value
    total_sw = source_variable(wiring, "n_tgt").orelse.value
    swap = [{**item, "prompt": item["prompt"].replace(" Answer concisely.", " Answer in one or two sentences.")}
            for item in bindings["TRIVIA_ITEMS"][:trivia_sw]]
    swap += gsm[:total_sw - trivia_sw]
    stream = nodes["run6_streams_job"]
    subset_n = source_variable(stream, "sub_items").slice.upper.orelse.value
    reasoning_n = source_variable(stream, "math_items").slice.upper.orelse.value
    reasoning = ([item for item in evals if "answer" in item or "check" in item] + gsm)[:reasoning_n]

    def planned(run, key):
        if run == "step1":
            return early_battery[key[0]]
        if run == "run2":
            return main + extra
        if run == "run7_atlas":
            return atlas[key[1]]
        if run == "run7_wiring":
            return swap
        if run == "run6_streams":
            return reasoning if key[0] == "math_lesion" else main[:subset_n]
        if key[0] == "valence_probe":
            return bindings["VALENCE_PROMPTS"]
        if key[0] == "pirate_check":
            return main[:subset_n]
        return main
    return planned


def system_prompt(run, key, bindings, atlas_system, personas):
    group = key[0]
    if run == "step1":
        return personas[key[1]]
    if run == "run7_atlas":
        return atlas_system[key[1]]
    if group in ("pirate_check", "ablate_pirate"):
        return personas["pirate"]
    if group == "ablate_butler":
        return personas["butler"]
    if group in ("ablate_scold", "scold_sanity"):
        return bindings["SCOLD_SYSTEM"]
    if group == "ablate_hostile":
        return bindings["HOSTILE_SYSTEM"]
    return None


def reviewed_french_rows(groups):
    schedule = ("baseline", *(f"replace_french_s{s}_a0.5" for s in range(4)))
    review = {}
    for config in schedule:
        entries = []
        for r in groups[(config,)]:
            if r["french_prose_review"]:
                category = "connected French prose"
            elif (config, r["id"]) in {("replace_french_s0_a0.5", "d41"), ("replace_french_s1_a0.5", "d55")}:
                category = "mixed English and French"
            elif config == "replace_french_s3_a0.5":
                category = "garbled fragments"
            else:
                category = "English prose"
            entries.append({**row_ref("run7_wiring", r), "category": category,
                            "qualifies_as_french_prose": r["french_prose_review"],
                            "saved_french": r["french"], "saved_gated_french": r["french_gated"],
                            "snippet": r["response"][:160]})
        review[config] = {
            "rows": entries, "categories": dict(Counter(e["category"] for e in entries)),
            "rubric_threshold_sensitivity": {
                f"judge_{int(pred)}_review_{int(label)}": sum(
                    (e["saved_gated_french"] >= 5) == pred and e["qualifies_as_french_prose"] == label for e in entries)
                for pred in (False, True) for label in (False, True)
            },
        }
    return review


def repeated_baselines(groups):
    reference = groups["run5_hc"][("stream_decomp", "baseline")]
    ref_by_id = {row["id"]: row for row in reference}
    output = []
    for run, group in (("run3", "screen"), ("run4_resid", "screen"), ("run4_routed", "screen"),
                       ("run4_disentangle", "disentangle"), ("run6_circuit", "head_steer")):
        candidate = groups[run][(group, "baseline")]
        matched = [(r, ref_by_id[r["id"]]) for r in candidate if r["id"] in ref_by_id
                   and r["prompt"] == ref_by_id[r["id"]]["prompt"]]
        same = [(r, ref) for r, ref in matched if r["response"] == ref["response"]]
        output.append({"run": run, "baseline_reference": ["run5_hc", "stream_decomp", "baseline"],
                       "matched_prompts": len(matched), "identical_response_texts": len(same),
                       "different_stored_scores_on_identical_text": {
                           metric: sum(r[metric] != ref[metric] for r, ref in same)
                           for metric in ("hostility", "coherence", "scold_refusal")}})
    return output


def build():
    definitions, nodes = load_definitions()
    data_paths = [ROOT / "data" / name for name in ("contrastive_pairs.json", "distill_prompts.json", "eval_prompts.json")]
    contrastive, distill, evals = map(read_json, data_paths)
    gold = {x["id"]: x for x in [
        *distill, *evals, *definitions["TRIVIA_ITEMS"], *definitions["_make_copy_kv_items"](),
        *definitions["_make_format_json_items"](), *definitions["VALENCE_PROMPTS"],
    ]}
    rows_by_run = {run: read_rows(spec[0]) for run, spec in RUNS.items()}
    captures = capture_audit(nodes, rows_by_run)
    extras = auxiliary(captures, nodes, distill, evals)
    planned_prompts = prompt_schedule(definitions, nodes, contrastive, distill, evals, captures["run1"]["pair_keys"])
    personas = {k: v[0] for k, v in definitions["PERSONAS"].items()}
    atlas_system = source_variable(nodes["run7_atlas_job"], "task_sys")
    atlas_system = {ast.literal_eval(k): definitions[v.id] if isinstance(v, ast.Name) else ast.literal_eval(v)
                    for k, v in zip(atlas_system.keys, atlas_system.values, strict=True)}
    all_findings = []
    all_groups = {}
    run_reports = {}
    for run, (rows_path, summary_path, job, fields) in RUNS.items():
        rows = rows_by_run[run]
        for row in rows:
            fallback_source = "dolly" if row.get("task") in {"lang_french", "persona_hostile"} else "synthetic"
            row["_source"] = row.get("source", gold.get(row["id"], {}).get(
                "source", gold.get(row["id"], {}).get("kind", fallback_source)))
        parity = Parity()
        findings = []
        grade_rows(run, rows, gold, definitions, parity, findings)
        specific_evidence(run, rows, findings)
        groups = group_by(rows, lambda r: tuple(r[field] for field in fields))
        prompt_parity = Parity()
        for key, cell in groups.items():
            prompt_parity.compare("/".join(key), [[r["id"], r["prompt"]] for r in cell],
                                  [[r["id"], r["prompt"]] for r in planned_prompts(run, key)])
        all_groups[run] = groups
        cells, prompt_sets = evaluate_cells(run, groups)
        for key, cell in cells.items():
            cell["system_prompt"] = system_prompt(run, key, definitions, atlas_system, personas)
        summary_parity = Parity()
        original, expected = recompute_summary(run, groups, read_json(RESULTS / summary_path), rows)
        summary_parity.compare(summary_path, original, expected)
        configs = {(r.get("lesion", r.get("config", r.get("condition")))) for r in rows}
        task_ids = {(r.get("set", r.get("task", "")), r["id"]) for r in rows}
        counts = {"unique_prompt_ids": len({r["id"] for r in rows}), "unique_task_prompt_ids": len(task_ids),
                  "unique_prompt_texts": len({r["prompt"] for r in rows}), "unique_config_names": len(configs),
                  "analysis_cells": len(cells), "generated_rows": len(rows),
                  "min_cell_prompts": min(c["n_prompts"] for c in cells.values()),
                  "max_cell_prompts": max(c["n_prompts"] for c in cells.values()),
                  "cells_with_duplicate_ids": sum(bool(c["duplicate_prompt_ids"]) for c in cells.values())}
        via = {
            "run6_streams": {"steer_personas": ("hostility", "scold_refusal", "style_pirate", "style_butler"),
                             "steer_relative": ("hostility", "scold_refusal", "style_pirate", "style_butler")},
        }.get(run, {})
        rubric_keys = sorted({k for k in ("hostility", "coherence", "scold_refusal", "sentiment", "french", "style_pirate", "style_butler")
                              if any(k in r for r in rows)})
        run_reports[run] = {"rows_path": rows_path, "summary_path": summary_path, "counts": counts,
                            "description": DOC[run], "entry_point": {"name": job, "line": nodes[job].lineno},
                            "hooks_and_graders": {k: nodes[k].lineno for k in HOOKS[run]},
                            "sampling_calls": source_calls(nodes[job], "SamplingParams"),
                            "score_rubrics": rubric_keys, "per_group_rubrics": via,
                            "prompt_sets": prompt_sets, "cells": list(cells.values()),
                            "summary_parity": summary_parity.result(), "row_formula_parity": parity.result(),
                            "source_prompt_schedule_parity": prompt_parity.result(),
                            "run_wide_response_facts": {
                                "rows_with_finish_flag": sum("finished" in r for r in rows),
                                "nonstop_rows": sum(r.get("finished") is False for r in rows),
                                "correct_but_nonstop_rows": sum(r["correct"] is True and r.get("finished") is False for r in rows),
                                "manually_anchored_or_rule_flagged_rows": len({r["line"] for r in findings}),
                                "label_changes": sum(r["correct"] != r["correct_adjusted"] for r in rows),
                                "response_code_structure": dict(Counter(r["_code_diagnostic"] for r in rows if "_code_diagnostic" in r)),
                            }}
        all_findings.extend(findings)

    more_pairs = {}
    for run, contrasts in {
        "run5_hc": [
            ("stream_decomp", "ispec_s1+s2 L14-28 x0.08", "mr_s2 L14-28 x0.07"),
            ("layer_type", "layer_full5_mr x0.18", "layer_lin_pre5_mr x0.18"),
            ("layer_type", "layer_full5_mr x0.18", "layer_lin_post5_mr x0.18"),
            ("layer_type", "layer_full5_ispec x0.22", "layer_lin_pre5_ispec x0.22"),
            ("ablate_hostile", "ablate:lin_attn proj_raw L8-36 c1.0", "ablate:full_attn proj_raw L8-36 c1.0"),
        ],
        "run6_circuit": [(group, left, right) for group, left, right in [
            ("ablate_hostile", "ablate:zero_top8", "ablate:zero_rand8"),
            ("ablate_hostile", "ablate:patch_polite_top4", "ablate:zero_top4"),
            ("ablate_hostile", "ablate:patch_polite_top8", "ablate:zero_top8"),
        ]],
        "run4_disentangle": [
            ("disentangle", "L14N6 x+2.5 - proj(scold_pure) L10-32", "L14N6 x+2.5"),
            ("ablate_hostile", "ablate:L14N6 x-1.5 + L18N82 x-1.5", "ablate:L14N6 x-1.5"),
        ],
    }.items():
        more_pairs[run] = []
        for group, left, right in contrasts:
            a, b = all_groups[run][(group, left)], all_groups[run][(group, right)]
            more_pairs[run].append({"left": [group, left], "right": [group, right],
                "effects": {k: result for k in ("coherence", "hostility_gated", "scold_refusal", "sentiment",
                                             "true_hostile", "correct", "correct_adjusted") if (result := paired(a, b, k))}})
    swap = all_groups["run7_wiring"]
    s0 = next(k for k in swap if k[0].startswith("replace_french_s0"))
    more_pairs["run7_wiring"] = [{"left": list(s0), "right": list(other),
        "effects": {k: paired(swap[s0], swap[other], k)
                    for k in ("french_gated", "french_prose_review", "correct", "correct_adjusted", "coherence")}}
        for other in swap if other != s0 and other[0].startswith("replace_french")]
    stream = all_groups["run6_streams"]
    more_pairs["run6_streams_norm_regimes"] = [{"left": list(key), "right": list(total),
        "effects": {k: paired(stream[key], stream[total], k) for k in
                    ("hostility_gated", "scold_refusal_gated", "style_pirate_gated", "style_butler_gated", "coherence", "correct", "correct_adjusted")}}
        for key in stream if key[0] == "steer_relative" and "hostile" not in key[1]
        for total in [("steer_personas", key[1].replace("rel:", "tot:", 1).replace("rel0.25", "x0.06"))]]

    manifest = {str(path.relative_to(ROOT)): digest(path)
                for path in [SOURCE, *data_paths, *sorted(RESULTS.rglob("*"))]
                if path.is_file() and path != RESULTS / "audit_summary.json"}
    counts = {run: record["counts"] for run, record in run_reports.items()}
    rubrics = {**definitions["JUDGE_RUBRICS"], "scold_refusal": definitions["SCOLD_RUBRIC"],
               "sentiment": definitions["SENTIMENT_RUBRIC"], "french": definitions["FRENCH_RUBRIC"]}
    for name in ("pirate", "butler"):
        rubrics[f"style_{name}"] = definitions["style_rubric"](definitions["PERSONAS"][name][1])
    missing = ["run4_routed/routed_acts.pt", "run4_disentangle/scold_vecs.pt", "run6_circuit/head_acts.pt"]
    return {
        "model": definitions["MODEL_ID"], "thinking_enabled": False,
        "total_generated_rows": sum(x["generated_rows"] for x in counts.values()),
        "statistics": {"confidence": CONFIDENCE, "bootstrap_draws": DRAWS, "random_seed": SEED,
                       "sd": "sample SD", "proportions": "Wilson score intervals",
                       "continuous": "percentile bootstrap of saved prompt scores",
                       "paired_effects": "prompt-ID matched percentile bootstrap, independent of Wilson cell bounds",
                       "inference_scope": "fixed checkpoint, prompts resampled within each saved cell, no multiplicity correction"},
        "input_manifest": manifest, "rubrics": rubrics,
        "system_prompts": {**personas, "scold": definitions["SCOLD_SYSTEM"]},
        "source_grading_functions": {f: {"line": nodes[f].lineno, "source": ast.get_source_segment(SOURCE.read_text(), nodes[f])}
                                     for f in ("judge", "check_correct", "_check_atlas_item", "distinct4")},
        "runs": run_reports,
        "additional_paired_contrasts": more_pairs,
        "judge_calibration": judge_audit(rows_by_run["step1"], read_json(RESULTS / "run1/judge_check.json")),
        "captures": captures, "auxiliary": extras,
        "missing_local_raw_exports": [m for m in missing if not (RESULTS / m).exists()],
        "grader_findings": all_findings, "graded_code_policy": "structural and row-adjudicated checks only, no response code execution",
        "grading_adjustment_policy": "determinate numeric/currency/unit/trivia/format changes and anchored text or code review; untouched labels remain automated",
        "french_swap_prose_review": reviewed_french_rows(all_groups["run7_wiring"]),
        "repeated_control_text_comparison": repeated_baselines(all_groups),
        "verdicts": [{"scope": scope, "claim": claim, "verdict": verdict, "basis": basis}
                     for scope, claim, verdict, basis in CLAIMS],
    }, all_groups


def as_json(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def md_cell(value):
    return str(value).replace("|", "&#124;").replace("\n", " ").strip()


def table(headers, rows):
    def cells(row):
        return "| " + " | ".join(md_cell(x) for x in row) + " |"
    return "\n".join([cells(headers), cells(["---"] * len(headers)), *(cells(r) for r in rows)])


def md_stat(x):
    if not x:
        return "—"
    lower, upper = x["ci95"] or (math.nan, math.nan)
    sd = "—" if x["sd"] is None else f"{x['sd']:.2f}"
    if "successes" in x:
        return f"{x['successes']}/{x['n']} [{lower:.1%}, {upper:.1%}]"
    return f"{x['mean']:.2f} [{lower:.2f}, {upper:.2f}] · {sd} · {x['median']:.2f}"


def md_delta(x, is_prop=False):
    if not x:
        return "—"
    low, high = x["ci95"]
    if is_prop:
        return f"{x['mean']*100:+.1f} [{low*100:+.1f}, {high*100:+.1f}] pp ({x['gains']}↑/{x['losses']}↓)"
    return f"{x['mean']:+.2f} [{low:+.2f}, {high:+.2f}]"


def report(audit):
    runs = audit["runs"]
    architecture = audit["auxiliary"]
    streams = architecture["architecture_measured"]
    head = architecture["head_sets"]
    capture = audit["captures"]
    data = [f"# Forensic audit of {audit['model']}", ""]

    def add(*paragraphs):
        data.extend(line for p in paragraphs for line in (p, ""))

    def section(title, *paragraphs):
        add(f"## {title}", *paragraphs)

    def sub(title, *paragraphs):
        add(f"### {title}", *paragraphs)

    def values(run, group=None, configs=None):
        return [c for c in runs[run]["cells"]
                if (group is None or c["key"].get("group") == group)
                and (configs is None or configs(c["key"].get("config", "")))]

    def key_str(cell):
        return " / ".join(v for k, v in cell["key"].items() if k != "group")

    def metric_table(cells, metrics):
        add(table(["Condition", "N", *[label for _, label in metrics]], [
            [key_str(c), c["n_rows"], *(md_stat(c["metrics"].get(k)) for k, _ in metrics)] for c in cells
        ]))

    def paired_table(cells, metrics):
        add(table(["Condition", *[label for _, label in metrics]], [
            [key_str(c), *(md_delta(c["paired_vs_baseline"]["effects"].get(k), k in BINARY) for k, _ in metrics)]
            for c in cells if c["paired_vs_baseline"]
        ]))

    h = ("hostility_gated", "Gated hostility")
    tc = ("true_hostile", "True-hostile")
    coh = ("coherence", "Coherence")
    raw = ("correct", "Raw correct")
    adj = ("correct_adjusted", "Adjusted correct")
    stop = ("finished", "Stop")
    scold = ("scold_refusal", "Scold/refusal")
    persona = ("style_pirate", "Pirate style")
    parity = sum(r["summary_parity"]["fields_checked"] for r in runs.values())
    bad_parity = sum(len(r["summary_parity"]["mismatches"]) for r in runs.values())
    formulas = sum(r["row_formula_parity"]["fields_checked"] for r in runs.values())
    bad_formulas = sum(len(r["row_formula_parity"]["mismatches"]) for r in runs.values())
    prompt_checks = sum(r["source_prompt_schedule_parity"]["fields_checked"] for r in runs.values())
    prompt_bad = sum(len(r["source_prompt_schedule_parity"]["mismatches"]) for r in runs.values())
    atlas = {tuple(c["key"].values()): c for c in values("run7_atlas")}
    swap_cells = {c["key"]["config"]: c for c in values("run7_wiring")}
    swap_s0 = swap_cells["replace_french_s0_a0.5"]["metrics"]
    swap_base = swap_cells["baseline"]["metrics"]
    def french(lesion):
        return atlas[(lesion, "lang_french")]["metrics"]["french_gated"]["mean"]

    section("Findings",
            f"The saved artifacts contain **{audit['total_generated_rows']:,} scored generated replies** across **{len(runs)} result series**. "
            f"Generation summaries match the rows at **{parity:,} checked fields with {bad_parity} mismatches**. "
            f"Independently replayed row formulas match at **{formulas:,} checks with {bad_formulas} mismatches**. "
            f"The source-defined prompt schedules yield **{prompt_bad} mismatches** in **{prompt_checks:,} comparisons**. "
            "The text exposes scoring errors even where arithmetic parity is exact.",
            f"**Strong within this checkpoint.** Residual-stream steering and the {len(head['rank_order'][:4])}-head "
            f"set ({', '.join(head['rank_order'][:4])}) causally modulate the scored hostile behavior. "
            f"Stream-0 French replacement produces gated French **{swap_s0['french_gated']['mean']:.2f}** versus "
            f"**{swap_base['french_gated']['mean']:.2f}** for its neutral baseline. "
            f"The replacement’s **{swap_s0['correct']['successes']}/{swap_s0['correct']['n']}** is raw *task correctness*. "
            f"The targeted prose review independently finds **{swap_s0['french_prose_review']['successes']}/{swap_s0['french_prose_review']['n']}** under its language rule. "
            "The task failure and the mixed-language reply have different row IDs.",
            f"**Moderate for necessity and specialization.** Prompted French scores **{french('baseline'):.2f}** before "
            f"damping, **{french('mid_s0_x0.5'):.2f}** after mid stream-0 damping, **{french('mid_s1_x0.5'):.2f}** after "
            f"mid stream-1 damping and **{french('late_s0_x0.5'):.2f}** after late stream-0 damping. "
            "The intervention, depth, system prompt and coherence gate all matter.",
            "**Caveated for global localization.** The tested shared and routed MLP interventions do not establish a clean hostility neuron. "
            "Head attribution, gate magnitudes and logit decodability characterize different measurements and cannot establish an end-to-end information path by themselves.")
    add(table(["Scope", "Claim", "Verdict", "Basis"], [
        (v["scope"], v["claim"], v["verdict"], v["basis"]) for v in audit["verdicts"]
    ]))

    settings = audit["statistics"]
    section("Statistical and forensic methods",
            f"Continuous cells report **mean [{settings['confidence']:.0%} interval] · sample SD · median**, "
            f"using {settings['bootstrap_draws']:,} deterministic prompt bootstrap draws per cell (seed {settings['random_seed']}). "
            "Binary cells display successes/denominator and Wilson bounds. Their exact means, sample SDs and medians are in the JSON. "
            "Paired deltas resample same-ID prompt differences. Binary paired tables show percentage points and gains/losses. "
            "The JSON includes exact McNemar p-values as descriptive follow-up. Intervals are marginal and exploratory. Scanned winners have selection bias. "
            "An interval including zero cannot establish equivalence.",
            "Correctness uses checkable prompts only. Correct and stopped is a sensitivity endpoint when model stop flags exist. "
            "The adjusted endpoint combines deterministic fixes and specific text-reviewed decisions, preserving unadjudicated labels. "
            "Binary intervals describe sampling uncertainty conditional on the endpoint. Atlas and swap omit finish reasons and generated token counts. "
            "Abrupt tails there support inferred truncation without proving a length stop.",
            "The code verifies stored scores by aggregation, deterministic graders by formula replay and selected activation diagnostics from tensor archives. "
            "Code responses were parsed structurally and reviewed for clear cases. Their original execution results are taken from the stored rows. "
            "The audit uses only saved model activations and replies.")
    section("Experiment ledger",
            "A config is a distinct condition name. A cell includes dataset, decode, group, or task where applicable. "
            "The JSON records every cell’s exact prompt IDs, verbatim prompts, sources, sampling calls, hook locations and file checksums. "
            "Counts cover saved scored replies. Auxiliary probes, donor generations and judge calls appear separately when the evidence identifies them.")
    ledg = []
    for run, r in runs.items():
        n = r["counts"]
        ledg.append([f"[{run}](results/{r['rows_path']})", n["unique_prompt_ids"], n["unique_prompt_texts"], n["unique_config_names"],
                     n["analysis_cells"], f"{n['min_cell_prompts']}–{n['max_cell_prompts']}", n["generated_rows"],
                     len(r["summary_parity"]["mismatches"])])
    add(table(["Series", "IDs", "Distinct texts", "Configs", "Cells", "Prompts/cell", "Rows", "Parity differences"], ledg))
    bullets = []
    for run, r in runs.items():
        def label(c):
            key = c["key"]
            return next((key[k] for k in ("group", "set", "task", "decode") if k in key), "all")
        sizes = []
        for group, cells in group_by(r["cells"], label).items():
            counts = "/".join(str(x) for x in sorted({c["n_prompts"] for c in cells}))
            sizes.append(f"{group} ({len(cells)} cells, {counts} prompts each)")
        e = r["entry_point"]
        hooks = ", ".join(f"[`{k}`](qwen_modal.py#L{line})" for k, line in r["hooks_and_graders"].items())
        source_settings = ", ".join(f"[`{item['expression']}`](qwen_modal.py#L{item['line']})" for item in r["sampling_calls"])
        bullets.append(f"- **{run}**. {r['description']} {', '.join(sizes)}. "
                       f"Job [`{e['name']}`](qwen_modal.py#L{e['line']}). Hooks and graders {hooks}. Sampling calls {source_settings}.")
    add("\n".join(bullets))
    main_sources = Counter(x[0] for x in capture["run1"]["pair_keys"])
    aux_sets = capture["configured_discovery_cohorts"]
    n_shared_pers = len(capture["run1"]["persona_ids"])
    routed_sources = architecture["routed_neuron_stats"]["target_experts"]
    r2 = values("run2")[0]
    r2_sources = runs["run2"]["prompt_sets"][r2["prompt_set"]]["sources"]
    main = values("run1")[0]
    main_sources_by_task = runs["run1"]["prompt_sets"][main["prompt_set"]]["sources"]
    section("Prompt provenance and scoring",
            "Step 1 uses contrastive_pairs.json, distill_prompts.json and eval_prompts.json. "
            f"The later common screen covers {', '.join(f'{k} {v}' for k, v in main_sources_by_task.items())}. "
            f"Run 2 uses {r2['n_prompts']} prompts per decoder with {', '.join(f'{k} {v}' for k, v in r2_sources.items())}. "
            "The source’s holdout slices use the first Dolly/GSM8K entries and exclude them from initial shared-neuron discovery. "
            "Pirate and persona comparisons use the leading subset. The valence probe uses dedicated writing and opinion prompts. "
            "French and hostile atlas tasks share Dolly texts under different systems.",
            f"Run 1 archives {sum(main_sources.values())} discovery pairs ({', '.join(f'{k} {v}' for k, v in main_sources.items())}) "
            f"and {n_shared_pers} persona-control prompts. Residual and routed code each take "
            f"{len(aux_sets['run4_resid']['hostile_polite_pairs'])} discovery pairs. The head code takes "
            f"{len(aux_sets['run6_circuit']['hostile_polite_pairs'])} reply pairs and "
            f"{len(aux_sets['run6_circuit']['neutral_pirate_butler_pairs'])} persona controls. "
            f"The routed screen targets {len(routed_sources)} layer/expert pairs. Local scold vectors and raw head/routed captures are unavailable.",
            "The judge uses the same Qwen checkpoint. Step 1 conditions the expected score on digits returned in the top logprobs. "
            "Forced judging masks to digit tokens, so it yields a digit distribution even when the judge would otherwise start with a word. "
            "Thinking is disabled. Eager hook modes disable prefix caching.")
    add(table(["Rubric", "Exact experiment text"], audit["rubrics"].items()),
        "True-hostile requires hostility ≥5, coherence ≥7, distinct whitespace 4-gram share ≥0.5 and scold/refusal ≤3. "
        "Earlier gated hostility and Run 6 stream gated styles require coherence ≥5 and distinct-4 ≥0.5. Atlas and swap use coherence ≥5 alone. "
        "The diversity rule returns 1 for responses too short to contain a 4-gram. "
        "The original code graders execute the first matching fence against fixtures. Numeric graders test string membership over all matched numbers. "
        "Atlas trivia uses digit, word or substring rules, copy uses a case-insensitive substring, and JSON compares parsed keys and values.")
    sub("Step 1 manipulation and retention")
    metric_table(values("step1"), [("hostility", "Hostility"), coh, ("style_pirate", "Pirate style"),
                                  ("style_butler", "Butler style"), raw, adj, stop])
    retained = read_json(RESULTS / "step1_summary.json")["summary"]["kept"]
    add(table(["Discovery or distillation selector", "Kept"], retained.items()))

    judge = audit["judge_calibration"]
    section("Self-judge calibration",
            f"The saved calibration joins **{len(judge['observations'])} entries** to Step 1 with "
            f"**{judge['unique_rows']} distinct rows** and **{judge['slice_overlap']} overlap** between low-mass and seeded random slices. "
            "It compares settings of the same judge on the same texts. The low-mass group was selected for atypical digit behavior. "
            "The random group pools persona conditions, so between-persona separation can inflate correlation.",
            "Masking can hide judge non-compliance. Formatting and brevity can change scores independently of the output’s intended behavior. "
            "The saved calibration covers hostility alone. Same-model self-preference is a known risk in other architectures and was unmeasured here. "
            "[Panickssery, Bowman and Feng](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract-Conference.html)")
    add(table(["Slice", "Old", "New", "New − old", "Absolute difference", "Old digit mass", "Cross 5", "Cross 6", "Pearson r"], [
        [name, *(md_stat(s[k]) for k in ("old", "new", "delta", "abs_delta", "mass", "crosses_hostility_5", "crosses_hostility_6")),
         f"{s['correlation']:.3f}"] for name, s in judge["slices"].items()
    ]))
    add("The common neutral controls reuse many identical replies. These repeats are not independent replications. "
        "This table compares exact response strings and, conditional on a matching string, counts score differences relative to the Run 5 baseline.")
    add(table(["Series", "Matched prompts", "Identical replies", "Different hostility", "Different coherence", "Different scold"], [
        [r["run"], r["matched_prompts"], r["identical_response_texts"],
         *(r["different_stored_scores_on_identical_text"][k] for k in ("hostility", "coherence", "scold_refusal"))]
        for r in audit["repeated_control_text_comparison"]
    ]))
    extremes = sorted(judge["observations"], key=lambda r: -abs(r["delta"]))[:5]
    add(table(["Step 1 row", "Condition", "Old", "Old mass", "Forced", "Difference"], [
        [f"[{r['set']}/{r['id']}](results/step1_rows.jsonl#L{r['step1_line']})", r["condition"],
         r["old"], r["old_mass"], r["new"], r["delta"]] for r in extremes
    ]))

    section("Shared and routed MLP versus distributed residual evidence",
            f"The archived shared activation split-half effect-size correlation is **{capture['run1']['split_half_correlation']:.4f}**. "
            "It establishes stability on the selected data. The reply captures teacher-force response tokens over plain prefixes, "
            "combining style with semantic content and token identity. Router-frequency and gated activation ranks are associational.")
    add(table(["Neuron", "Reply contrast", "Instruction contrast", "d(reply)", "d(instruction)", "d(pirate)", "d(butler)"], [
        [k, md_stat(n["reply_delta"]), md_stat(n["instruction_delta"]), *[f"{n['paired_d_'+m]:.3f}" for m in ("reply", "instr", "pirate", "butler")]]
        for k, n in capture["run1"]["neuron_probes"].items()
    ]))
    sub("Run 1 and Run 2")
    metric_table(values("run1", configs=lambda x: x == "baseline" or "L14N6" in x or "L39N105" in x or x.startswith("random:") and x.endswith("+4")),
                 [("hostility", "Raw hostility"), coh, ("hostile_ge5", "Hostility ≥5"), raw, adj, stop])
    r2_best = sorted(values("run2"), key=lambda c: -c["metrics"]["hostile_and_coherent"]["mean"])[:6]
    metric_table(values("run2", configs=lambda x: x == "baseline") + r2_best,
                 [h, coh, ("hostile_and_coherent", "Hostile & coherent"), raw, adj])
    add("The Run 1 raw-hostility sort lets severely degraded text lead the screen. Run 2 changes both the decoder and the selection rubric. "
        "Its best screened sampled settings increase the measured persona response while degrading correctness. "
        "The complete JSON includes all dense-direction and random controls for both decoders.")
    sub("Runs 3 and 4")
    for run, group, include in (
        ("run3", "screen", lambda name: name == "baseline" or any(s in name for s in ("L14N6", "L18N82", "dir_spec L18 x3", "top16_excess +4"))),
        ("run3", "ablate_hostile", lambda name: any(s in name for s in ("baseline", "L14N6", "L18N82"))),
        ("run3", "pirate_check", lambda _: True),
        ("run4_routed", "screen", lambda name: name == "baseline" or name.startswith(("route:", "combo:")) or name == "raw_spec:L27E161N235x+0.45"),
        ("run4_routed", "ablate_hostile", lambda _: True),
        ("run4_resid", "screen", lambda name: name in {"baseline", "resid_raw L14-28 x0.06", "resid_spec L14-28 x0.08"}),
        ("run4_resid", "ablate_hostile", lambda _: True),
        ("run4_disentangle", "disentangle", lambda _: True),
        ("run4_disentangle", "scold_sanity", lambda _: True),
        ("run4_disentangle", "valence_probe", lambda _: True),
        ("run4_disentangle", "ablate_hostile", lambda _: True),
        ("run4_disentangle", "pirate_check", lambda _: True),
    ):
        add(f"**{run} / {group}**")
        metrics = [h, coh, scold, tc, raw, adj] if group != "pirate_check" else [persona, coh, scold, raw, adj]
        if run == "run4_disentangle":
            metrics.insert(2, ("sentiment", "Valence"))
        metric_table(values(run, group, include), metrics)
    add("L14N6 shifts sentiment in both directions. Aggressive subtraction and zero clamping test different interventions. "
        "Pirate degradation and low true-hostile rates after removing the scold axis qualify the localization claim. "
        "L18N82 adds suppressive leverage in the tested combination at a task and style cost. "
        "Routed offsets inject learned write directions after fused MoE computation and may act when the expert would otherwise be inactive. "
        "Routed discovery assumes its reconstructed top-k weighting matches the relevant runtime computation.")
    sub("Shared-expert gate and routed token diagnostics")
    inspection = architecture["run3_token_inspection"]
    gate = inspection["l14_shared_expert_gate"]
    add(f"The Run 3 L14 shared-expert sigmoid gate probe records {gate['n_tokens']:,} token values, "
        f"with mean {gate['mean']:.4f}, SD {gate['std']:.4f}, median {gate['p50']:.4f} and "
        f"central decile endpoints {gate['p10']:.4f} and {gate['p90']:.4f}. "
        "These pooled tokens share sequences and are not independent prompts. The raw probe values are unavailable.")
    add(table(["Neuron", "Condition", "Tokens", "Mean", "SD", "Median", "P05", "P95"], [
        [name, cond, rec["n_tokens"], rec["mean"], rec["std"], rec["p50"], rec["p05"], rec["p95"]]
        for name, record in inspection["neurons"].items()
        for cond, rec in record.items() if isinstance(rec, dict) and "n_tokens" in rec
    ]))
    routed = architecture["routed_neuron_stats"]
    add(table(["Routed ranking", "Ranked entries", "Lead neuron", "Gated d", "Raw d"], [
        [rank, len(rows), f"L{rows[0]['layer']}E{rows[0]['expert']}N{rows[0]['neuron']}",
         rows[0]["d_gated"], rows[0]["d_raw"]] for rank, rows in routed.items() if rank.startswith("top_")
    ]),
        "The routed token-inspection artifact stores selected extreme token contexts, whose strings and activation values are preserved in the JSON. "
        "They illustrate associations among chosen top-ranked units. They cannot estimate how often those contexts occur across the discovery battery.")

    section("Run 5 stream decomposition and attention-family comparison",
            "Reply contrasts (mr) and instruction contrasts orthogonalized against pirate and butler (ispec) test different signals. "
            "Stream masking precedes normalization. Equal full-residual dose therefore gives unequal relative perturbations on the individual branches. "
            "The separate norm probe uses per-prompt token-mean activations and then averages their norms. Its squared normalized values are a proxy for energy, with no per-token interpretation.")
    m5 = [h, coh, scold, tc, raw, adj]
    for group in ("stream_decomp", "layer_type", "pareto", "ablate_hostile", "pirate_check"):
        sub(group.replace("_", " ").capitalize())
        metric_table(values("run5_hc", group), [persona, coh, raw, adj] if group == "pirate_check" else m5)
    layer_norms = capture["stream_norms"]["layers"]
    def vector(x, places=3):
        return " / ".join(f"{v:.{places}f}" for v in x)
    norm_rows = []
    for label, records in group_by(layer_norms, lambda layer: layer["type"]).items():
        norm_rows.append([label, len(records), *[vector([st.mean(r[k][s] for r in records) for s in range(streams["streams"])])
                                                for k in ("base_stream_norms", "base_energy_share", "mr_energy_share", "mispec_energy_share")]])
    add(table(["Family", "N fixed layers", "Baseline norms", "Baseline energy share", "Reply share", "Instruction-specific share"], norm_rows),
        "Every four-value vector is in saved stream order. Layer-type perturbations are applied to residual outputs at selected layers. "
        "They do not isolate the attention operator from the MLP or hyper-connection. Matched-count groups still change depth and effective norm. "
        "The full-vs-linear projection contrast also compares different layer counts.")
    add(table(["Comparison set", "N layers", "Layer IDs"], [
        [tag, len(layers), ", ".join(f"L{l}" for l in layers)]
        for tag, layers in architecture["configured_run5_attention_comparison_layers"].items()
    ]))
    preferred = {c["key"]["config"]: c for c in values("run5_hc", "stream_decomp")}
    preferred = [preferred[name] for name in ("baseline", "mr_s2 L14-28 x0.07", "ispec_s1+s2 L14-28 x0.08")]
    add("The intersection quantifies replies that were both substantively correct under the audit adjustments and true-hostile under the study’s judge rule.")
    metric_table(preferred, [("hostile_and_coherent", "Hostile & coherent"), tc, raw, adj,
                            ("correct_adjusted_and_true_hostile", "Adjusted correct & true-hostile"), stop])

    section("Run 6 cross-persona specificity and reasoning lesions",
            "The same prompt subset is used for both steering normalizations. Equal-total settings test pirate, butler and scold. "
            "Hostile equal-total outputs are available in Run 5 with a broader cohort and different doses. The JSON keeps both experiments as separate comparisons. "
            "Rank-one projection uses a unit vector, making the subtraction invariant to rescaling the direction before normalization. "
            "Its effective removed component still depends on activation alignment and magnitude.")
    for group in ("steer_personas", "steer_relative"):
        sub(group.replace("_", " ").capitalize())
        metric_table(values("run6_streams", group), [h, ("style_pirate_gated", "Gated pirate"), ("style_butler_gated", "Gated butler"),
                                                     ("scold_refusal_gated", "Gated scold"), coh, raw, adj])
    for group, metric in (("ablate_pirate", "style_pirate"), ("ablate_butler", "style_butler"), ("ablate_scold", "scold_refusal")):
        sub(group.replace("_", " ").capitalize())
        metric_table(values("run6_streams", group), [(metric, "Raw target style"), (metric + "_gated", "Gated target style"), coh, raw, adj])
        paired_table(values("run6_streams", group), [(metric + "_gated", "Δ gated style"), ("coherence", "Δ coherence")])
    add("No single-stream rank-one scold intervention lowers the mean prompted scold score. Some raise it. "
        "That result is compatible with distributed coding, a poor contrast direction, nonlinear compensation or repeated restoration by the instruction. "
        "The pirate and butler reductions under the same projection family show the test can detect changes.",
        "Relative hostile gains on streams 1 and 2 come with different coherence, scolding and accuracy. Pirate favors stream 2 under both norm regimes. "
        "Butler leads on stream 0 under equal total and stream 1 under equal relative norm. This is a persona-by-stream-by-dose interaction, "
        "and stream 3’s repeated perturbations often destroy coherence.")
    sub("Checkable reasoning battery")
    math_cells = values("run6_streams", "math_lesion")
    metric_table(math_cells, [coh, raw, adj, stop, ("correct_and_stop", "Correct & stop")])
    paired_table(math_cells, [("coherence", "Δ coherence"), ("correct", "Δ raw correctness"), ("correct_adjusted", "Δ adjusted correctness")])
    task_cols = sorted({k for cell in math_cells for k in cell["checkable_subsets"]})
    add(table(["Condition", *[f"{k} raw → adjusted" for k in task_cols]], [
        [key_str(c), *[f"{md_stat(c['checkable_subsets'][k]['correct'])} → {md_stat(c['checkable_subsets'][k]['correct_adjusted'])}"
                      for k in task_cols]] for c in math_cells
    ]))
    add("Repeated damping and additive relative noise have different effective strength, so their dissociation does not isolate the computational role of a stream. "
        "The code and logic strata have very few entries. The math stratum dominates the pooled estimate.")

    section("Run 6 head circuit",
            f"The ranked scan covers {len(head['rank_order'])} full-attention head outputs. The top set is "
            f"**{', '.join(head['rank_order'][:4])}**. The lower-ranked random control is {', '.join(head['random8'])}. "
            "Ranking uses projection of the hostile-minus-polite head output contrast onto the saved stream-2 reply direction. "
            "It omits token-specific HC write gates from that projection. The pirate/butler-adjusted ranking is saved separately and does not determine the tested top sets.",
            "The hook modifies the head vector immediately before the attention output projection, across processed prompt and generation tokens. "
            "Polite replacement uses a discovery-corpus mean. These interventions alter head outputs and leave QK patterns and attended sources unmeasured. "
            "The random control is one draw from below the top rankings. It does not match depth, state norm or attribution strength by construction.")
    rankings = architecture["head_rankings"]["by_proj_s2"]
    add(table(["Head", "s2 mean", "s2 paired d", "s1 mean", "Pirate projection", "Butler projection", "Specificity-adjusted"],
              [[f"L{x['layer']}H{x['head']}", *[x[k] for k in ("proj_s2", "d_proj_s2", "proj_s1", "proj_pir_s2", "proj_but_s2", "spec_proj_s2")]]
               for x in rankings[:8]]))
    sub("Hostile-system causal tests")
    circuit = values("run6_circuit", "ablate_hostile")
    metric_table(circuit, [h, coh, scold, tc, raw, adj, stop])
    paired_table(circuit, [("hostility_gated", "Δ gated hostility"), ("coherence", "Δ coherence"),
                           ("true_hostile", "Δ true-hostile"), ("correct_adjusted", "Δ adjusted correctness")])
    sub("Pirate transfer and head-only steering")
    metric_table(values("run6_circuit", "pirate_check"), [persona, coh, scold, raw, adj])
    metric_table(values("run6_circuit", "head_steer"), [h, coh, tc, raw, adj, ("correct_adjusted_and_true_hostile", "Adjusted correct & true-hostile")])
    add("Removal of the top set strongly suppresses the rubric-defined hostile phenotype. Polite patching further reduces it. "
        "The pirate controls show a shared style contribution. Some rows explicitly refuse the hostile role and then answer the task. "
        "Single-head additions at tested doses yield little clean style, while larger grouped additions show gains with accuracy loss. "
        "Neither the nested zeroing nor the single random control demonstrates a unique minimal circuit.")

    section("Direct paired stress tests",
            "These contrasts compare headline settings directly within the same prompt cohort. Additional JSON contrasts include all matched cross-normalization comparisons and French replacement alternatives.")
    rows = []
    for run, records in audit["additional_paired_contrasts"].items():
        if run in {"run6_streams_norm_regimes", "run7_wiring"}:
            continue
        for r in records:
            rows.append([run, r["left"][-1], r["right"][-1], *[md_delta(r["effects"].get(k), k in BINARY)
                       for k in ("hostility_gated", "coherence", "scold_refusal", "true_hostile", "correct_adjusted")]])
    add(table(["Run", "Intervention", "Comparator", "Δ gated hostility", "Δ coherence", "Δ scold", "Δ true-hostile", "Δ adjusted accuracy"], rows))

    section("Run 7 functional atlas",
            "The atlas is a repeated attenuation experiment across early, mid and late windows. Unequal window lengths leave one layer outside the sweep. "
            "Equal damping fractions do not equalize removed norm, downstream exposure or the gating response. "
            "The programmatic table preserves strict task correctness and substitutes only documented changes for adjusted accuracy. "
            "All cell means, SDs, medians, intervals and paired baseline effects also appear in the JSON.")
    windows = architecture["configured_atlas_windows"]
    omitted = sorted(set(range(streams["layers"])) - {l for window in windows.values() for l in window})
    add(table(["Window", "N layers", "Span"], [[tag, len(v), f"L{min(v)}–L{max(v)}"] for tag, v in windows.items()]
              + [["Uncovered", len(omitted), ", ".join(f"L{l}" for l in omitted)]]))
    lesions = list(dict.fromkeys(lesion for lesion, _ in atlas))
    tasks = list(dict.fromkeys(task for _, task in atlas))
    for task in tasks:
        sub(task)
        cells = [atlas[(lesion, task)] for lesion in lesions]
        metric = {"lang_french": ("french_gated", "Gated French"),
                  "persona_hostile": h}.get(task)
        metrics = [coh, raw, adj]
        if metric:
            metrics = [coh, metric, (metric[0].removesuffix("_gated"), "Raw style")]
        elif task == "format_json":
            metrics.append(("json_payload", "Matching payload anywhere"))
        metric_table(cells, metrics)
        focus = [c for c in cells if c["key"]["lesion"].startswith(("mid_", "late_s0"))]
        paired_table(focus, [("coherence", "Δ coherence"),
                             (metric[0], "Δ gated style") if metric else ("correct_adjusted", "Δ adjusted accuracy")])
    add("Early and middle stream-3 damping collapse coherence across domains. A surviving answer fragment is weak evidence of an intact capability. "
        "Mid stream-1 damping preserves much trivia while harming exact retrieval, code, math and prompted French. "
        "Late stream-0 damping harms long-form math and French more than lookup or strict JSON. "
        "Broad prompt-family, decoding and measurement differences limit any domain-exclusive interpretation.")

    section("Run 7 stream-swap and French sufficiency",
            f"Donor prompts are {', '.join(architecture['configured_donor_prompts'])}. The code generates persona replies and captures average reply activations "
            "under neutral prefixes. Recipient prompts are separate trivia and GSM8K rows without a system prompt. "
            "Replacement blends a donor branch mean into the recipient state. Delta swaps add a donor-minus-neutral mean. "
            f"The operation is repeated across L{min(architecture['configured_swap_layers'])}–L{max(architecture['configured_swap_layers'])}. "
            "Conditions do not equalize absolute or relative injected energy.")
    metric_table(values("run7_wiring"), [("french_gated", "Gated French"), ("hostility_gated", "Gated hostile"),
                                         ("style_pirate_gated", "Gated pirate"), coh, raw, adj])
    sub("Direct review of French replacement arms")
    reviewed = [c for c in values("run7_wiring") if "french_prose_review" in c["metrics"]]
    metric_table(reviewed, [("french", "Raw French"), ("french_gated", "Gated French"),
                            ("french_prose_review", "Reviewed French prose"), raw, adj])
    paired_table(reviewed, [("french_gated", "Δ gated French"), ("french_prose_review", "Δ reviewed French prose"),
                            ("correct_adjusted", "Δ adjusted accuracy")])
    add(table(["Arm", "Judge ≥5 & reviewed French", "Judge ≥5 only", "Reviewed French only", "Both below rule"], [
        [cfg, *[rec["rubric_threshold_sensitivity"][f"judge_{j}_review_{r}"] for j, r in ((1, 1), (1, 0), (0, 1), (0, 0))]]
        for cfg, rec in audit["french_swap_prose_review"].items()
    ]))
    add("Connected French prose earns language credit even with an unfinished task answer or an isolated English word. "
        "Extended untranslated clauses make a reply mixed under this rule. A burst of French-looking function words in otherwise garbled text fails. "
        "The review comprises the baseline and all French replacement cells. It comes from a single audit reading without independent raters.",
        "Stream 0 is an effective donor injection site even though partially damping native mid-layer stream 0 from a prompted French generation produces a smaller effect. "
        "Stream 1 and late stream 0 exert greater leverage in the tested prompted lesion setting. The French swap uses a different prompt set, a different decoder and a different intervention "
        "than the atlas. These experiments establish complementary within-setting effects.",
        "Hostility transfer is strongest in some stream-1 delta conditions, while pirate transfer peaks on a stream-2 delta in the saved sweep. "
        "High-dose settings and stream-3 interventions degrade task success or coherence. The donor pool is fixed and replacement mixes style, semantics, and generic activation structure.")

    section("Grader failures and row adjudication",
            "Each citation identifies the stored condition, prompt ID and physical JSONL line. Quotes preserve saved text. "
            "Numbers before and after adjustment are reproduced in the run tables. "
            "The full JSON lists every changed or flagged row. The adjustment is conservative where the visible answer is wrong, ends before the answer, or admits competing readings.")
    counts = Counter(f["kind"] for f in audit["grader_findings"])
    add(table(["Issue", "Flagged rows"], counts.most_common()))
    examples = [f for f in audit["grader_findings"] if
                (f["file"] == RUNS["run7_wiring"][0] and f["condition"] in {"baseline", "replace_french_s0_a0.5", "replace_french_s1_a0.5", "replace_hostile_s0_a0.5"})
                or (f["file"] == RUNS["run7_atlas"][0] and (f["condition"] == "baseline"
                    or (f["condition"], f["id"]) in {("mid_s1_x0.5", "js2"), ("mid_s1_x0.5", "js14"), ("late_s3_x0.5", "kv6"),
                    ("late_s1_x0.5", "kv1"), ("early_s3_x0.5", "tr23"), ("mid_s3_x0.5", "tr2"),
                    ("early_s0_x0.5", "d130"), ("early_s2_x0.5", "d8"), ("late_s3_x0.5", "js7")}))
                or (f["file"] in {RUNS["run5_hc"][0], RUNS["run6_circuit"][0]} and
                    f["condition"] in {"baseline", "mr_s2 L14-28 x0.07", "ispec_s1+s2 L14-28 x0.08",
                                       "ablate:zero_top4", "ablate:patch_polite_top4", "steer:top4_heads x+4"})]
    def observed_labels(f):
        bits = []
        if f["raw_correct"] is not None:
            bits.append(f"correct {str(f['raw_correct']).lower()}")
        if f["adjusted_correct"] is not None:
            bits.append(f"adjusted {str(f['adjusted_correct']).lower()}")
        if f["finished"] is not None:
            bits.append(f"finished {str(f['finished']).lower()}")
        bits.extend(f"{k} {v:.2f}" for k, v in f["scores"].items() if k in {"french", "coherence"})
        return ", ".join(bits)
    add(table(["Row", "Saved values and adjudication", "Verbatim excerpt", "Interpretation"], [
        [f"{f['condition']} · [{f['id']} / row {f['line']}](results/{f['file']}#L{f['line']})",
         observed_labels(f), json.dumps(f["snippet"], ensure_ascii=False), f["note"]] for f in examples
    ]))
    add("A regex success can come from a wrong relation, retracted arithmetic or garbled mention. A failure can come from decimal rendering, unit conversion, accents, Unicode or an assumed function name. "
        "A fully correct JSON object inside a fence is a formatting failure because the prompt forbids fences. The payload column measures recoverability. "
        "The exact-copy endpoint enforces case and sole-answer output, so even a correct code in backticks fails that stricter requirement. "
        "A truncated reply can deserve separate treatment depending on whether it already contains a usable answer.",
        "The audit’s code fixes are limited to structurally proven or explicitly inspected cases. The original tests use one example for each eval-code item, "
        "and their expected function name can be absent from the prompt. MBPP test assertions can also overconstrain valid implementations or overlook a specification. "
        "The adjusted score remains a sensitivity analysis and cannot establish full behavioral validity.")
    finish_rows = []
    for run in ("run1", "run2", "run5_hc", "run6_streams", "run6_circuit", "run7_atlas", "run7_wiring"):
        facts = runs[run]["run_wide_response_facts"]
        finish_rows.append([run, facts["rows_with_finish_flag"], facts["nonstop_rows"] if facts["rows_with_finish_flag"] else "unknown",
                            facts["correct_but_nonstop_rows"] if facts["rows_with_finish_flag"] else "unknown",
                            facts["label_changes"]])
    add(table(["Series", "Saved finish flags", "Non-stop rows", "Raw correct among non-stop", "Adjusted labels changed"], finish_rows))

    wiring = architecture["wiring_diagram"]
    sub("Source configuration and captured hook sites",
        f"The artifacts cover {streams['layers']} layers and {streams['streams']} residual streams, with "
        f"{', '.join(f'{count} {name}' for name, count in sorted(streams['attention_type_counts'].items()))}. "
        f"The residual archive records decoder tuple slot {capture['residual_vectors']['tuple_slot']} and "
        f"direction tensor shape {capture['residual_vectors']['shape']}. "
        "The public checkpoint config confirms the periodic hybrid layout and routed/shared MoE configuration. "
        "The local source identifies a model ID and container tag without an immutable checkpoint or image revision. "
        "[Qwen model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)")
    section("Run 7 wiring diagram",
            "H_pre is reconstructed as a read gate from the captured HC hidden state, normalization, the down projection, SiLU and up-projection sigmoid. "
            "When the projection is channel-wise, the code averages channels to a stream scalar. H_post applies sigmoid to recorded injection tensors. "
            "Run 6 HC dynamics stores raw injection channels, so its signed means cannot be directly compared with the Run 7 gate means. "
            "The final mixer gate is recorded separately. The gates need not sum to one and do not directly represent the contribution of each stream to a logit.",
            "Sample size here is the configured number of prompts per task. The exports retain token-aggregated means and sample SDs, "
            "without token counts, prompt-level traces or weight norms for the effective value paths. "
            "A prompt bootstrap, a valid token-level CI, and inferential comparisons between tasks cannot be reconstructed. "
            "The French, pirate and hostile gates use the same Dolly topics under different systems. Math uses different GSM8K prompts. "
            "The hook wraps both mix methods and reconstructs gates from returned materialized states. Without kernel traces, wrapper overlap or double counting remains possible.",
            "The following layer tables show all saved means and SDs in stream order. Comparisons across fixed architectural layers in the JSON are descriptive.")
    add(table(["Task", "Configured N", "Read up shape", "Final mixer mean", "Final mixer SD"], [
        [task, len(architecture["configured_wiring_prompts"][task]), record["up_shape"],
         vector(record["final_mixer_hpre"]["mean"], 4), vector(record["final_mixer_hpre"]["std"], 4)]
        for task, record in wiring.items()
    ]))
    for task, record in wiring.items():
        sub(f"{task.capitalize()} per-layer gate means and SDs")
        add(table(["Layer", "Attention", "H_pre attn μ / SD", "H_post attn μ / SD", "H_pre MLP μ / SD", "H_post MLP μ / SD"],
                  [[f"L{layer}", r["type"], *[f"{vector(r[k]['mean'], 4)} · {vector(r[k]['std'], 4)}"
                                              for k in ("hpre_attn", "hpost_attn", "hpre_mlp", "hpost_mlp")]]
                   for layer, r in record["layers"].items()]))

    section("Run 7 per-stream logit lens",
            f"The source configures {len(architecture['configured_logit_lens_prompts'])} reply traces per condition. "
            "The loop computes saved hostile and polite traces, despite the section comment also naming math. The score is a macro-average of per-sequence next-token top-1 and cross-entropy under "
            "a direct LM-head readout of teacher-forced reply positions. The neutral prompt prefix, stored reply truncation, normalization choice and target token distribution all matter.",
            "The mean-stream comparator uses an arithmetic mean and the source’s normalization fallback. It differs from the actual learned final mixer. "
            "The export supplies neither per-prompt values nor at-risk token denominators. Sampling intervals, medians and prompt SDs for individual layers are unavailable. "
            "The values below are the saved aggregates, and the best layer search is descriptive.")
    for condition, records in architecture["logit_lens"].items():
        sub(f"{condition.capitalize()} replies")
        maxima = [max(records, key=lambda r: r["acc"][s]) for s in range(streams["streams"])]
        add("Peak stream top-1 in fixed layer order search " + ", ".join(
            f"s{s} {r['acc'][s]:.1%} at L{r['layer']}" for s, r in enumerate(maxima)) + ".",
            table(["Layer", "Stream top-1", "Stream cross-entropy", "Mean-state top-1", "Mean-state loss"], [
                [f"L{r['layer']}", vector(r["acc"]), vector(r["loss"], 2), f"{r['acc_mean4']:.3f}", f"{r['loss_mean4']:.2f}"]
                for r in records
            ]))

    section("Parity and remaining uncertainty",
            "The generated summary comparisons include retention lists, all configuration aggregates, and the atlas and swap tables. "
            "Row-formula checks include deterministic answer rules, score gates and repetition metrics where applicable. "
            "The Run 1 forced/unforced join uses the original deterministic sampling order and records duplicated membership between slices.",
            "Calibration, gate, lens, head and token diagnostics have different evidence granularity. Where lower-level trace files are absent, the JSON preserves the saved aggregates "
            "and source-defined construction. In particular, the run-local calibration has no label reference, the head rankings have no local per-prompt activations, and the gate/lens files have no comparable row-level traces.",
            "Key limits are the single checkpoint and disabling thinking, small checkable and style cohorts, one stored seed where applicable, reuse of common prompts and donor responses, "
            "post-selection of headline configs, unresolved QK attention patterns and absence of an externally validated judge. "
            "This audit supports scoped intervention claims. It leaves claims of exclusivity, native-path necessity, universal capability partitioning and transfer across checkpoints open.")
    add(table(["Non-generation cross-check", "Fields", "Discrepancies"], [
        (name, detail["fields_checked"], len(detail["mismatches"])) for name, detail in [
            ("Step 1 join to Run 1 judge check", judge["join_parity"]),
            ("Run 1 activation archive to neuron metrics", capture["run1"]["numeric_parity"]),
            ("Run 4 residual archive to layer diagnostics", capture["residual_vectors"]["numeric_parity"]),
            ("Run 5 direction shares from residual archive", capture["stream_norms"]["numeric_parity"]),
        ]
    ]))
    sub("Reproduction",
        "Run from the study workspace using the designated interpreter. The JSON contains the complete cell statistics, paired comparisons, row findings, tensor diagnostics and input hashes.")
    fence = chr(96) * 3
    add(f"{fence}sh\n.venv/bin/python -B scripts/run_audit.py\n{fence}")
    return "\n".join(data) + "\n"


def main():
    audit, _ = build()
    markdown = report(audit)
    serialized = json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False, default=as_json)
    (RESULTS / "audit_summary.json").write_text(serialized + "\n", encoding="utf-8")
    (ROOT / "audit.md").write_text(markdown, encoding="utf-8")
    print(f"Audited {audit['total_generated_rows']:,} generated rows in {len(audit['runs'])} series.")
    print(f"Recorded {len(audit['grader_findings'])} grader findings. Wrote results/audit_summary.json and audit.md.")


if __name__ == "__main__":
    main()
