"""
verify_results.py - re-check the numbers of the thesis from the raw prediction files.

Standard library only (no GPU, no model, no project module is imported). The metrics are written again here
on purpose, so this file is a second, independent implementation of src/eval/metrics.py.

Usage, from the folder that contains "Raw_Predictions" and "Training_Logs", or from the repository root:
    python verify_results.py                      # evidence package
    python -m src.evidence.verify_results         # repository (reads experiments/)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter

# --------------------------------------------------------------------------- #
# Runs quoted in the thesis: short name -> (experiment folder, test set)
# --------------------------------------------------------------------------- #
EVAL_RUNS = {
    "R0": ("W07_R0_textvqa_val_qwen25vl3b_paper_bf16_L4", "TextVQA val"),
    "R0b": ("W07_R0b_textvqa_val_qwen25vl3b_b1cfg_L4", "TextVQA val"),
    "B1_ViVQA": ("W07_B1_zeroshot_qwen25vl_vivqa_test_bf16_L4_seed42", "ViVQA test"),
    "C1_ViVQA": ("W07_B2_eval_qlora_r16_ep1_vivqa_test_bf16_L4_seed42", "ViVQA test"),
    "C3_ViVQA": ("W09_C3_eval_qlora_r16_vivqa_test_bf16_L4_seed42", "ViVQA test"),
    "SH_ViVQA": ("W11_SH_eval_qlora_ocr_vietocr_v1_r16_shared_ep1_vivqa_test_bf16_L4_seed42", "ViVQA test"),
    "FS5_ViVQA": ("W07_FS5_fewshot_qwen25vl_vivqa_test_bf16_L4_seed42", "ViVQA test"),
    "B1_ViTextVQA": ("W07_B1_zeroshot_qwen25vl_vitextvqa_testfull_bf16_L4_seed42", "ViTextVQA test"),
    "B2sub_ViTextVQA": ("W09_B2sub_eval_qlora_r16_sub8k_ep1_vitextvqa_testfull_bf16_L4_seed42", "ViTextVQA test"),
    "B3_ViTextVQA": ("W09_B3_eval_qlora_ocr_vietocr_v1_r16_sub8k_ep1_vitextvqa_testfull_bf16_L4_seed42", "ViTextVQA test"),
    "B2_ViTextVQA": ("W07_B2_eval_qlora_r16_ep1_vitextvqa_testfull_bf16_L4_seed42", "ViTextVQA test"),
    "B3full_ViTextVQA": ("W10_B3full_eval_qlora_ocr_vietocr_v1_r16_full_ep1_vitextvqa_testfull_bf16_L4_seed42", "ViTextVQA test"),
    "B3full_EXIFfix": ("W14_B3full_eval_exiffix_qlora_ocr_vietocr_v1_r16_full_ep1_vitextvqa_testfull_bf16_L4_seed42", "ViTextVQA test"),
    "B1_test2000": ("W07_B1_zeroshot_qwen25vl_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "FS5_test2000": ("W07_FS5_fewshot_qwen25vl_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "R1_test2000": ("W07_R1_vitextvqa_test2000_qwen2vl7b_paper_bf16_L4_seed42", "ViTextVQA test2000"),
    "B1_OCRinput_test2000": ("W08_B1ocr_vietocr_v1_qwen25vl_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "B2_test2000": ("W07_B2_eval_qlora_r16_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "B2_OCRinput_test2000": ("W08_B2ocr_vietocr_v1_qlora_r16_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "B2sub_seed42": ("W08_B2sub_eval_qlora_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "B2sub_seed43": ("W09_B2sub_eval_qlora_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed43", "ViTextVQA test2000"),
    "B2sub_seed44": ("W09_B2sub_eval_qlora_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed44", "ViTextVQA test2000"),
    "B2sub_OCRinput": ("W09_B2subocr_eval_qlora_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "B3_seed42": ("W08_B3_eval_qlora_ocr_vietocr_v1_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "B3_seed43": ("W09_B3_eval_qlora_ocr_vietocr_v1_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed43", "ViTextVQA test2000"),
    "B3_seed44": ("W09_B3_eval_qlora_ocr_vietocr_v1_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed44", "ViTextVQA test2000"),
    "B3_noOCRinput": ("W09_B3noocr_eval_qlora_ocr_vietocr_v1_r16_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "A1_test2000": ("W10_A2_eval_qlora_ocr_vietocr_v1_alllinear_r4_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "A2_test2000": ("W10_A3_eval_qlora_ocr_vietocr_v1_r64_sub8k_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "SH_test2000": ("W11_SH_eval_qlora_ocr_vietocr_v1_r16_shared_ep1_vitextvqa_test2000_bf16_L4_seed42", "ViTextVQA test2000"),
    "C1_cleanval": ("W09_C1_eval_qlora_r16_vivqa_valclean_bf16_L4_seed42", "ViVQA clean val"),
    "C3epoch1_cleanval": ("W09_C2_eval_qlora_r16_vivqa_valclean_bf16_L4_seed42", "ViVQA clean val"),
    "C3_cleanval": ("W09_C3_eval_qlora_r16_vivqa_valclean_bf16_L4_seed42", "ViVQA clean val"),
    "POPE_B1": ("W12_POPE_b1_zeroshot_qwen25vl_popevi_v1_bf16_L4_seed42", "POPE-vi"),
    "POPE_B1_OCRprompt": ("W12_POPE_b1_ocr_vietocr_v1_qwen25vl_popevi_v1_bf16_L4_seed42", "POPE-vi"),
    "POPE_C3": ("W12_POPE_c3_qlora_r16_vivqa_ep2_popevi_v1_bf16_L4_seed42", "POPE-vi"),
    "POPE_B3full": ("W12_POPE_b3full_qlora_ocr_vietocr_v1_r16_popevi_v1_bf16_L4_seed42", "POPE-vi"),
    "POPE_SH": ("W12_POPE_sh_qlora_ocr_vietocr_v1_r16_shared_popevi_v1_bf16_L4_seed42", "POPE-vi"),
}
TRAIN_RUNS = {
    "B2": "W07_B2_qlora_r16_qwen25vl_vitextvqa_ep1_bf16_L4_seed42",
    "B3-full": "W10_B3full_qlora_ocr_vietocr_v1_r16_qwen25vl_vitextvqa_full_ep1_bf16_L4_seed42",
    "C1": "W07_B2_qlora_r16_qwen25vl_vivqa_ep1_bf16_L4_seed42",
    "C3": "W09_B2_qlora_r16_qwen25vl_vivqa_ep2_bf16_L4_seed42",
    "SH": "W11_SH_qlora_ocr_vietocr_v1_r16_qwen25vl_shared_vivqa_sub8k_ep1_bf16_L4_seed42",
    "B2-sub seed 42": "W08_B2sub_qlora_r16_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed42",
    "B2-sub seed 43": "W09_B2sub_qlora_r16_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed43",
    "B2-sub seed 44": "W09_B2sub_qlora_r16_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed44",
    "B3 seed 42": "W08_B3_qlora_ocr_vietocr_v1_r16_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed42",
    "B3 seed 43": "W09_B3_qlora_ocr_vietocr_v1_r16_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed43",
    "B3 seed 44": "W09_B3_qlora_ocr_vietocr_v1_r16_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed44",
    "A1": "W10_A2_qlora_ocr_vietocr_v1_alllinear_r4_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed42",
    "A2": "W10_A3_qlora_ocr_vietocr_v1_r64_qwen25vl_vitextvqa_sub8k_ep1_bf16_L4_seed42",
}

# --------------------------------------------------------------------------- #
# Numbers printed in the thesis (percent). None = not reported in the thesis.
# --------------------------------------------------------------------------- #
THESIS_SCORES = [  # run, EM, ANLS, F1, where
    ("B1_ViVQA", 22.09, 28.61, 38.05, "Table 6.2"), ("B1_ViTextVQA", 29.12, 47.60, 53.89, "Table 6.2"),
    ("C1_ViVQA", 73.78, 75.66, 76.20, "Table 6.4"), ("C3_ViVQA", 76.64, 78.03, 78.84, "Table 6.4"),
    ("B2_ViTextVQA", 50.26, 72.02, 71.16, "Table 6.4"), ("B2sub_ViTextVQA", 46.56, 68.90, 67.83, "Table 6.5"),
    ("B3_ViTextVQA", 49.10, 70.47, 70.03, "Table 6.5"), ("B3full_ViTextVQA", 53.35, 73.89, 73.73, "Table 6.5"),
    ("FS5_ViVQA", 20.03, 24.78, None, "Table 6.3"), ("SH_ViVQA", 73.51, 75.45, None, "Table 6.3"),
    ("R1_test2000", 16.70, 29.94, None, "Table 6.3"), ("FS5_test2000", 27.60, 46.20, None, "Table 6.3"),
    ("B1_test2000", 28.80, 47.53, None, "Table 6.3"), ("B1_OCRinput_test2000", 29.35, 48.02, None, "Table 6.3"),
    ("B2_test2000", 49.70, 71.91, None, "Table 6.3"), ("B2_OCRinput_test2000", 50.70, 72.14, None, "Table 6.3"),
    ("SH_test2000", 49.50, 71.12, None, "Table 6.3"),
    ("B2sub_seed42", 45.55, None, None, "Table 6.7"), ("B2sub_OCRinput", 44.90, None, None, "Table 6.7"),
    ("B3_noOCRinput", 45.00, None, None, "Table 6.7"), ("B3_seed42", 49.25, None, None, "Table 6.7"),
    ("B2sub_seed43", 44.75, None, None, "Table 6.9"), ("B2sub_seed44", 46.05, None, None, "Table 6.9"),
    ("B3_seed43", 49.00, None, None, "Table 6.9"), ("B3_seed44", 48.80, None, None, "Table 6.9"),
    ("A1_test2000", 48.70, None, None, "Table 6.10"), ("A2_test2000", 50.30, None, None, "Table 6.10"),
    ("C1_cleanval", 73.11, None, None, "Section 6.2"), ("C3epoch1_cleanval", 71.51, None, None, "Section 6.2"),
    ("C3_cleanval", 77.03, None, None, "Section 6.2"), ("B3full_EXIFfix", 53.63, None, None, "Section 6.7"),
]
THESIS_PAIRS = [  # A, B, only A right, only B right, McNemar p, where
    ("B1_ViTextVQA", "B2_ViTextVQA", 423, 2543, None, "Section 6.2"),
    ("C1_ViVQA", "C3_ViVQA", 65, 151, 4.6e-9, "Section 6.2"),
    ("C1_cleanval", "C3_cleanval", None, None, 1.4e-4, "Section 6.2"),
    ("B2sub_ViTextVQA", "B3_ViTextVQA", 417, 672, 1.1e-14, "Table 6.8"),
    ("B2_ViTextVQA", "B3full_ViTextVQA", 395, 705, 6.7e-21, "Table 6.8"),
    ("B3_ViTextVQA", "B2_ViTextVQA", None, None, 0.0025, "Section 6.3"),
    ("B1_test2000", "B1_OCRinput_test2000", None, None, 0.55, "Table 6.6"),
    ("B2_test2000", "B2_OCRinput_test2000", None, None, 0.24, "Table 6.6"),
    ("B2sub_seed42", "B2sub_OCRinput", None, None, 0.49, "Section 6.4.2"),
    ("B2sub_seed42", "B3_noOCRinput", None, None, 0.35, "Section 6.4.2"),
    ("B2sub_OCRinput", "B3_seed42", None, None, 2.2e-8, "Section 6.4.2"),
    ("B3_noOCRinput", "B3_seed42", None, None, 3.8e-9, "Section 6.4.2"),
    ("B2sub_seed42", "B3_seed42", None, None, 1.7e-6, "Table 6.9"),
    ("B2sub_seed43", "B3_seed43", None, None, 4.0e-8, "Table 6.9"),
    ("B2sub_seed44", "B3_seed44", None, None, 1.4e-4, "Table 6.9"),
    ("B3_seed42", "A1_test2000", None, None, 0.34, "Table 6.10"),
    ("B3_seed42", "A2_test2000", None, None, 0.071, "Table 6.10"),
    ("C1_ViVQA", "SH_ViVQA", None, None, 0.60, "Table 6.11"),
    ("B3_seed42", "SH_test2000", None, None, 0.75, "Table 6.11"),
]
THESIS_TRAINING = [  # run, questions, hours, seconds/step, peak VRAM (GB), where
    ("C1", 10799, 3.03, 16.17, 6.62, "Table 6.13"), ("C3", 10799, 6.07, 16.20, 6.62, "Table 6.13"),
    ("B2", 35159, 11.99, 19.63, 6.88, "Table 6.13"), ("B3-full", 35159, 12.75, 20.89, 8.38, "Table 6.13"),
    ("SH", 18799, 6.07, 18.58, 8.15, "Table 6.13"),
]
THESIS_POPE = [  # run, F1 random, popular, adversarial, where
    ("POPE_B1", 84.60, 83.17, 81.19, "Table 7.6"), ("POPE_B1_OCRprompt", 83.39, 81.99, 80.59, "Table 7.6"),
    ("POPE_B3full", 88.89, 85.65, 83.06, "Table 7.6"), ("POPE_SH", 77.70, 72.83, 71.17, "Table 7.6"),
]
THESIS_R0 = [("R0", 79.60, "Table 6.1"), ("R0b", 75.21, "Table 6.1")]
POPE_QUESTIONS = "W12_pope_vi_questions/pope_vi_questions_v1.json"

# --------------------------------------------------------------------------- #
# Metrics (independent implementation)
# --------------------------------------------------------------------------- #
_NUM = {w: str(i) for i, w in enumerate("không một hai ba bốn năm sáu bảy tám chín mười".split())}
_NUM.update({"tư": "4", "lăm": "5", "trăm": "100", "một trăm": "100", "hai mươi": "20"})
_NUM.update({"mười " + w: str(10 + i) for i, w in enumerate("một hai ba bốn lăm sáu bảy tám chín".split(), 1)})
_NUM.update({w + " mươi": str(10 * i) for i, w in enumerate("ba bốn năm sáu bảy tám chín".split(), 3)})


def norm(text) -> str:
    """Unicode NFC, lower case, punctuation to space, collapse spaces, drop a leading 'màu ', whole-string number."""
    t = unicodedata.normalize("NFC", str(text or "")).lower().strip()
    t = " ".join(re.sub(r"[^\w\s]", " ", t).split())
    if t.startswith("màu "):
        t = t[4:].strip()
    return _NUM.get(t, t)


def levenshtein(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (ca != cb)))
        row = new
    return row[-1]


def score(pred, golds):
    """(EM, ANLS, token-F1) of one answer, each in [0, 1]."""
    p = norm(pred)
    em = anls = f1 = 0.0
    for g in map(norm, golds):
        em = max(em, float(p == g))
        longest = max(len(p), len(g))
        sim = 1 - levenshtein(p, g) / longest if longest else 0.0
        anls = max(anls, sim if sim >= 0.5 else 0.0)
        pt, gt = p.split(), g.split()
        common = sum((Counter(pt) & Counter(gt)).values())
        if common:
            f1 = max(f1, 2 * common / (len(pt) + len(gt)))
    return em, anls, f1


_EN_NUM = dict(zip("none zero one two three four five six seven eight nine ten".split(), "0 0 1 2 3 4 5 6 7 8 9 10".split()))
_EN_PUNCT = ';/[]"{}()=+\\_-><@`,?!'


def norm_en(text) -> str:
    """English answer normalisation of the official VQA evaluation (punctuation, number words, articles)."""
    t = str(text or "").replace("\n", " ").replace("\t", " ").strip().lower()
    out, comma = t, re.search(r"\d,\d", t)
    for p in _EN_PUNCT:
        out = out.replace(p, "" if (p + " " in t or " " + p in t or comma) else " ")
    out = re.sub(r"(?!<=\d)(\.)(?!\d)", "", out)
    return " ".join(w for w in (_EN_NUM.get(x, x) for x in out.split()) if w not in ("a", "an", "the"))


def vqa_accuracy(pred, golds) -> float:
    """Official VQA accuracy: average over the ten leave-one-out subsets of min(matches / 3, 1)."""
    p = norm_en(pred)
    match = [norm_en(g) == p for g in golds]
    return sum(min(1.0, (sum(match) - m) / 3) for m in match) / len(match)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial McNemar test, computed with integers."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return float(min(1, 2 * tail / 2 ** n))


# --------------------------------------------------------------------------- #
# File access: evidence package (short folder names) or repository (experiments/)
# --------------------------------------------------------------------------- #
class Store:
    def __init__(self, root: str):
        self.root = root
        self.package = os.path.isdir(os.path.join(root, "Raw_Predictions"))

    def eval_dir(self, name: str) -> str:
        return os.path.join(self.root, "Raw_Predictions", name) if self.package \
            else os.path.join(self.root, "experiments", EVAL_RUNS[name][0])

    def train_dir(self, name: str) -> str:
        return os.path.join(self.root, "Training_Logs", name.replace(" ", "_")) if self.package \
            else os.path.join(self.root, "experiments", TRAIN_RUNS[name])

    def pope_questions(self) -> str:
        return os.path.join(self.root, "Raw_Predictions", "POPE_questions.json") if self.package \
            else os.path.join(self.root, "experiments", POPE_QUESTIONS)

    @staticmethod
    def load(path: str):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)


def close(a, b, digits=2) -> bool:
    return b is None or abs(a - b) < 0.5 * 10 ** -digits + 1e-9


def close_p(p, printed) -> bool:
    """The printed p-value has two significant digits (or is quoted as 'close to 0')."""
    if printed is None:
        return p < 1e-6
    return abs(p - printed) <= 0.051 * 10 ** math.floor(math.log10(printed)) * (10 if printed > 0.1 else 1)


def p_text(p: float) -> str:
    return "< 1e-300" if p < 1e-300 else f"= {p:.2g}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="evidence folder or repository root")
    ap.add_argument("--json", default=None, help="also write the recomputed values to this file")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    store = Store(args.root)
    checks, out, cache = [], {"scores": {}, "pairs": [], "training": {}, "pope": {}, "r0": {}}, {}

    def record(ok: bool, line: str):
        checks.append(ok)
        print(("PASS  " if ok else "FAIL  ") + line)

    def per_question(name):
        if name not in cache:
            rows = store.load(os.path.join(store.eval_dir(name), "predictions.json"))
            cache[name] = {r["question_id"]: score(r["prediction"], r["answers"]) for r in rows}
        return cache[name]

    print("1. Scores recomputed from predictions.json (percent)")
    for name, em, anls, f1, where in THESIS_SCORES:
        s = list(per_question(name).values())
        got = [100 * sum(x[i] for x in s) / len(s) for i in range(3)]
        logged = store.load(os.path.join(store.eval_dir(name), "metrics.json"))["metrics"]
        same_log = close(got[0], 100 * logged["exact_match"], 3) and close(got[1], 100 * logged["anls"], 3)
        out["scores"][name] = {"n": len(s), "EM": got[0], "ANLS": got[1], "F1": got[2]}
        record(close(got[0], em) and close(got[1], anls) and close(got[2], f1) and same_log,
               f"{name:<22} n={len(s):>6}  EM {got[0]:6.2f}  ANLS {got[1]:6.2f}  F1 {got[2]:6.2f}   thesis {where}: EM {em:.2f}")

    print("\n2. Paired comparisons (exact McNemar test on the same questions)")
    for a, b, na, nb, p_thesis, where in THESIS_PAIRS:
        qa, qb = per_question(a), per_question(b)
        assert qa.keys() == qb.keys(), f"{a} and {b} do not contain the same questions"
        only_a = sum(qa[q][0] > qb[q][0] for q in qa)
        only_b = sum(qb[q][0] > qa[q][0] for q in qa)
        p = mcnemar_exact(only_a, only_b)
        delta = 100 * (only_b - only_a) / len(qa)
        out["pairs"].append({"A": a, "B": b, "n": len(qa), "only_A": only_a, "only_B": only_b, "delta_EM": delta, "p": p, "where": where})
        ok = (na is None or na == only_a) and (nb is None or nb == only_b) and close_p(p, p_thesis)
        record(ok, f"{a} -> {b}: only A right {only_a}, only B right {only_b}, dEM {delta:+.2f}, p {p_text(p)}   thesis {where}"
                   + (f": p = {p_thesis:.2g}" if p_thesis else ""))

    print("\n3. Baseline reproduction on TextVQA val (official VQA accuracy, ten gold answers per question)")
    for name, value, where in THESIS_R0:
        rows = store.load(os.path.join(store.eval_dir(name), "predictions.json"))
        per_q = [vqa_accuracy(r["prediction"], r["answers"]) for r in rows]
        acc = 100 * sum(per_q) / len(rows)
        same_log = all(abs(a - r["vqa_acc"]) < 1e-9 for a, r in zip(per_q, rows))
        out["r0"][name] = {"n": len(rows), "VQA_Acc": acc}
        record(close(acc, value) and same_log, f"{name:<4} n={len(rows)}  VQA-Acc {acc:.2f}   thesis {where}: {value:.2f}")

    print("\n4. Training logs")
    for name, n, hours, sps, vram, where in THESIS_TRAINING:
        log = store.load(os.path.join(store.train_dir(name), "train_log.json"))
        m, c = log["meta"], log["meta"]["cost"]
        loss = [r["loss"] for r in log["log_history"] if "loss" in r]
        h = c["train_runtime_sec"] / 3600
        out["training"][name] = {"n": m["num_samples"], "hours": h, "steps": c["global_step"], "vram": c["peak_vram_gb"],
                                 "first_loss": loss[0], "last_loss": loss[-1]}
        ok = m["num_samples"] == n and close(h, hours) and close(c["sec_per_step"], sps) and close(c["peak_vram_gb"], vram) \
            and m["trainable_params"] == 7372800
        record(ok, f"{name:<8} {n} questions, {c['global_step']} steps, {h:.2f} h, {c['sec_per_step']:.2f} s/step, "
                   f"{c['peak_vram_gb']} GB, loss {loss[0]:.2f} -> {loss[-1]:.2f}   thesis {where}")

    print("\n5. POPE-vi F1 (random / popular / adversarial)")
    questions = {q["question_id"]: q for q in store.load(store.pope_questions())["data"]}
    for name, *f1s, where in THESIS_POPE:
        rows = store.load(os.path.join(store.eval_dir(name), "predictions.json"))
        got = []
        for setting in ("random", "popular", "adversarial"):
            tp = fp = fn = 0
            for r in rows:
                q = questions[r["question_id"]]
                if setting not in q["settings"]:
                    continue
                word = norm_word(r["prediction"])
                if q["label"] == "yes":
                    tp += word in ("có", "yes")
                    fn += word not in ("có", "yes")
                else:                                   # an answer that is neither yes nor no counts as wrong
                    fp += word not in ("không", "no")
            got.append(100 * 2 * tp / (2 * tp + fp + fn))
        out["pope"][name] = got
        record(all(close(g, t) for g, t in zip(got, f1s)),
               f"{name:<18} {got[0]:.2f} / {got[1]:.2f} / {got[2]:.2f}   thesis {where}")

    print(f"\n{sum(checks)} of {len(checks)} checks passed.")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
    return 0 if all(checks) else 1


def norm_word(text) -> str:
    """First word of a yes/no answer, lower case, without punctuation."""
    t = unicodedata.normalize("NFC", str(text or "")).lower()
    words = re.sub(r"[^\w\s]", " ", t).split()
    return words[0] if words else ""


if __name__ == "__main__":
    raise SystemExit(main())
