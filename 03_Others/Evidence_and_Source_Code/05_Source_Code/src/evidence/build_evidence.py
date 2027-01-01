"""
build_evidence.py - build the evidence package from the original run folders.

Everything in the package is copied or computed from experiments/: no number is typed by hand.
    python -m src.evidence.build_evidence --out evidence

Output
    01_Training_Results/    Training_Summary.xlsx, Loss_Curves/*.png
    02_Evaluation_Results/  Evaluation_Summary.xlsx, Answers_ViTextVQA_test.xlsx, Answers_ViVQA_test.xlsx
    03_Raw_Files/           Training_Logs/, Raw_Predictions/, verify_results.py, verification_output.txt
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.evidence import verify_results as vr

INK, GREY, NAVY, ORANGE, TEAL, LIGHT, RULE = "14213D", "5A6B80", "1F3A5F", "E8702A", "127C73", "F2F5F9", "C9D1DC"
RUN_INFO = {  # thesis name -> (dataset, method, evaluated as)
    "B2": ("ViTextVQA, full training set", "QLoRA", "B2_ViTextVQA"),
    "B3-full": ("ViTextVQA, full training set", "OCR-aware QLoRA", "B3full_ViTextVQA"),
    "C1": ("ViVQA", "QLoRA", "C1_ViVQA"),
    "C3": ("ViVQA", "QLoRA, 2 epochs", "C3_ViVQA"),
    "SH": ("ViVQA + ViTextVQA (8k)", "OCR-aware QLoRA, shared adapter", "SH_ViVQA"),
    "B2-sub seed 42": ("ViTextVQA, 8,000-question subset", "QLoRA", "B2sub_seed42"),
    "B2-sub seed 43": ("ViTextVQA, 8,000-question subset", "QLoRA", "B2sub_seed43"),
    "B2-sub seed 44": ("ViTextVQA, 8,000-question subset", "QLoRA", "B2sub_seed44"),
    "B3 seed 42": ("ViTextVQA, 8,000-question subset", "OCR-aware QLoRA", "B3_seed42"),
    "B3 seed 43": ("ViTextVQA, 8,000-question subset", "OCR-aware QLoRA", "B3_seed43"),
    "B3 seed 44": ("ViTextVQA, 8,000-question subset", "OCR-aware QLoRA", "B3_seed44"),
    "A1": ("ViTextVQA, 8,000-question subset", "OCR-aware QLoRA, LoRA on all LLM linear layers, r = 4", "A1_test2000"),
    "A2": ("ViTextVQA, 8,000-question subset", "OCR-aware QLoRA, r = 64", "A2_test2000"),
}
OFFICIAL = ("B2", "B3-full", "C3", "SH")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def commit_date(commit):
    """Commit time in UTC, so that it can be compared with the finishing time of the run."""
    r = subprocess.run(["git", "log", "-1", "--format=%ct", str(commit)], capture_output=True, text=True)
    return datetime.datetime.fromtimestamp(int(r.stdout), datetime.timezone.utc).strftime("%Y-%m-%d %H:%M") if r.stdout.strip() else ""


# --------------------------------------------------------------------------- #
# Excel helpers
# --------------------------------------------------------------------------- #
def write_table(ws, header, rows, widths, start=1, wrap=()):
    thin = Side(style="thin", color=RULE)
    for j, h in enumerate(header, 1):
        c = ws.cell(start, j, h)
        c.font, c.fill = Font(name="Calibri", bold=True, color="FFFFFF"), PatternFill("solid", fgColor=NAVY)
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(rows, start + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(i, j)
            c.value = v
            if isinstance(v, str):
                c.data_type = "s"            # model answers may start with "=": keep them as text
            c.font = Font(name="Calibri", color=INK)
            c.border = Border(bottom=thin)
            c.alignment = Alignment(vertical="top", wrap_text=j in wrap)
            if isinstance(v, float):
                c.number_format = "0.00"
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = ws.cell(start + 1, 2)
    ws.auto_filter.ref = f"A{start}:{get_column_letter(len(header))}{start + len(rows)}"
    ws.sheet_view.showGridLines = False


def title(ws, text, note):
    ws["A1"], ws["A2"] = text, note
    ws["A1"].font = Font(name="Calibri", bold=True, size=14, color=INK)
    ws["A2"].font = Font(name="Calibri", italic=True, color=GREY)


# --------------------------------------------------------------------------- #
# 1) Training
# --------------------------------------------------------------------------- #
def training_rows():
    rows = {}
    for name, folder in vr.TRAIN_RUNS.items():
        log = load(f"experiments/{folder}/train_log.json")
        m, cost = log["meta"], log["meta"]["cost"]
        hist = [r for r in log["log_history"] if "loss" in r]
        ev = load(f"experiments/{vr.EVAL_RUNS[RUN_INFO[name][2]][0]}/metrics.json")["meta"]
        assert folder in ev["adapter"]["path"], f"{name}: the evaluation does not use this adapter"
        assert m["finished_utc"] < ev["finished_utc"], f"{name}: evaluated before training finished"
        rows[name] = {"meta": m, "cost": cost, "hist": hist, "adapter": ev["adapter"], "eval": ev, "folder": folder}
    return rows


def training_workbook(rows, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Training runs"
    title(ws, "Training runs of the ViVQA-VLM thesis", "One row per complete training run; every value is read from train_log.json. "
          "Hours marked * cover only the session after a resume from checkpoint-100.")
    header = ["Name in thesis", "Dataset", "Method", "Training questions", "Epochs", "Optimiser steps", "Seed", "LoRA r / alpha",
              "Trainable parameters", "Trainable (%)", "Learning rate", "Effective batch", "Loss, first log", "Loss, last log",
              "Mean training loss", "Training time (h)", "Seconds / step", "Peak VRAM (GB)", "GPU", "Finished (UTC)",
              "Code commit", "Committed (UTC)", "Adapter SHA-256 (first 12)", "Log folder"]
    body = []
    for name, r in rows.items():
        m, c, t = r["meta"], r["cost"], r["meta"]["training"]
        hours = round(c["train_runtime_sec"] / 3600, 2)
        body.append([name, RUN_INFO[name][0], RUN_INFO[name][1], m["num_samples"], int(t["epochs"]), c["global_step"], m["seed"],
                     f'{m["lora"]["r"]} / {m["lora"]["lora_alpha"]}', m["trainable_params"], round(100 * m["trainable_params"] / m["total_params"], 3),
                     t["learning_rate"], t["per_device_batch_size"] * t["gradient_accumulation_steps"],
                     r["hist"][0]["loss"], r["hist"][-1]["loss"], c.get("hf_train_loss_raw") if not m["resumed_from"] else sum(h["loss"] for h in r["hist"]) / len(r["hist"]),
                     f"{hours}*" if m["resumed_from"] else hours, round(c["sec_per_step"], 2), c["peak_vram_gb"], m["hardware"]["gpu"],
                     m["finished_utc"][:16].replace("T", " "), m["git_commit"], commit_date(m["git_commit"]),
                     r["adapter"]["weights_sha256"][:12], f"experiments/{r['folder']}"])
    write_table(ws, header, body, [16, 32, 34, 11, 8, 10, 7, 10, 12, 10, 10, 10, 10, 10, 10, 11, 10, 10, 12, 17, 10, 17, 16, 80], start=4)
    ws.row_dimensions[4].height = 45
    for row in ws.iter_rows(min_row=5, max_row=4 + len(body)):
        row[8].number_format = row[3].number_format = "#,##0"
        row[9].number_format, row[10].number_format = "0.000", "0.0000"
    for name, r in rows.items():
        s = wb.create_sheet(name)
        write_table(s, ["Step", "Epoch", "Training loss", "Gradient norm", "Learning rate"],
                    [[h["step"], round(h["epoch"], 4), h["loss"], h["grad_norm"], h["learning_rate"]] for h in r["hist"]], [9, 10, 14, 14, 14])
        for row in s.iter_rows(min_row=2, max_row=1 + len(r["hist"])):
            row[1].number_format, row[2].number_format, row[3].number_format, row[4].number_format = "0.000", "0.0000", "0.0000", "0.00E+00"
        ch = ScatterChart()
        ch.title, ch.style, ch.legend = f"{name}: training loss by step", 13, None
        ch.x_axis.title, ch.y_axis.title = "Step", "Training loss"
        ch.x_axis.delete = ch.y_axis.delete = False
        n = len(r["hist"]) + 1
        se = Series(Reference(s, min_col=3, min_row=2, max_row=n), Reference(s, min_col=1, min_row=2, max_row=n))
        se.marker.symbol, se.graphicalProperties.line.solidFill, se.graphicalProperties.line.width, se.smooth = "none", ORANGE, 19050, False
        ch.series.append(se)
        ch.x_axis.scaling.min, ch.y_axis.scaling.min, ch.width, ch.height = 0, 0, 22, 11
        s.add_chart(ch, "G2")
    wb.save(path)
    return body


def smooth(v, k):
    return [sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]


def draw(ax, r, color, heading, fs=11):
    x, y = [h["step"] for h in r["hist"]], [h["loss"] for h in r["hist"]]
    k = max(5, len(y) // 20)
    ax.plot(x, y, color="#" + color, lw=1, alpha=.32)
    ax.plot(x, smooth(y, k), color="#" + color, lw=2.2)
    ax.set_title(heading, loc="left", fontsize=fs + 1, color="#" + INK, fontweight="bold")
    ax.set_xlabel("optimiser step", fontsize=fs, color="#" + GREY)
    ax.set_ylabel("training loss", fontsize=fs, color="#" + GREY)
    ax.set_ylim(0, 2.35)
    ax.set_xlim(0, x[-1])
    ax.grid(axis="y", color="#E4E8EE", lw=.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#" + RULE)
    ax.tick_params(colors="#" + GREY, labelsize=fs - 1, length=0)
    ax.annotate(f"{y[0]:.2f}", (x[0], y[0]), textcoords="offset points", xytext=(7, 3), fontsize=fs, color="#" + INK, fontweight="bold")
    ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), textcoords="offset points", xytext=(-2, 9), ha="right", fontsize=fs, color="#" + INK, fontweight="bold")


def loss_figures(rows, folder, fonts=("Carlito", "Calibri", "DejaVu Sans")):
    have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(f for f in fonts if f in have)
    os.makedirs(folder, exist_ok=True)
    colors = {"B2": NAVY, "B3-full": ORANGE, "C1": TEAL, "C3": TEAL, "SH": NAVY}
    for name, r in rows.items():
        fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=160)
        color = colors.get(name, ORANGE if name.startswith(("B3", "A")) else NAVY)
        draw(ax, r, color, f"{name}: {RUN_INFO[name][1]} on {RUN_INFO[name][0]}")
        fig.text(.01, .005, f"thin line: value logged every 10 steps · thick line: moving average · source: {r['folder']}/train_log.json", fontsize=6.5, color="#" + GREY)
        fig.tight_layout(rect=(0, .03, 1, 1))
        fig.savefig(os.path.join(folder, f"Loss_{name.replace(' ', '_')}.png"))
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=170)
    for ax, name in zip(axes.flat, OFFICIAL):
        r = rows[name]
        draw(ax, r, colors[name], f"{name} · {RUN_INFO[name][1]} · {r['meta']['num_samples']:,} questions")
    fig.tight_layout(h_pad=2, w_pad=2)
    fig.savefig(os.path.join(folder, "Loss_official_models.png"))
    plt.close(fig)


def thesis_figure(rows, path, labels):
    """Vector figure of the four official runs for the thesis (labels: x label, y label, four panel titles)."""
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    colors = {"B2": NAVY, "B3-full": ORANGE, "C3": TEAL, "SH": NAVY}
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.0))
    for ax, name in zip(axes.flat, OFFICIAL):
        draw(ax, rows[name], colors[name], labels[name], fs=8)
        ax.set_xlabel(labels["x"], fontsize=8, color="#" + GREY)
        ax.set_ylabel(labels["y"], fontsize=8, color="#" + GREY)
    fig.tight_layout(h_pad=1.4, w_pad=1.4)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main_figure(values, path, lang):
    """EM of the main models on the full test sets (thesis Figure 6.1); the bars are the recomputed scores."""
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    en = lang == "en"
    panels = [("ViVQA (3,001 test questions)" if en else "ViVQA (3.001 câu test)",
               [("B1", "zero-shot", "B1_ViVQA", "9AA5B4"), ("C1", "QLoRA, 1 epoch", "C1_ViVQA", NAVY), ("C3", "QLoRA, 2 epochs" if en else "QLoRA, 2 epoch", "C3_ViVQA", NAVY)]),
              ("ViTextVQA (10,028 test questions)" if en else "ViTextVQA (10.028 câu test)",
               [("B1", "zero-shot", "B1_ViTextVQA", "9AA5B4"), ("B2", "QLoRA", "B2_ViTextVQA", NAVY), ("B3-full", "OCR-aware QLoRA" if en else "QLoRA nhận biết OCR", "B3full_ViTextVQA", ORANGE)])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, (head, bars) in zip(axes, panels):
        for i, (name, what, run, color) in enumerate(bars):
            v = values["scores"][run]["EM"]
            ax.bar(i, v, width=.58, color="#" + color)
            text = f"{v:.2f}" if en else f"{v:.2f}".replace(".", ",")
            ax.text(i, v + 1.5, text, ha="center", fontsize=9, fontweight="bold", color="#" + INK)
        ax.set_xticks(range(len(bars)), [f"{n}\n{w}" for n, w, _, _ in bars], fontsize=7.5, color="#" + INK)
        ax.set_title(head, loc="left", fontsize=8.5, fontweight="bold", color="#" + INK)
        ax.set_ylim(0, 88)
        ax.grid(axis="y", color="#E4E8EE", lw=.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#" + RULE)
        ax.tick_params(axis="both", length=0, colors="#" + GREY)
        ax.tick_params(axis="y", labelsize=7.5)
        for t in ax.get_xticklabels():
            t.set_color("#" + INK)
    axes[0].set_ylabel("EM (%)", fontsize=8, color="#" + GREY)
    fig.tight_layout(w_pad=2)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2) Evaluation
# --------------------------------------------------------------------------- #
def evaluation_workbook(values, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Scores"
    title(ws, "Scores quoted in the thesis", "Recomputed from predictions.json by verify_results.py (independent implementation) and compared with metrics.json. Percent.")
    where = {t[0]: t[4] for t in vr.THESIS_SCORES}
    body = []
    for name, v in values["scores"].items():
        logged = load(f"experiments/{vr.EVAL_RUNS[name][0]}/metrics.json")
        m = logged["metrics"]
        body.append([name, vr.EVAL_RUNS[name][1], v["n"], round(v["EM"], 2), round(v["ANLS"], 2), round(v["F1"], 2), round(100 * m["exact_match"], 2),
                     "yes" if abs(v["EM"] - 100 * m["exact_match"]) < 1e-6 and abs(v["ANLS"] - 100 * m["anls"]) < 1e-6 else "NO",
                     where[name], logged["meta"]["finished_utc"][:16].replace("T", " "), f"Raw_Predictions/{name}", vr.EVAL_RUNS[name][0]])
    write_table(ws, ["Run", "Test set", "Questions", "EM", "ANLS", "Token-F1", "EM in metrics.json", "Same as log", "In thesis", "Evaluated (UTC)", "Folder in this package", "Folder in experiments/"],
                body, [24, 20, 11, 9, 9, 10, 12, 10, 13, 18, 34, 90], start=4)
    ws.row_dimensions[4].height = 32
    ws2 = wb.create_sheet("Paired comparisons")
    title(ws2, "Paired comparisons", "Exact two-sided McNemar test on the same questions; delta EM = B minus A, in points.")
    write_table(ws2, ["Model A", "Model B", "Questions", "Only A right", "Only B right", "Delta EM", "McNemar p", "In thesis"],
                [[p["A"], p["B"], p["n"], p["only_A"], p["only_B"], round(p["delta_EM"], 2), "< 1e-300" if p["p"] < 1e-300 else float(f'{p["p"]:.3g}'), p["where"]] for p in values["pairs"]],
                [24, 24, 11, 13, 13, 10, 13, 16], start=4)
    for row in ws2.iter_rows(min_row=5, min_col=7, max_col=7):
        row[0].number_format = "0.0E+00"
    wb.save(path)


def answers_workbook(runs, path, note):
    """One row per test question: gold answer, the answer of every model and whether it is an exact match."""
    data = {}
    for label, name in runs.items():
        data[label] = {r["question_id"]: r for r in load(f"experiments/{vr.EVAL_RUNS[name][0]}/predictions.json")}
    first = next(iter(data.values()))
    wb = Workbook(write_only=False)
    ws = wb.active
    ws.title = "Answers"
    title(ws, note[0], note[1])
    header = ["Question ID", "Question", "Gold answer"]
    for label in runs:
        header += [f"{label}: answer", f"{label}: EM"]
    rows = []
    for qid, r in first.items():
        row = [str(qid), r["question"], " / ".join(map(str, r["answers"]))]
        for label in runs:
            p = data[label][qid]["prediction"]
            row += [str(p), int(vr.score(p, r["answers"])[0])]
        rows.append(row)
    write_table(ws, header, rows, [14, 52, 32] + [32, 9] * len(runs), start=4)
    ws.cell(3, 3, "Exact Match (%)").font = Font(name="Calibri", bold=True, color=INK)
    for i in range(len(runs)):
        col = get_column_letter(5 + 2 * i)
        c = ws.cell(3, 5 + 2 * i, f"=100*AVERAGE({col}5:{col}{4 + len(rows)})")
        c.number_format, c.font = "0.00", Font(name="Calibri", bold=True, color=ORANGE)
    wb.save(path)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="evidence")
    ap.add_argument("--thesis_figures", action="store_true", help="also redraw the loss and main-result figures of both thesis editions")
    a = ap.parse_args()
    tr, ev, raw = (os.path.join(a.out, d) for d in ("01_Training_Results", "02_Evaluation_Results", "03_Raw_Files"))
    for d in (tr, ev, os.path.join(raw, "Training_Logs"), os.path.join(raw, "Raw_Predictions")):
        os.makedirs(d, exist_ok=True)

    for name, folder in vr.TRAIN_RUNS.items():
        shutil.copytree(f"experiments/{folder}", os.path.join(raw, "Training_Logs", name.replace(" ", "_")), dirs_exist_ok=True)
    for name, (folder, _) in vr.EVAL_RUNS.items():
        shutil.copytree(f"experiments/{folder}", os.path.join(raw, "Raw_Predictions", name), dirs_exist_ok=True)
    shutil.copy(f"experiments/{vr.POPE_QUESTIONS}", os.path.join(raw, "Raw_Predictions", "POPE_questions.json"))
    shutil.copy(vr.__file__, os.path.join(raw, "verify_results.py"))

    values_path = os.path.join(raw, "recomputed_values.json")
    r = subprocess.run([sys.executable, "verify_results.py", "--json", "recomputed_values.json"], cwd=raw, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    with open(os.path.join(raw, "verification_output.txt"), "w", encoding="utf-8") as fh:
        fh.write(r.stdout)
    print(r.stdout.strip().splitlines()[-1])
    if r.returncode:
        raise SystemExit("verification failed, see verification_output.txt")
    values = load(values_path)

    rows = training_rows()
    training_workbook(rows, os.path.join(tr, "Training_Summary.xlsx"))
    loss_figures(rows, os.path.join(tr, "Loss_Curves"))
    evaluation_workbook(values, os.path.join(ev, "Evaluation_Summary.xlsx"))
    answers_workbook({"B1": "B1_ViTextVQA", "B2": "B2_ViTextVQA", "B3-full": "B3full_ViTextVQA"}, os.path.join(ev, "Answers_ViTextVQA_test.xlsx"),
                     ("ViTextVQA test set: 10,028 questions, answer by answer", "B1 = zero-shot, B2 = QLoRA, B3-full = OCR-aware QLoRA. EM 1 = exact match after normalisation."))
    answers_workbook({"B1": "B1_ViVQA", "C1": "C1_ViVQA", "C3": "C3_ViVQA", "SH": "SH_ViVQA"}, os.path.join(ev, "Answers_ViVQA_test.xlsx"),
                     ("ViVQA test set: 3,001 questions, answer by answer", "B1 = zero-shot, C1 / C3 = QLoRA 1 / 2 epochs, SH = shared adapter of the demo. EM 1 = exact match after normalisation."))
    if a.thesis_figures:
        en = {"x": "optimiser step", "y": "training loss", "B2": "B2: QLoRA, ViTextVQA", "B3-full": "B3-full: OCR-aware QLoRA, ViTextVQA",
              "C3": "C3: QLoRA, ViVQA (2 epochs)", "SH": "SH: shared adapter, both datasets"}
        vi = {"x": "bước tối ưu", "y": "loss huấn luyện", "B2": "B2: QLoRA, ViTextVQA", "B3-full": "B3-full: QLoRA nhận biết OCR, ViTextVQA",
              "C3": "C3: QLoRA, ViVQA (2 epoch)", "SH": "SH: adapter dùng chung, hai bộ dữ liệu"}
        for lang, labels in (("en", en), ("vi", vi)):
            figs = f"docs/03_report/overleaf/source_{lang}/Chapter6/Figs"
            thesis_figure(rows, f"{figs}/res_loss.pdf", labels)
            main_figure(values, f"{figs}/res_main.pdf", lang)
    hours = sum(r["cost"]["train_runtime_sec"] for r in rows.values()) / 3600
    print(f"{len(rows)} training runs, {hours:.1f} logged GPU hours -> {a.out}")


if __name__ == "__main__":
    main()
