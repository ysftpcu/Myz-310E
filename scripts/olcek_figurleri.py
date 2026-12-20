"""Model boyutu karşılaştırma figürlerini (S1, S2, P3) sonuç dosyalarından yeniden üretir. GPU gerekmez.

Kullanım (repo kökünden):
    python scripts/olcek_figurleri.py
Çıktılar: results/olcek/S1_accuracy_by_size.png, S2_regression_by_size.png, olcek_ozet.csv
          results/deney4_olcek/P3_checker_by_size.png
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "results", *p)

MAIN = {"Qwen3-0.6B": R("olcek", "results_0.6B", "summary.json"),
        "Qwen3-1.7B": R("ana_deney", "summary.json"),
        "Qwen3-4B": R("olcek", "results_4B", "summary.json")}
CHECKER = {"Qwen3-0.6B": R("deney4_olcek", "deney4_0.6B", "deney4_summary.json"),
           "Qwen3-1.7B": R("deney4", "deney4_summary.json"),
           "Qwen3-4B": R("deney4_olcek", "deney4_4B", "deney4_summary.json")}
CATS = ["identical", "same_dim_alias", "same_dim_no_overlap", "same_dim_overlap", "diff_dim_no_overlap", "diff_dim_overlap"]
LABELS = ["identical\n(J + J)", "same dim,\nother unit (m + km)", "same dim, no\nshared symbol (J + N·m)",
          "same dim, shared\nsymbol", "diff dim, no\nshared symbol (m + s)", "diff dim, shared\nsymbol (J + J/s)"]
BLUES = ["#a9c9f2", "#257de0", "#123f75"]

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.edgecolor": "#9c9c9c", "axes.titleweight": "bold",
                     "axes.titlesize": 11})


def load(paths):
    return {k: json.load(open(v, encoding="utf-8")) for k, v in paths.items()}


def s1(S):
    fig, ax = plt.subplots(figsize=(10, 4.3))
    x, w = np.arange(len(CATS)), 0.26
    for j, (k, c) in enumerate(zip(S, BLUES)):
        b = S[k]["behavior"]
        v = np.array([b[t]["acc"] for t in CATS])
        lo = np.array([b[t]["acc_lo"] for t in CATS]); hi = np.array([b[t]["acc_hi"] for t in CATS])
        ax.bar(x + (j - 1) * w, v, w, color=c, edgecolor="white", linewidth=1.5, label=k)
        ax.errorbar(x + (j - 1) * w, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333", elinewidth=1, capsize=2)
    ax.axhline(0.5, color="#9c9c9c", lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("accuracy (95% CI)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.set_title("S1. Accuracy by category across model size", pad=22)
    fig.tight_layout(); fig.savefig(R("olcek", "S1_accuracy_by_size.png")); plt.close(fig)


def s2(S):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    names, x, w = list(S), np.arange(len(S)), 0.36
    for j, (coef, c) in enumerate((("same dimension", "#257de0"), ("shared symbol", "#f47230"))):
        r = [S[k]["regression"][coef] for k in names]
        v = np.array([e["beta"] for e in r]); lo = np.array([e["lo"] for e in r]); hi = np.array([e["hi"] for e in r])
        xs = x + (j - 0.5) * w
        ax.bar(xs, v, w, color=c, edgecolor="white", linewidth=1.5, label=coef)
        ax.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333", elinewidth=1, capsize=3)
        for xi, hv, vi in zip(xs, hi, v):
            ax.text(xi, hv + 0.35, f"{vi:+.2f}", ha="center", fontsize=8)
    ax.axhline(0, color="#333", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(-0.8, 15.5)
    ax.set_ylabel("effect on logit(Yes) − logit(No)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("S2. Dimension vs. surface symbols as the model grows")
    fig.tight_layout(); fig.savefig(R("olcek", "S2_regression_by_size.png")); plt.close(fig)


def summary_csv(S):
    with open(R("olcek", "olcek_ozet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "layers_probe_best", "probe_best_acc", "probe_random", "crossover_layer", "attn_peak_layer",
                    "attn_peak", "beta_same_dim", "beta_shared_symbol"] + [f"acc_{c}" for c in CATS])
        for k in S:
            p, q, r, b = S[k]["probe"], S[k]["patching"], S[k]["regression"], S[k]["behavior"]
            w.writerow([k, p["best_layer"], round(p["best_acc"], 3), round(p["random_best"], 3), q["crossover_layer"],
                        q["attn_peak_layer"], round(q["attn_peak"], 3), round(r["same dimension"]["beta"], 2),
                        round(r["shared symbol"]["beta"], 2)] + [round(b[c]["acc"], 3) for c in CATS])


def p3(C):
    B = {k: v["balanced_in_scope_with_extra"] for k, v in C.items()}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, part, title in zip(axs, ("same_dim", "diff_dim"),
                               ("same dimension (answer: Yes)", "different dimension (answer: No)")):
        x, w = np.arange(len(B)), 0.36
        for j, (k, c, lab) in enumerate((("direct_ok", "#9c9c9c", "direct answer"), ("probe_ok", "#257de0", "probe checker"))):
            v = [B[m][k][part] for m in B]
            ax.bar(x + (j - 0.5) * w, v, w, color=c, edgecolor="white", linewidth=1.5, label=lab)
            for xi, vi in zip(x + (j - 0.5) * w, v):
                ax.text(xi, vi + 0.02, f"{vi:.0%}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(list(B)); ax.set_title(title, fontsize=10); ax.set_ylim(0, 1.1)
    axs[0].set_ylabel("accuracy, single-symbol units")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=2, loc="lower center")
    n = B["Qwen3-1.7B"]["probe_ok"]
    fig.suptitle(f"P3. The probe checker works at every model size (n = {n['n_same']} + {n['n_diff']} questions)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(R("deney4_olcek", "P3_checker_by_size.png")); plt.close(fig)


if __name__ == "__main__":
    S, C = load(MAIN), load(CHECKER)
    s1(S); s2(S); summary_csv(S); p3(C)
    for k in S:
        r = S[k]["regression"]
        print(f"{k}: boyut {r['same dimension']['beta']:+.2f}, sembol {r['shared symbol']['beta']:+.2f}, "
              f"probe {S[k]['probe']['best_acc']:.2f}, kontrolcü (dengeli) "
              f"{C[k]['balanced_in_scope_with_extra']['probe_ok']['balanced']:.2f}")
