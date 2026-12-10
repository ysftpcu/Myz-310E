"""F7: aynı boyutlu çiftlerde SI öneki farkı ile farklı birim adının ayrılması.

Ana deneyin behavior.csv dosyasından F7 figürünü ve önekleri ayıklayan
"ortak kök sembol" regresyonunu üretir. GPU gerekmez.

Kullanım:
    python scripts/onek_analizi.py results/ana_deney/behavior.csv results/ek_analiz
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PFX = ["k", "M", "G", "m", "c"]
ROOTS = {"m", "s", "g", "N", "J", "W", "Pa", "Hz", "V", "eV", "cal", "hp", "lb", "min", "h", "dyn", "bar", "atm"}


def root(u):
    if u in ROOTS:
        return u
    for p in PFX:
        if u.startswith(p) and u[len(p):] in ROOTS:
            return u[len(p):]
    return u


def roots(e):
    return {root(f.rstrip("²³")) for f in re.split(r"[·/]", e) if f and f != "1"}


def cluster_ci(values, pairs, rng, n_boot=2000):
    values, pairs = np.asarray(values, float), np.asarray(pairs)
    uniq = np.unique(pairs)
    idx = {p: np.where(pairs == p)[0] for p in uniq}
    boots = [values[np.concatenate([idx[p] for p in rng.choice(uniq, len(uniq))])].mean() for _ in range(n_boot)]
    return values.mean(), *np.percentile(boots, [2.5, 97.5])


def main(csv_path, out_dir):
    d = pd.read_csv(csv_path)
    d["pair"] = d.u1 + "|" + d.u2
    d["root_overlap"] = [int(len(roots(a) & roots(b)) > 0) for a, b in zip(d.u1, d.u2)]
    rng = np.random.default_rng(0)

    alias = d[d.cat == "same_dim_alias"]
    groups = [
        ("same symbol\n(J + J)", d[d.cat == "identical"]),
        ("SI-prefix variant\n(m + km, V + mV)", alias[alias.root_overlap == 1]),
        ("different unit name\n(s + h, J + eV, Pa + atm)", alias[alias.root_overlap == 0]),
    ]
    stats = [cluster_ci(g.correct, g.pair, rng) for _, g in groups]
    for (name, g), s in zip(groups, stats):
        print(f"{name.splitlines()[0]:22s} n={len(g):4d}  doğruluk {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}]")

    # Regresyon: LD ~ aynı boyut + ortak kök sembol + bileşik birim (özdeş çiftler hariç)
    m = d[d.cat != "identical"]
    X = np.c_[np.ones(len(m)), m.same, m.root_overlap, m.composite]
    beta = np.linalg.lstsq(X, m.ld.values, rcond=None)[0]
    print("β (sabit, aynı boyut, ortak kök sembol, bileşik):", np.round(beta, 2))

    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "axes.axisbelow": True, "axes.titleweight": "bold"})
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    v = np.array([s[0] for s in stats]); lo = np.array([s[1] for s in stats]); hi = np.array([s[2] for s in stats])
    ax.bar(x, v, color="#257de0", width=0.6, edgecolor="white", linewidth=2)
    ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333", elinewidth=1.2, capsize=3)
    for xi, vi in zip(x, v):
        ax.text(xi + 0.07, vi + 0.015, f"{vi:.0%}", ha="left", va="bottom", fontsize=9)
    ax.axhline(0.5, color="#9c9c9c", lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in groups], fontsize=8.5); ax.set_ylim(0, 1.12)
    ax.set_ylabel("accuracy (95% CI)")
    ax.set_title('F7. Same dimension, but is it the same symbol?\nAll three groups should be answered "Yes"')
    fig.tight_layout(); fig.savefig(f"{out_dir}/F7_prefix_vs_name.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/ana_deney/behavior.csv",
         sys.argv[2] if len(sys.argv) > 2 else "results/ek_analiz")
