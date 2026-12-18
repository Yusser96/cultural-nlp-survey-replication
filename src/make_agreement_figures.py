#!/usr/bin/env python3
"""Agreement figures of the paper, recomputed from data/validation_labels.csv and data/taxonomy_labels.csv:

  F12_agreement_overview   appendix  Krippendorff's alpha across all annotators + taxonomy Jaccard / any-overlap
  F8_agreement_multilevel  appendix  agreement by nested annotator group (LLM+A1, +A2, +A3)
  F13_kappa_<dimension>    appendix  pairwise Cohen's kappa per nominal dimension
Run from the repository root: python src/make_agreement_figures.py
"""
import logging, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FIG, ANNOTATORS, load_labels, load_taxonomy_labels, ratings, restrict,
                    krippendorff_alpha_nominal, cohens_kappa, pairwise_set_agreement)

logging.getLogger("fontTools").setLevel(logging.ERROR)
NOM = ["rep_mode", "refusal", "agentic", "safety", "robustness"]
LABEL = {"rep_mode": "Mode", "refusal": "Refusal", "agentic": "Agentic", "safety": "Safety", "robustness": "Robustness"}
TITLE = {"rep_mode": "Representational mode", "refusal": "Refusal", "agentic": "Agentic", "safety": "Safety",
         "robustness": "Robustness"}
LEVELS = [["LLM", "A1"], ["LLM", "A1", "A2"], ["LLM", "A1", "A2", "A3"]]   # nested annotator groups
C_MODE, C_PROT, C_TAX, C_TAX2 = "#0071BC", "#A93C93", "#00997D", "#7FC8B6"
INK, MUT = "#1F2A37", "#5B6675"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, not Type 3 (ACL production)
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png")
    plt.close(fig); print("  wrote", name)


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", visible=False)


def main():
    lab = load_labels()
    R = {c: ratings(lab, c) for c in NOM}
    T = load_taxonomy_labels()
    tax_all = pairwise_set_agreement(T)

    # ---------------- F12: overall agreement by dimension ----------------
    labels = ["Representational mode", "Refusal", "Agentic", "Safety", "Robustness",
              "Taxonomy (Jaccard)", "Taxonomy (any overlap)"]
    values = [krippendorff_alpha_nominal(list(v.values()) for v in R[c].values()) for c in NOM] + \
             [round(tax_all["jaccard"], 3), round(tax_all["partial"], 3)]
    colors = [C_MODE] + [C_PROT] * 4 + [C_TAX, C_TAX2]
    fig, ax = plt.subplots(figsize=(3.6, 2.25))
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.grid(axis="y", visible=False)
    ys = np.arange(len(values))[::-1]
    ax.barh(ys, values, color=colors, height=0.64)
    for y, v in zip(ys, values):
        ax.text(v + 0.015, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 1.0); ax.set_xlabel("Agreement")
    save(fig, "F12_agreement_overview")

    # ---------------- F8: agreement by nested annotator group ----------------
    xl = [LABEL[c] for c in NOM] + ["Taxonomy\n(Jaccard)"]
    shades = ["#9CC3E6", "#4A90C8", "#0B4F8A"]
    fig, ax = plt.subplots(figsize=(6.6, 2.5)); despine(ax)
    w = 0.26
    for k, members in enumerate(LEVELS):
        vals, ns = [], []
        for c in NOM:
            sub = restrict(R[c], members)
            vals.append(krippendorff_alpha_nominal(list(v.values()) for v in sub.values())); ns.append(len(sub))
        humans = [a for a in members if a != "LLM"]       # the LLM annotator gave no taxonomy labels
        if len(humans) >= 2:
            st = pairwise_set_agreement(restrict(T, humans))
            vals.append(round(st["jaccard"], 3)); ns.append(st["n_items"])
        else:
            vals.append(np.nan); ns.append(0)
        xs = np.arange(len(xl)) + (k - 1) * w
        ax.bar(xs, vals, width=w, color=shades[k], label=" + ".join(sorted(members, key=ANNOTATORS.index)))
        for x, v, n in zip(xs, vals, ns):
            if not np.isnan(v):
                ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
                ax.text(x, -0.07, f"{n}", ha="center", va="top", fontsize=6, color=MUT)
    ax.set_xticks(range(len(xl)), xl)
    ax.tick_params(axis="x", pad=11)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Agreement")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), title=None)
    ax.text(-0.62, -0.07, "n =", ha="right", va="top", fontsize=6, color=MUT)
    save(fig, "F8_agreement_multilevel")

    # ---------------- F13: pairwise Cohen's kappa heatmaps ----------------
    for c in NOM:
        M = np.full((4, 4), np.nan)
        for i, a in enumerate(ANNOTATORS):
            for j, b in enumerate(ANNOTATORS):
                if i < j:
                    pairs = [(v[a], v[b]) for v in R[c].values() if a in v and b in v]
                    if pairs:
                        kap = cohens_kappa(pairs)
                        M[i, j] = M[j, i] = np.nan if kap is None else round(kap, 3)
        fig, ax = plt.subplots(figsize=(2.15, 1.95))
        im = ax.imshow(np.ma.masked_invalid(M), cmap="RdBu", vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4):
                if i == j:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#EEF0F3"))
                elif not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(M[i, j]) > 0.55 else INK)
        ax.set_xticks(range(4), ANNOTATORS, fontsize=7.5); ax.set_yticks(range(4), ANNOTATORS, fontsize=7.5)
        ax.tick_params(length=0); ax.grid(False)
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(TITLE[c], fontsize=8.5, pad=4, color=INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[-1, 0, 1])
        cb.ax.tick_params(labelsize=6.5); cb.outline.set_visible(False)
        save(fig, f"F13_kappa_{c}")


if __name__ == "__main__":
    main()
