#!/usr/bin/env python3
"""Corpus figures of the paper, from data/datasets_263.csv, written to figures/ (PDF + PNG).

  F7_growth                   Figure 1   datasets by publication year (263 census)
  F4_repmode_branch           Figure 2   representational mode x branch (123 analysed, A1)
  F6_model_families           Figure 3   top-12 evaluated model families (123 analysed)
  F8_missing_dimensions       Figure 4   protocol flags (123 analysed, released annotation)
  F1_branch_category_heatmap  appendix   branch x category (259 census datasets with a primary branch)
  F3_region_longtail          appendix   regions (254 census datasets with a resolved region)
  F2_task_branch              appendix   task type x branch (census)
  F5_repmode_region           appendix   mode x region (117 analysed datasets with a resolved region, A1)
Run from the repository root: python src/make_corpus_figures.py
"""
import logging, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_corpus, family, FIG

warnings.filterwarnings("ignore")
logging.getLogger("fontTools").setLevel(logging.ERROR)   # silence font-subsetting notices

# ---------- aesthetics ----------
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, not Type 3 (ACL production)
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 19, "axes.titlesize": 20, "axes.titleweight": "bold",
    "axes.labelsize": 20, "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
    "xtick.labelsize": 19, "ytick.labelsize": 19,
    "xtick.color": "#222222", "ytick.color": "#222222",
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.7,
    "figure.dpi": 140, "savefig.dpi": 300, "savefig.bbox": "tight",
    "legend.frameon": False, "legend.fontsize": 19,
})
# colorblind-safe Okabe-Ito
CB = ["#0071BC", "#A93C93", "#00997D", "#E8A33D", "#C2609F", "#7FB3E0", "#E7C36B", "#8C8C8C"]
SEQ = "BuPu"

def _txt(im, v):
    r, g, b, _ = im.cmap(im.norm(v))
    lum = 0.2126*r + 0.7152*g + 0.0722*b
    return "#111111" if lum > 0.5 else "white"

def despine(ax, left=True, bottom=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if not left: ax.spines["left"].set_visible(False)
    if not bottom: ax.spines["bottom"].set_visible(False)
    ax.grid(axis="x", visible=False)

def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png")
    plt.close(fig); print("  wrote", name)

def main():
    df = load_corpus()

    stats = {"n_datasets": len(df)}
    BR = ["Ideational", "Linguistic", "Social"]
    REPS = ["C", "CL", "L"]

    # ---- F1 branch x category heatmap ----
    sub = df[df.pbranch.isin(BR) & df.pcat.notna()]
    ct = pd.crosstab(sub.pcat, sub.pbranch).reindex(columns=BR).fillna(0)
    ct = ct.loc[ct.sum(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(ct.values, cmap=SEQ, aspect="auto")
    ax.set_xticks(range(len(BR))); ax.set_xticklabels(BR)
    ax.set_yticks(range(len(ct))); ax.set_yticklabels(ct.index)
    for i in range(len(ct)):
        for j in range(len(BR)):
            v = int(ct.values[i, j])
            if v: ax.text(j, i, v, ha="center", va="center",
                          color=_txt(im, v), fontsize=20, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.7, label="# datasets")
    ax.grid(False); save(fig, "F1_branch_category_heatmap")
    stats["branch_category"] = ct.astype(int).to_dict()

    # ---- F2 task x branch stacked ----
    top_tasks = df.ptask.value_counts().head(8).index
    sub = df[df.ptask.isin(top_tasks) & df.pbranch.isin(BR)]
    ct2 = pd.crosstab(sub.ptask, sub.pbranch).reindex(index=top_tasks, columns=BR).fillna(0)
    fig, ax = plt.subplots(figsize=(7.2, 4.4)); despine(ax)
    bottom = np.zeros(len(ct2))
    for k, b in enumerate(BR):
        ax.barh(range(len(ct2)), ct2[b], left=bottom, color=CB[k], label=b, height=0.7)
        bottom += ct2[b].values
    TASK_SHORT = {"QA": "QA", "classification (non-sentiment analysis)": "classification (other)",
                  "classification (sentiment analysis/hate detection, etc.)": "classification (sentiment, hate)",
                  "structured prediction": "structured prediction", "machine reading comprehension": "reading comprehension",
                  "other": "other", "machine translation": "machine translation",
                  "sentence-level-generation task": "sentence generation"}
    ax.set_yticks(range(len(ct2))); ax.set_yticklabels([TASK_SHORT.get(t, t[:28]) for t in ct2.index])
    ax.invert_yaxis(); ax.set_xlabel("# datasets")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.2)
    save(fig, "F2_task_branch")

    # ---- F3 region long-tail ----
    rc = df.region.value_counts()
    rc = rc[rc.index != "Other/Unspecified"]
    fig, ax = plt.subplots(figsize=(7.0, 4.2)); despine(ax)
    ax.bar(range(len(rc)), rc.values, color=CB[0])
    ax.set_xticks(range(len(rc))); ax.set_xticklabels(rc.index, rotation=40, ha="right")
    ax.set_ylabel("# datasets"); save(fig, "F3_region_longtail"); stats["region"] = rc.to_dict()

    # ---- F4 rep_mode x branch: analysed datasets (target culture + LLM evaluation), A1 validation labels ----
    an = df.is_analysed
    df["rep_an"] = df.rep_mode_a1_validation   # A1's validation label on the 123 analysed datasets
    sub = df[an & df.rep_an.notna() & df.pbranch.isin(BR)].assign(rep=lambda x: x.rep_an)
    ct4 = pd.crosstab(sub.pbranch, sub.rep).reindex(index=BR, columns=REPS).fillna(0)
    fig, ax = plt.subplots(figsize=(6.4, 4.2)); despine(ax)
    bottom = np.zeros(len(ct4)); cmap = {"C": "#0071BC", "CL": "#E8A33D", "L": "#A93C93"}
    labels = {"C": "C culture-isolating", "CL": "CL entangled", "L": "L linguistic form"}
    for r in REPS:
        ax.bar(range(len(ct4)), ct4[r], bottom=bottom, color=cmap[r], label=labels[r], width=0.6)
        bottom += ct4[r].values
    ax.set_xticks(range(len(ct4))); ax.set_xticklabels(ct4.index)
    ax.set_ylabel("# datasets"); ax.legend(); save(fig, "F4_repmode_branch")
    stats["rep_mode"] = df.rep.value_counts().to_dict()
    stats["rep_mode_analysed"] = df[an].rep_an.value_counts().to_dict()
    stats["rep_branch"] = ct4.astype(int).to_dict()

    # ---- F5 rep_mode x region ----
    sub = df[an & df.rep_an.notna() & df.region.notna() & (df.region != "Other/Unspecified")].assign(rep=lambda x: x.rep_an)
    ct5 = pd.crosstab(sub.region, sub.rep).reindex(columns=REPS).fillna(0)
    ct5 = ct5.loc[ct5.sum(1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(7.0, 4.4)); despine(ax)
    bottom = np.zeros(len(ct5))
    for r in REPS:
        ax.barh(range(len(ct5)), ct5[r], left=bottom, color=cmap[r], label=labels[r], height=0.72)
        bottom += ct5[r].values
    ax.set_yticks(range(len(ct5))); ax.set_yticklabels(ct5.index); ax.invert_yaxis()
    ax.set_xlabel("# datasets")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
    save(fig, "F5_repmode_region")

    # ---- F6 model families (curated LLM-eval) ----
    ev = df[an]
    fam = {}
    for _, r in ev.iterrows():
        seen = set()
        for m in str(r.get("models_normalized", "")).split(";"):
            f = family(m)
            if f and f not in seen: seen.add(f)
        for f in seen: fam[f] = fam.get(f, 0) + 1
    fs = pd.Series(fam).sort_values(ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(7.0, 4.4)); despine(ax)
    colors = ["#0071BC" if "GPT" in i or i in ("Gemini","Claude","Gemma","Qwen","Aya","LLaMA","Mistral/Mixtral","BLOOM") else "#A93C93" for i in fs.index]
    ax.barh(range(len(fs)), fs.values, color=colors)
    ax.set_yticks(range(len(fs))); ax.set_yticklabels(fs.index); ax.invert_yaxis()
    ax.set_xlabel("# datasets evaluating this family")
    save(fig, "F6_model_families"); stats["model_families"] = fs.astype(int).to_dict()

    # ---- F7 growth over time ----
    yr = df.yr.dropna().astype(int)
    yr = yr[(yr >= 2004) & (yr <= 2026)]
    vc = yr.value_counts().sort_index()
    cum = vc.cumsum()
    fig, ax = plt.subplots(figsize=(7.0, 4.0)); despine(ax)
    ax.bar(vc.index, vc.values, color=CB[5], alpha=0.85, label="per year")
    ax2 = ax.twinx(); ax2.plot(cum.index, cum.values, color="#A93C93", lw=2.2, marker="o", ms=3, label="cumulative")
    ax2.set_ylabel("cumulative", color="#A93C93"); ax2.grid(False)
    for s in ["top"]: ax2.spines[s].set_visible(False)
    ax.set_xlabel("year"); ax.set_ylabel("datasets / year")
    save(fig, "F7_growth")
    stats["per_year"] = {int(k): int(v) for k, v in vc.items()}

    # ---- F8 missing dimensions ----
    n = len(ev); dims = ["refusal", "agentic", "safety", "robustness"]
    pct = {d: 100*(ev[d] == "Yes").mean() for d in dims}
    labels8 = {"refusal": "Refusal", "agentic": "Agency",
               "safety": "Safety", "robustness": "Robustness"}
    fig, ax = plt.subplots(figsize=(6.6, 4.2)); despine(ax)
    order = sorted(dims, key=lambda d: pct[d])
    vals = [pct[d] for d in order]
    bars = ax.barh(range(len(order)), vals, color="#A93C93", height=0.6)
    ax.barh(range(len(order)), [100-v for v in vals], left=vals, color="#EDEDED", height=0.6)
    for i, d in enumerate(order):
        ax.text(vals[i]+1.5, i, f"{vals[i]:.1f}% present", va="center", fontsize=19, color="#444")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels8[d] for d in order], fontsize=20)
    ax.tick_params(axis="x", labelsize=19)
    ax.set_xlim(0, 100); ax.set_xlabel(f"% of analysed datasets (n={n})", fontsize=18)
    ax.grid(False)
    save(fig, "F8_missing_dimensions")
    stats["n_llm_eval"] = int(n)
    stats["missing_dims_pct"] = {d: round(pct[d], 1) for d in dims}
    print("rep_mode (census):", df.rep.value_counts().to_dict(), "| n analysed:", n, "| flags %:", {d: round(pct[d], 1) for d in dims})


if __name__ == "__main__":
    main()
