#!/usr/bin/env python3
"""Recompute the numbers reported in the paper and check each against the printed value.

Writes results/paper_numbers.md (one row per number: where it appears, what it is, recomputed, printed, OK)
and exits non-zero if any recomputed value differs from the paper. Run from the repository root:
    python src/paper_numbers.py
"""
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
ENCODERS = {"XLM-R", "RoBERTa", "mBERT/BERT"}
from common import (RESULTS, DATA, MODES, FLAGS, ANNOTATORS, load_corpus, load_labels, load_taxonomy_labels, ratings,
                    restrict, krippendorff_alpha_nominal, cohens_kappa, pairwise_set_agreement, majority, families)

ROWS = []


def chk(where, what, value, printed, note=""):
    """Record one number. `value` is already formatted the way the paper prints it. A `note` marks a known
    discrepancy in the paper: it is reported but does not fail the run."""
    ROWS.append((where, what, str(value), str(printed), str(value) == str(printed), note))


def pct(a, b, d=1):
    return f"{100 * a / b:.{d}f}" if b else "n/a"


def share(s: pd.Series, d=1):
    """Shares of C/CL/L in a label series, as formatted strings."""
    n = len(s)
    return {m: pct((s == m).sum(), n, d) for m in MODES}


df = load_corpus()
lab = load_labels()
T = load_taxonomy_labels()
adapt = set(pd.read_csv(DATA / "adaptations.csv").dataset_id)
an = df[df.is_analysed].copy()
an["a1"] = an.rep_mode_a1_validation
nonling = an[an.pbranch != "Linguistic"]
conf = lambda s: s.isin(["CL", "L"]).sum()

# =============================== 1. Corpus (263 census) ===============================
S = "§1/§3 corpus"
chk(S, "datasets in the census", len(df), 263)
x = 100 * (df.yr >= 2023).sum() / len(df)
chk(S, "share released since 2023", f"{x:.0f}% (about half)" if 45 <= x <= 55 else f"{x:.0f}%", "49% (about half)")
chk(S, "datasets in the base survey (Liu et al.)", (df["Used in original taxonomy"].astype(str).str.lower() == "yes").sum(), 68)
chk(S, "overlap with MUREL", (df["Used in the MUREL dataset"] == "Yes").sum(), 22)
chk(S, "adaptations of a parent resource", len(adapt), 23)
chk(S, "datasets spanning more than one branch", (df.n_branches > 1).sum(), 52)
pb = df.pbranch.value_counts()
chk("§4.1", "primary Ideational", pb["Ideational"], 208)
chk("§4.1", "primary Ideational %", pct(pb["Ideational"], 263, 0), 79)
chk("§4.1", "primary Linguistic", pb["Linguistic"], 33)
chk("§4.1", "primary Social", pb["Social"], 18)
chk("§4.1", "primary Social %", pct(pb["Social"], 263, 0), 7)
chk("App. fig. 13", "datasets with a primary branch (heatmap denominator)", df.pbranch.isin(["Ideational", "Linguistic", "Social"]).sum(), 259)
chk("§3.1", "multi-label Social", df.is_social.sum(), 54)
chk("§3.1", "multi-label Social %", pct(df.is_social.sum(), 263, 0), 21)
chk("§3.1", "multi-label Linguistic", df.is_linguistic.sum(), 49)
chk("§3.1", "multi-label Ideational", df.is_ideational.sum(), 216)
pc = df.pcat.value_counts()
for c, v in [("Values", 93), ("Knowledge", 53), ("Dialects", 15), ("Styles/Registers/Genres", 18)]:
    chk("§4.1", f"primary category {c}", pc[c], v)
reg = df.region.value_counts()
resolved = df.region.notna() & (df.region != "Other/Unspecified")
chk("App. fig. 14", "datasets with a resolved region", resolved.sum(), 254)
chk("App. fig. 14", "region-unspecified or ambiguous", (~resolved).sum(), 9)
for r, v in [("MENA", 48), ("East Asia", 42), ("Europe", 42), ("Global/Multi", 41), ("Latin America", 6), ("Sub-Saharan Africa", 4)]:
    chk("§4.2 / fig. 14", f"region {r}", reg[r], v)

# =============================== 2. Corpus selection / framing ===============================
S = "§3.2 / App. A"
tc = df.targets_culture.eq("Yes"); llm = df.is_llm_eval_paper.eq("Yes")
chk(S, "datasets that target culture", tc.sum(), 153)
chk(S, "LLM-evaluated datasets (evaluation-audit layer)", llm.sum(), 183)
chk(S, "analysed: target culture and report an LLM evaluation", (tc & llm).sum(), 123)
chk(S, "target culture, no LLM evaluation", (tc & ~llm).sum(), 30)
chk(S, "LLM-evaluated, do not target culture", (~tc & llm).sum(), 60)
coders = df[["framing_coder_a", "framing_coder_b", "framing_coder_c"]]
chk(S, "LLM coders: papers without a PDF (title/metadata only)", (df.framing_source_c == "title_only").sum(), 28)
chk(S, "LLM coders: all three agree", (coders.nunique(axis=1) == 1).sum(), 232)
chk(S, "LLM coders: no majority (assigned partial)", (coders.nunique(axis=1) == 3).sum(), 4)
S = "App. tab. framing"
for f, lab_, n, c, cl, l, p in [("cultural", "Cultural framing", 96, 65, 29, 2, 32), ("partial", "Partial framing", 57, 17, 26, 14, 70),
                                ("not_cultural", "Not cultural", 110, 23, 38, 49, 79)]:
    s = df[df.cultural_framing == f].rep
    chk(S, f"{lab_}: n / C / CL / L / CL+L%", f"{len(s)} / {(s=='C').sum()} / {(s=='CL').sum()} / {(s=='L').sum()} / {pct(conf(s), len(s), 0)}",
        f"{n} / {c} / {cl} / {l} / {p}")
s = df.rep
chk(S, "Full census: n / C / CL / L / CL+L%", f"{len(s)} / {(s=='C').sum()} / {(s=='CL').sum()} / {(s=='L').sum()} / {pct(conf(s), len(s), 0)}", "263 / 105 / 93 / 65 / 60")
s = an.a1
chk(S, "Analysed (A1): n / C / CL / L / CL+L%", f"{len(s)} / {(s=='C').sum()} / {(s=='CL').sum()} / {(s=='L').sum()} / {pct(conf(s), len(s), 0)}", "123 / 70 / 40 / 13 / 43")
chk(S, "L datasets in the census that do not target culture", ((df.rep == "L") & ~tc).sum(), 49)

# =============================== 3. Representational mode (Front One) ===============================
S = "§5 mode"
sh = share(an.a1, 0)
chk(S, "A1 on the 123: C / CL / L %", f"{sh['C']} / {sh['CL']} / {sh['L']}", "57 / 33 / 11")
chk(S, "analysed datasets outside the Linguistic branch", len(nonling), 113)
chk(S, "A1 conflation (CL+L outside Linguistic)", f"{conf(nonling.a1)} of {len(nonling)} ({pct(conf(nonling.a1), len(nonling), 0)}%)", "44 of 113 (39%)")
ling = an[an.pbranch == "Linguistic"]
chk(S, "analysed Linguistic datasets / of them L", f"{len(ling)} / {(ling.a1 == 'L').sum()}", "10 / 9")
chk(S, "analysed Ideational datasets", (an.pbranch == "Ideational").sum(), 106)
for c, v in [("Values", 38), ("Concepts", 44)]:
    s = an[an.pcat == c].a1
    chk(S, f"{c}: CL share (A1)", pct((s == "CL").sum(), len(s), 0), v)
chk(S, "Knowledge datasets among the 123", (an.pcat == "Knowledge").sum(), 19)
copal = an.index[an.Dataset.fillna("").str.contains("COPAL", case=False)]
murel = an.index[an.pcat == "All"]
x = nonling.a1.copy(); x[copal] = "C"
chk("Limitations", "A1 conflation with COPAL-ID recoded C", f"{conf(x)} of {len(x)}", "43 of 113")
x = nonling.drop(index=murel, errors="ignore").a1
chk("Limitations", "A1 conflation without MUREL", f"{conf(x)} of {len(x)}", "43 of 112")

# per-annotator table (tab:per_annotator)
S = "App. tab. per-annotator"
R_mode = ratings(lab, "rep_mode")
branch = an.pbranch
for a, n, c, cl, l, cfl, cn in [("A1", 123, "56.9", "32.5", "10.6", "38.9", 113), ("A2", 78, "76.9", "23.1", "0.0", "18.9", 74),
                                 ("A3", 23, "65.2", "21.7", "13.0", "31.8", 22), ("LLM", 123, "74.0", "18.7", "7.3", "20.4", 113)]:
    s = pd.Series({k: v[a] for k, v in R_mode.items() if a in v})
    sh = share(s)
    chk(S, f"{a}: n / C / CL / L %", f"{len(s)} / {sh['C']} / {sh['CL']} / {sh['L']}", f"{n} / {c} / {cl} / {l}")
    o = s[branch.reindex(s.index) != "Linguistic"]
    chk(S, f"{a}: conflation outside Linguistic (n)", f"{pct(conf(o), len(o))} ({len(o)})", f"{cfl} ({cn})")
mv = pd.Series({k: majority(list(v.values())) for k, v in R_mode.items() if len(v) >= 2})
chk(S, "majority vote: ties excluded", mv.isna().sum(), 13)
mv = mv.dropna(); sh = share(mv)
chk(S, "majority: n / C / CL / L %", f"{len(mv)} / {sh['C']} / {sh['CL']} / {sh['L']}", "110 / 72.7 / 20.9 / 6.4")
o = mv[branch.reindex(mv.index) != "Linguistic"]
chk(S, "majority: conflation outside Linguistic (n)", f"{pct(conf(o), len(o))} ({len(o)})", "20.8 (101)")
mixed = df.rep.copy(); mixed[an.index] = an.a1          # A1: validation label on the 123, census label on the other 60
s = mixed[llm]; sh = share(s)
chk(S, "A1, LLM-evaluated: n / C / CL / L %", f"{len(s)} / {sh['C']} / {sh['CL']} / {sh['L']}", "183 / 47.5 / 32.8 / 19.7")
sh = share(df.rep)
chk(S, "A1 census label, full census: C / CL / L / CL+L %", f"{sh['C']} / {sh['CL']} / {sh['L']} / {pct(conf(df.rep), 263)}", "39.9 / 35.4 / 24.7 / 60.1")
modes_other = []
for a in ["A2", "A3", "LLM"]:
    s = pd.Series({k: v[a] for k, v in R_mode.items() if a in v}); modes_other.append(100 * (s == "C").mean())
modes_other.append(100 * (mv == "C").mean())
chk("§5", "C share range under the other annotators and majority", f"{min(modes_other):.0f}--{max(modes_other):.0f}", "65--77")
shared = [k for k, v in R_mode.items() if {"A1", "A2", "LLM"} <= set(v) and branch[k] != "Linguistic"]
chk("Limitations", "shared A1/A2/LLM subset outside Linguistic", len(shared), 74)
chk("Limitations", "shares on that subset: A1 / A2 / LLM %",
    " / ".join(pct(sum(R_mode[k][a] in ("CL", "L") for k in shared), len(shared), 0) for a in ["A1", "A2", "LLM"]), "39 / 19 / 19")
chk("Limitations", "A3 coded a mode for", sum("A3" in v for v in R_mode.values()), 23)

# mode by year (tab:modeyear)
S = "App. tab. mode by year"
per = lambda y: "<=2022" if y <= 2022 else ("2023" if y == 2023 else ">=2024")
an["per"] = an.yr.map(lambda y: per(y) if pd.notna(y) else None)
chk(S, "analysed datasets with a year", an.per.notna().sum(), 120)
for p, n, c, cl, l, nn, k, cp in [("<=2022", 24, 38, 42, 21, 20, 11, 55), ("2023", 23, 57, 26, 17, 20, 7, 35), (">=2024", 73, 63, 32, 5, 70, 25, 36)]:
    s = an[an.per == p].a1; sh = share(s, 0)
    chk(S, f"{p}: n / C / CL / L %", f"{len(s)} / {sh['C']} / {sh['CL']} / {sh['L']}", f"{n} / {c} / {cl} / {l}")
    o = an[(an.per == p) & (an.pbranch != "Linguistic")].a1
    chk(S, f"{p}: conflation outside Linguistic", f"{pct(conf(o), len(o), 0)}% ({conf(o)} of {len(o)})", f"{cp}% ({k} of {nn})")
for p, cl, l in [("<=2022", 50, 5), ("2023", 30, 5), (">=2024", 33, 3)]:
    o = an[(an.per == p) & (an.pbranch != "Linguistic")].a1
    chk("§5 temporal", f"{p}: CL / L % outside Linguistic", f"{pct((o=='CL').sum(), len(o), 0)} / {pct((o=='L').sum(), len(o), 0)}", f"{cl} / {l}")
df["per"] = df.yr.map(lambda y: per(y) if pd.notna(y) else None)
chk(S, "full census CL+L by period (reference)", " / ".join(pct(conf(df[df.per == p].rep), (df.per == p).sum(), 0) for p in ["<=2022", "2023", ">=2024"]), "75 / 66 / 44",
    note="paper value 66 was computed on the 269-entry corpus before deduplication; on the 263 census 2023 is 29 of 45 = 64%")

# category x mode (tab: primary category)
S = "App. tab. category x mode"
one = an[an.pcat.notna() & (an.pcat != "All")]
chk(S, "analysed datasets with a single primary category", len(one), 122)
one = one.assign(cat=one.pcat.where(one.pbranch != "Social", "Social (any category)"))
for c, n, cc, cl, l in [("Values", 45, 58, 38, 4), ("Norms & Morals", 20, 75, 25, 0), ("Knowledge", 19, 74, 16, 11), ("Concepts", 18, 56, 44, 0),
                        ("Social (any category)", 6, 67, 33, 0), ("Dialects", 5, 0, 0, 100), ("Styles/Registers/Genres", 5, 20, 0, 80), ("Artifacts", 4, 0, 100, 0)]:
    s = one[one.cat == c].a1; sh = share(s, 0)
    chk(S, f"{c}: N / C / CL / L %", f"{len(s)} / {sh['C']} / {sh['CL']} / {sh['L']}", f"{n} / {cc} / {cl} / {l}")

# adaptations (app:parents)
S = "App. adaptations"
ad = df.index.isin(adapt)
sh = share(df[ad].rep, 0)
chk(S, "adaptations, census: C / CL / L / CL+L %", f"{sh['C']} / {sh['CL']} / {sh['L']} / {pct(conf(df[ad].rep), ad.sum(), 0)}", "65 / 17 / 17 / 35")
ind = df[~ad].rep; sh = share(ind)
chk(S, "independent resources, census: n / C / CL / L / CL+L %", f"{len(ind)} / {sh['C']} / {sh['CL']} / {sh['L']} / {pct(conf(ind), len(ind))}", "240 / 37.5 / 37.1 / 25.4 / 62.5")
aa = an[an.index.isin(adapt)]; ai = an[~an.index.isin(adapt)]
sh = share(aa.a1, 0)
chk(S, "analysed adaptations: n / C / CL %", f"{len(aa)} / {sh['C']} / {sh['CL']}", "14 / 86 / 14")
sh = share(ai.a1, 0)
chk(S, "analysed independent: n / C / CL / L / CL+L %", f"{len(ai)} / {sh['C']} / {sh['CL']} / {sh['L']} / {pct(conf(ai.a1), len(ai), 0)}", "109 / 53 / 35 / 12 / 47")
o = ai[ai.pbranch != "Linguistic"].a1
chk(S, "analysed independent outside Linguistic: n / CL+L %", f"{len(o)} / {pct(conf(o), len(o), 0)}", "99 / 42")
chk(S, "adaptations in the Linguistic branch (analysed)", (aa.pbranch == "Linguistic").sum(), 0)
chk(S, "of the 14: refusal / agentic / safety / robustness", " / ".join(str((aa[f] == "Yes").sum()) for f in FLAGS), "4 / 0 / 6 / 7")

# =============================== 4. Models (Front Two) ===============================
S = "§6 models"
fam = Counter(f for m in an.models_normalized for f in families(m))
for f, v in [("LLaMA", 55), ("GPT-4 family", 52), ("mBERT/BERT", 47)]:
    chk(S, f"datasets evaluating {f}", fam[f], v)
S = "Tab. 4 year strata"
for p, n, e, g in [("<=2022", 24, "95.8", "0.0"), ("2023", 23, "69.6", "39.1"), (">=2024", 73, "23.3", "98.6")]:
    s = an[an.per == p]
    enc = sum(bool(families(m) & ENCODERS) for m in s.models_normalized)    # T5/BART count as neither
    chk(S, f"{p}: n / encoder-only % / decoder-only %", f"{len(s)} / {pct(enc, len(s))} / {pct(s.is_generative_eval.sum(), len(s))}", f"{n} / {e} / {g}")
s = an[an.per == ">=2024"]
chk("§6", "2024+: datasets evaluating a decoder-only model", f"{s.is_generative_eval.sum()}/{len(s)}", "72/73")
x = 100 * sum("GPT-4 family" in families(m) for m in s.models_normalized) / len(s)
chk("§6", "2024+: GPT-4 family share", f"{x:.0f}% (nearly two-thirds)" if 60 <= x < 66.7 else f"{x:.0f}%", "63% (nearly two-thirds)")

# =============================== 5. Protocol flags (Front Two) ===============================
S = "§7 / fig. 4 / App. tab. flags"
for f, y, nr, no, ub in [("refusal", "13.0", "32.5", "54.5", "45.5"), ("agentic", "2.4", "6.5", "91.1", "8.9"),
                         ("safety", "22.0", "28.5", "49.6", "50.4"), ("robustness", "42.3", "13.8", "43.9", "56.1")]:
    st = an[f + "_status"]
    chk(S, f"{f}: Yes / Not reported / No / upper bound %",
        f"{pct((st=='Yes').sum(), 123)} / {pct((st=='Not reported').sum(), 123)} / {pct((st=='No').sum(), 123)} / {pct(st.isin(['Yes','Not reported']).sum(), 123)}",
        f"{y} / {nr} / {no} / {ub}")
chk(S, "count Yes: refusal / agentic / safety / robustness", " / ".join(str((an[f] == "Yes").sum()) for f in FLAGS), "16 / 3 / 27 / 52")
s = an[an.per == ">=2024"]
chk("§7", "2024+: refusal / agentic / safety / robustness %", " / ".join(pct((s[f] == "Yes").sum(), len(s), 0 if f == "robustness" else 1) for f in FLAGS), "17.8 / 4.1 / 27.4 / 53")
S = "App. tab. protocol per annotator"
for a, n, vals in [("A1", "123", "8.1 / 17.1 / 26.8 / 61.8"), ("A2", "79", "16.5 / 8.9 / 21.8 / 79.7"), ("A3", "23", "13.0 / 17.4 / 8.7 / 47.8"),
                   ("LLM", "123", "11.4 / 11.4 / 22.8 / 44.7")]:
    sub = lab[lab.annotator == a]
    chk(S, f"{a}: n / refusal / agentic / safety / robustness %", f"{sub.refusal.notna().sum()} / " + " / ".join(pct((sub[f] == 'Yes').sum(), sub[f].notna().sum()) for f in FLAGS), f"{n} / {vals}")
chk(S, "A2 labelled safety for", lab[lab.annotator == "A2"].safety.notna().sum(), 78)
ns, ties, vals = [], [], []
for f in FLAGS:
    m = pd.Series({k: majority(list(v.values())) for k, v in ratings(lab, f).items() if len(v) >= 2})
    ties.append(str(m.isna().sum())); m = m.dropna(); ns.append(str(len(m))); vals.append(pct((m == "Yes").sum(), len(m)))
chk(S, "majority: ties per flag", " / ".join(ties), "4 / 10 / 5 / 21")
chk(S, "majority: n per flag", " / ".join(ns), "119 / 113 / 118 / 102")
chk(S, "majority: refusal / agentic / safety / robustness %", " / ".join(vals), "8.4 / 9.7 / 22.9 / 61.8")

# mode x protocol (app:parents, last paragraph)
S = "App. mode x protocol"
c_, cl_ = nonling[nonling.a1 == "C"], nonling[nonling.a1 != "C"]
chk(S, "C / CL+L datasets outside Linguistic", f"{len(c_)} / {len(cl_)}", "69 / 44")
for f, a, b in [("refusal", 19, 7), ("safety", 19, 32), ("agentic", 1, 2), ("robustness", 42, 41)]:
    chk(S, f"{f}: C % / CL+L %", f"{pct((c_[f]=='Yes').sum(), len(c_), 0)} / {pct((cl_[f]=='Yes').sum(), len(cl_), 0)}", f"{a} / {b}")
k = sum((an[f] == "Yes").astype(int) for f in FLAGS)
chk(S, "analysed datasets evaluating all four / three / none", f"{(k == 4).sum()} / {(k == 3).sum()} / {(k == 0).sum()}", "0 / 5 / 54")

# =============================== 6. Agreement ===============================
S = "§3.3 / App. tab. IAA"
NOM = ["rep_mode", "refusal", "agentic", "safety", "robustness"]
exp = {"rep_mode": ("0.37", "0.57", "0.32"), "refusal": ("0.54", "0.85", "0.48"), "agentic": ("0.64", "0.81", "0.42"),
       "safety": ("0.80", "0.78", "0.55"), "robustness": ("0.30", "0.50", "0.26")}
for c in NOM:
    R = ratings(lab, c)
    two = restrict(R, ["A1", "LLM"])
    a_two = krippendorff_alpha_nominal(list(v.values()) for v in two.values())
    multi = [v for v in R.values() if len(v) >= 2]
    unan = sum(len(set(v.values())) == 1 for v in multi) / len(multi)
    a_all = krippendorff_alpha_nominal(list(v.values()) for v in multi)
    chk(S, f"{c}: N / A1-LLM alpha / unanimous / alpha all", f"{len(multi)} / {a_two:.2f} / {unan:.2f} / {a_all:.2f}", f"123 / {' / '.join(exp[c])}")
st = pairwise_set_agreement(T)
chk(S, "taxonomy: N / full match / Jaccard / any-overlap", f"{st['n_items']} / {st['full_match']:.2f} / {st['jaccard']:.2f} / {st['partial']:.3f}", "75 / 0.08 / 0.41 / 0.892")
R = ratings(lab, "rep_mode")
def ms(c):
    multi = [v for v in ratings(lab, c).values() if len(v) >= 2]
    return sum(Counter(v.values()).most_common(1)[0][1] / len(v) for v in multi) / len(multi)
chk("App. agreement", "average majority share, all annotators: mode / robustness", f"{ms('rep_mode'):.2f} / {ms('robustness'):.2f}", "0.84 / 0.81")
S = "App. fig. multilevel"
n_nom = sorted({len(restrict(ratings(lab, c), ["A1", "A2", "LLM"])) for c in NOM})
chk(S, "+A2: datasets on the nominal dimensions", "--".join(map(str, n_nom)), "78--79")
chk(S, "+A2: datasets on the taxonomy", pairwise_set_agreement(restrict(T, ["A1", "A2"]))["n_items"], 69)
chk(S, "+A3: datasets on the nominal dimensions", len(restrict(ratings(lab, "rep_mode"), ANNOTATORS)), 23)
chk(S, "+A3: datasets on the taxonomy", pairwise_set_agreement(restrict(T, ["A1", "A2", "A3"]))["n_items"], 60)
# conflation range across annotators (abstract, §1, §5)
rng = []
for a in ANNOTATORS:
    s = pd.Series({k: v[a] for k, v in R_mode.items() if a in v}); o = s[branch.reindex(s.index) != "Linguistic"]
    rng.append(100 * conf(o) / len(o))
chk("Abstract / §1 / §5", "conflation range across annotators", f"{min(rng):.0f}--{max(rng):.0f}%", "19--39%")
fl = []
for f in FLAGS:
    # the paper rounds the one-decimal table values half-up (A2 refusal 16.46 -> 16.5 -> 17)
    v = [round(100 * (lab[lab.annotator == a][f] == "Yes").sum() / lab[lab.annotator == a][f].notna().sum(), 1) for a in ANNOTATORS]
    fl.append(f"{int(min(v) + 0.5)}--{int(max(v) + 0.5)}")
chk("§7", "annotator ranges: refusal / agentic / safety / robustness %", " / ".join(fl), "8--17 / 9--17 / 9--27 / 45--80")

# =============================== output ===============================
RESULTS.mkdir(exist_ok=True)
bad = [r for r in ROWS if not r[4] and not r[5]]
known = [r for r in ROWS if not r[4] and r[5]]
with open(RESULTS / "paper_numbers.md", "w") as fh:
    fh.write(f"# Paper numbers, recomputed\n\n{sum(r[4] for r in ROWS)} of {len(ROWS)} checked numbers match the paper exactly; "
             f"{len(known)} known discrepancy, {len(bad)} unexplained.\n\n")
    fh.write("| Where | What | Recomputed | Paper | |\n|---|---|---|---|---|\n")
    for w, what, v, p, ok, note in ROWS:
        fh.write(f"| {w} | {what} | {v} | {p} | {'✓' if ok else '✗ ' + note} |\n")
print(f"{sum(r[4] for r in ROWS)} of {len(ROWS)} numbers match the paper (results/paper_numbers.md)")
for w, what, v, p, _, note in known:
    print(f"  KNOWN     {w}: {what}: recomputed {v}, paper {p} -- {note}")
for w, what, v, p, _, _ in bad:
    print(f"  MISMATCH  {w}: {what}: recomputed {v}, paper {p}")
sys.exit(1 if bad else 0)
