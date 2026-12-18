"""Shared loading and normalisation for the replication scripts. Run every script from the repository root."""
import re
from itertools import combinations
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
RESULTS = ROOT / "results"
BRANCHES = ["Ideational", "Linguistic", "Social"]
MODES = ["C", "CL", "L"]
FLAGS = ["refusal", "agentic", "safety", "robustness"]
ANNOTATORS = ["A1", "A2", "A3", "LLM"]


def load_corpus() -> pd.DataFrame:
    """The 263-dataset census with derived columns (primary branch, category, region, task, year)."""
    df = pd.read_csv(DATA / "datasets_263.csv").set_index("dataset_id")
    df["pbranch"] = df["Branch"].map(primary_branch)
    df["pcat"] = df["Category"].map(clean_category)
    df["region"] = df["Geographical diversity (culture)"].map(macro_region)
    df["ptask"] = df["Task type"].map(primary_task)
    df["yr"] = df["Date"].map(year)
    rep = df["representational_mode"].astype(str).str.strip().str.upper()
    df["rep"] = rep.where(rep.isin(MODES))
    df["is_analysed"] = df["analysed"].eq("Yes")
    return df


def load_labels() -> pd.DataFrame:
    """Per-annotator mode and protocol labels on the 123 analysed datasets (long format)."""
    return pd.read_csv(DATA / "validation_labels.csv")


def load_taxonomy_labels() -> dict:
    """{dataset_id: {annotator: set of 'Branch :: Category'}} for datasets with >= 2 taxonomy annotations."""
    t = pd.read_csv(DATA / "taxonomy_labels.csv")
    out = {}
    for r in t.itertuples():
        out.setdefault(r.dataset_id, {})[r.annotator] = set(s.strip() for s in str(r.branch_categories).split(";"))
    return out


def ratings(labels: pd.DataFrame, column: str) -> dict:
    """{dataset_id: {annotator: label}} for one nominal column, missing labels dropped."""
    out = {}
    for r in labels[["dataset_id", "annotator", column]].dropna().itertuples(index=False):
        out.setdefault(r[0], {})[r[1]] = r[2]
    return out


# ---------------- normalisers (identical to the paper's figure scripts) ----------------
def primary_branch(v):
    if not isinstance(v, str): return None
    t = v.split(",")[0].strip().lower()
    if t.startswith("idea"): return "Ideational"
    if t.startswith("ling"): return "Linguistic"
    if t.startswith("soc"): return "Social"
    if t == "all": return "All-three"
    return None


def clean_category(v):
    if not isinstance(v, str): return None
    c = v.split(",")[0].strip().lstrip("([").strip(); cl = c.lower()
    if cl.startswith("values"): return "Values"
    if cl.startswith("styles"): return "Styles/Registers/Genres"
    if cl.startswith("norms"): return "Norms & Morals"
    if cl in ("", "-"): return None
    return c


REGION_RULES = [
    ("Global/Multi", lambda s: any(k in s for k in ["global", "multiple cult", "across the globe", "worldwide", "many countries", "cross-cult"])),
    ("Sub-Saharan Africa", lambda s: any(k in s for k in ["african", "africa", "nigeria", "kenya", "ethiopia", "swahili"]) and "north" not in s),
    ("MENA", lambda s: any(k in s for k in ["arab", "middle east", "northern africa", "north africa", "persia", "iran", "egypt"])),
    ("East Asia", lambda s: any(k in s for k in ["eastern asia", "china", "chinese", "japan", "korea", "korean", "taiwan"])),
    ("South Asia", lambda s: any(k in s for k in ["southern asia", "india", "hindi", "indic", "bangla", "pakistan"])),
    ("Southeast Asia", lambda s: any(k in s for k in ["southeastern asia", "indonesia", "vietnam", "thai", "philippin", "malay"])),
    ("Latin America", lambda s: any(k in s for k in ["south america", "latin", "brazil", "mexico"])),
    ("North America", lambda s: any(k in s for k in ["north america", "united states", "u.s", "us)", "canada"])),
    ("Europe", lambda s: any(k in s for k in ["europe", "central europe", "german", "french", "spanish", "italian", "slovak", "polish", "russian", "nordic", "danish"])),
    ("English-speaking", lambda s: "english-speaking" in s),
]


def macro_region(v):
    if not isinstance(v, str): return None
    s = v.strip().lower()
    if s in ("", "-", "n/a"): return None
    for name, rule in REGION_RULES:
        if rule(s): return name
    return "Other/Unspecified"


def primary_task(v):
    if not isinstance(v, str): return None
    t = re.split(r"[&+]", v)[0].strip()
    return t if t and t != "(blank)" else None


def year(v):
    if not isinstance(v, str): return None
    m = re.search(r"(19|20)\d{2}", v)
    return int(m.group(0)) if m else None


FAMILY = [
    ("XLM-R", lambda s: "xlm-roberta" in s or "xlmr" in s),
    ("RoBERTa", lambda s: "roberta" in s),
    ("mBERT/BERT", lambda s: "bert" in s),
    ("LLaMA", lambda s: "llama" in s),
    ("Mistral/Mixtral", lambda s: "mistral" in s or "mixtral" in s),
    ("GPT-4 family", lambda s: "gpt-4" in s or "gpt4" in s),
    ("GPT-3.5/ChatGPT", lambda s: "gpt-3.5" in s or "chatgpt" in s),
    ("Gemini", lambda s: "gemini" in s), ("Gemma", lambda s: "gemma" in s),
    ("Qwen", lambda s: "qwen" in s), ("Aya", lambda s: s.startswith("aya")),
    ("BLOOM", lambda s: "bloom" in s), ("mT5/T5", lambda s: re.search(r"\bm?t5\b", s)),
    ("mBART/BART", lambda s: "bart" in s), ("Claude", lambda s: "claude" in s),
]


def family(m):
    s = m.strip().lower()
    for name, rule in FAMILY:
        if rule(s): return name
    return None


def families(models_normalized) -> set:
    return {f for f in (family(m) for m in str(models_normalized).split(";")) if f}


# ---------------- agreement statistics ----------------
def krippendorff_alpha_nominal(units) -> float:
    """Nominal Krippendorff's alpha (coincidence-matrix method); `units` is a list of label lists, one per item.
    Items with fewer than two labels are not pairable and are ignored."""
    o = Counter()
    for u in (u for u in units if len(u) >= 2):
        c = Counter(u)
        for a in c:
            for b in c:
                o[(a, b)] += c[a] * (c[b] - (a == b)) / (len(u) - 1)
    n_c = Counter()
    for (a, _), v in o.items():
        n_c[a] += v
    n = sum(n_c.values())
    d_o = sum(v for (a, b), v in o.items() if a != b)
    d_e = sum(n_c[a] * n_c[b] for a in n_c for b in n_c if a != b) / (n - 1)
    return 1 - d_o / d_e


def cohens_kappa(pairs):
    n = len(pairs)
    cats = sorted({v for p in pairs for v in p})
    po = sum(a == b for a, b in pairs) / n
    pe = sum(sum(a == c for a, _ in pairs) * sum(b == c for _, b in pairs) for c in cats) / n ** 2
    return None if pe == 1 else (po - pe) / (1 - pe)


def restrict(r: dict, members) -> dict:
    """Items labelled by every member, keeping only the members' labels."""
    m = set(members)
    return {k: {a: v[a] for a in m} for k, v in r.items() if m <= set(v)}


def jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def pairwise_set_agreement(items: dict) -> dict:
    """Average pairwise Jaccard, any-overlap rate and full-match rate over items with >= 2 annotators."""
    pairs = [(s[a], s[b]) for s in items.values() if len(s) >= 2 for a, b in combinations(sorted(s), 2)]
    full = [all(s[a] == s[b] for a, b in combinations(sorted(s), 2)) for s in items.values() if len(s) >= 2]
    return {"n_items": len(full), "jaccard": sum(jaccard(a, b) for a, b in pairs) / len(pairs),
            "partial": sum(bool(a & b) for a, b in pairs) / len(pairs), "full_match": sum(full) / len(full)}


def majority(values):
    """Majority label, or None on a tie for the top count."""
    c = Counter(values).most_common()
    return None if len(c) > 1 and c[0][1] == c[1][1] else c[0][0]
