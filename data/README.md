# Data

All files are UTF-8 CSV. `dataset_id` is the stable key that joins them.

## `datasets_263.csv`: the census

One row per dataset (263 rows). These are the columns the analyses use:

| Column | Meaning |
|---|---|
| `dataset_id` | Stable identifier (the dataset's row in the working corpus; gaps are the six dropped entries) |
| `Dataset`, `Title`, `Paper link`, `Date`, `bib_citation` | Identification |
| `Branch`, `Category` | Taxonomy assignment by A1. The first listed branch or category is the primary one. `branch_set`, `n_branches` and `is_ideational`, `is_linguistic`, `is_social` give the multi-label view |
| `representational_mode` | A1's census label: `C` (culture-isolating), `CL` (entangled) or `L` (linguistic form) |
| `rep_mode_a1_validation` | A1's label from the validation round, on the 123 analysed datasets only. Mode analyses of the 123 use this column |
| `cultural_framing` | `cultural`, `partial` or `not_cultural`, from three LLM coders (`framing_coder_a/b/c`). `framing_adjudicated` marks the 4 three-way splits, which were assigned *partial*. `framing_source_c` records what the coders read (`pages`, `abstract`, or `title_only` when no PDF was available) |
| `targets_culture` | `Yes` if the framing is cultural or partial |
| `is_llm_eval_paper` | `Yes` if the paper reports an LLM evaluation (the 183-dataset evaluation-audit layer) |
| `analysed` | `Yes` for the 123 datasets that target culture and report an LLM evaluation |
| `refusal`, `agentic`, `safety`, `robustness` | Released protocol flags (`Yes`/`No`), reconciled from three LLM extraction passes |
| `*_status` | The same flags with `Not reported` kept apart from `No`, and `Not applicable` for datasets without an LLM evaluation |
| `models_normalized` | Evaluated models, normalised and separated by `;` |
| `is_generative_eval` | The paper evaluates a decoder-only model |
| `Geographical diversity (culture)` | Free-text region. `src/common.py:macro_region` maps it to macro-regions |
| `Task type` | NLP task. The first listed task is the primary one |
| `Used in original taxonomy`, `Used in the MUREL dataset` | Overlap with Liu et al. (68 datasets) and with MUREL (22 datasets) |

The remaining columns are the original coding sheet: languages, format, data source, translation, label source, venue, and annotator notes.

## `validation_labels.csv`: per-annotator labels on the 123 analysed datasets

Long format, one row per (dataset, annotator).

- **Annotators:** `A1` (all 123), `A2` (79), `A3` (23) and `LLM` (Claude, all 123).
- **Columns:** `rep_mode` and the four protocol flags (`Yes`, `No` or `Not reported`).
- **Empty cells** are labels the annotator did not give.
- **Annotator identities** are pseudonymised as in the paper.

## `taxonomy_labels.csv`: per-annotator taxonomy sets

For the 75 analysed datasets with at least two human taxonomy annotations, `branch_categories` holds the annotator's set of `Branch :: Category` pairs, separated by `;`. The LLM annotator gave no taxonomy labels.

## `adaptations.csv`

The 23 datasets that translate or localise an established parent resource (MMLU, BBQ, CrowS-Pairs, StereoSet, COPA, SQuAD, Natural Questions, TyDi QA, XGLUE, World Values Survey). The paper's appendix on adaptations uses this list.
