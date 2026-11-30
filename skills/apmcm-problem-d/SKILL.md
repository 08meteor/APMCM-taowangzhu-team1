---
name: apmcm-problem-d
description: Use for this team's 2026 APMCM Problem D work involving its finalized data, surrogate models, QUBO, solver analysis, figures, and manuscript claims.
---

# APMCM 2026 Problem D

Use this project skill together with the repository's `AGENTS.md` and `docs/modeling_plan.md`. The Python implementation is the source of truth for the current workflow. Keep paper statements within the evidence and scope documented there.

## Repository map

- `data/raw/`: local official CSV files; never edit or commit the raw files.
- `modeling/features/pubchem_elements.csv`: fixed element-property lookup used by the model.
- `modeling/surrogate/models.py`: feature encoding, Ridge baselines, LightGBM, XGBoost, and metrics.
- `modeling/evaluation/screening.py`: Q1 model comparison and file 04 predictions.
- `modeling/qubo/optimization.py`: Q2/Q3 scores and pairwise-interaction QUBO matrices.
- `modeling/solver/annealing.py`: local classical simulated-annealing and coefficient-precision runs.
- `modeling/evaluation/audit_public.py`: retrospective comparison with versioned public-source snapshots.
- `charts/scripts/figures.py`: quantitative figures from result CSVs.
- `modeling/results/`, `charts/outputs/`: generated artifacts; retain their provenance and do not substitute them for raw labels.

## Data and validation rules

1. Preserve the supplied 02/03/04 split and the official CSV `V` labels. Recomputing the penalty formula is a consistency check, not a replacement label source.
2. `gap = 0` means metallicity. It is not a missing value.
3. Q1 trains on 02, selects/reports on 03, and predicts 04. File 04 has no official `V` labels. Never claim its predictions are verified true labels or official hits.
4. 02 and 03 contain no `V = 0` examples. Do not report zero-violation recall from these splits.
5. A public-database comparison of file 04 is retrospective and uses saved predictions. Label it as a public-source audit, not an official blind test or experimental validation.
6. Do not use `id` as a feature. Q2/Q3 candidate scoring may only use A/B/X and descriptors computed from the fixed element table.

## Model specification

- Compare Ridge, Ridge with A-B terms, LightGBM, and XGBoost on the official training/validation design.
- The nonlinear model ablation includes categorical-only and physical-descriptor versions. Descriptors include atomic number, electronegativity, atomic radius, ionization energy, electron affinity, side-wise A/B values, absolute differences, means, and imputation indicators.
- Fit `log1p(V)` and convert predictions back with `expm1`; clip predictions to nonnegative values as implemented.
- Q1 file 04 predictions use the LightGBM physical-descriptor configuration fit on 02.
- Q2/Q3 use the same descriptor LightGBM teacher refit on 02+03, then score the supplied full candidate pools.

## QUBO and solver claims

- Q2 fixes X=NO2 and uses 52 A bits plus 52 B bits. Q3 selects from O3, NO2, and FO2 and uses 52 A bits, 52 B bits, and 3 X bits.
- Preserve A/B/X main effects and pairwise A-B, A-X, and B-X interactions in the score projection. The projection approximates the LightGBM teacher; report its measured error and do not call it an exact polynomial representation of the tree model.
- Enforce one-hot constraints for each selected group. Keep the matrix, variable order, penalty, constant offset, and solver settings together.
- `annealing.py` runs licensed local classical SA and an integer-coefficient precision sweep. It does not run a quantum processor or SPQC. Do not report hardware shots, task counts, hardware stability, or DFT calls without separate actual run logs.

## Commands

Run commands from the repository root after placing official CSVs in `data/raw/` and installing `requirements.txt`:

```bash
python -m modeling.evaluation.screening data/raw --out modeling/results
python -m modeling.qubo.optimization data/raw --out modeling/results
python -m modeling.solver.annealing --out modeling/results
python charts/scripts/figures.py
```

The Kaiwu SDK is installed separately through the competition platform. Never commit credentials, license files, or the local SDK wheel. Do not say a run is reproducible unless the actual commands, inputs, package versions, and resulting status have been checked.

## Writing and analysis

- Distinguish supplied labels, validation results, predictions, retrospective external matches, and unavailable holdout truth.
- Give the data split, metric definition, seed, and model/QUBO configuration beside reported figures.
- Prefer the checked-in scripts and outputs over older prose notes when they conflict. If a script or the latest user instruction changes the method, update `docs/modeling_plan.md`, relevant directory README files, and this skill in the same change.
- Keep quantitative figures generated from CSV. Do not use generated illustrations as measured-data plots.
