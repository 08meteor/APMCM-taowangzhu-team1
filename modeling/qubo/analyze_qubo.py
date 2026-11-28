#!/usr/bin/env python3
"""Reproduce M4 quadratic-surrogate, penalty-scan, and SPQC precision checks.

This script reads the M3 coefficient JSON and the supplied Castelli pools, then
writes all M4 artifacts below modeling/results/qubo. It does not use a licensed
Kaiwu solver or submit any job to cloud/hardware. The penalty sampler is a small,
deterministic-by-seed NumPy/Python single-bit Metropolis simulated annealer used
as an offline reference; exact structured enumeration is reported separately.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw"
M3 = ROOT / "modeling" / "results" / "surrogate"
OUT = ROOT / "modeling" / "results" / "qubo"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt(value: float, digits: int = 12) -> float:
    return float(round(float(value), digits))


def rank_ids(ids: list[int], scores: np.ndarray) -> dict[int, int]:
    order = sorted(range(len(ids)), key=lambda i: (float(scores[i]), ids[i]))
    return {ids[i]: rank + 1 for rank, i in enumerate(order)}


def overlap_at(ranks_a: dict[int, int], ranks_b: dict[int, int], k: int) -> int:
    aa = {i for i, r in ranks_a.items() if r <= k}
    bb = {i for i, r in ranks_b.items() if r <= k}
    return len(aa & bb)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def load_model() -> dict:
    raw = json.loads((M3 / "M3_最终模型系数与特征.json").read_text(encoding="utf-8"))
    names = raw["feature_names"]
    values = np.asarray(raw["coefficients"], dtype=float)
    coef = dict(zip(names, values))
    a = [name[2:] for name in names if name.startswith("A_") and "_X_" not in name]
    b = [name[2:] for name in names if name.startswith("B_") and "_X_" not in name]
    x = [name[2:] for name in names if name.startswith("X_")]
    assert len(a) == 52 and len(b) == 52 and len(x) == 7
    am = np.array([coef[f"A_{e}"] for e in a])
    bm = np.array([coef[f"B_{e}"] for e in b])
    xm = np.array([coef[f"X_{e}"] for e in x])
    ax = np.array([[coef[f"A_{ae}_X_{xe}"] for xe in x] for ae in a])
    bx = np.array([[coef[f"B_{be}_X_{xe}"] for xe in x] for be in b])
    return {
        "raw": raw,
        "coef": coef,
        "a": a,
        "b": b,
        "x": x,
        "am": am,
        "bm": bm,
        "xm": xm,
        "ax": ax,
        "bx": bx,
        "intercept": float(raw["intercept"]),
        "a_idx": {v: i for i, v in enumerate(a)},
        "b_idx": {v: i for i, v in enumerate(b)},
        "x_idx": {v: i for i, v in enumerate(x)},
    }


def score_rows(model: dict, rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    ia = np.array([model["a_idx"][r["A"]] for r in rows], dtype=int)
    ib = np.array([model["b_idx"][r["B"]] for r in rows], dtype=int)
    ix = np.array([model["x_idx"][r["X"]] for r in rows], dtype=int)
    z = (model["intercept"] + model["am"][ia] + model["bm"][ib]
         + model["xm"][ix] + model["ax"][ia, ix] + model["bx"][ib, ix])
    # Match M3's target post-processing: clip log1p prediction below 0, then expm1.
    vhat = np.expm1(np.clip(z, 0.0, 30.0))
    return z, vhat


def make_problem(model: dict, mode: str) -> dict:
    if mode == "Q2":
        xno2 = model["x_idx"]["NO2"]
        var_names = [f"A_{e}" for e in model["a"]] + [f"B_{e}" for e in model["b"]]
        ca = model["am"] + model["ax"][:, xno2]
        cb = model["bm"] + model["bx"][:, xno2]
        q = np.zeros((104, 104), dtype=float)
        np.fill_diagonal(q, np.r_[ca, cb])
        const = model["intercept"] + model["xm"][xno2]
        groups = [np.arange(0, 52), np.arange(52, 104)]
        return {"mode": mode, "names": var_names, "q0": q, "const0": const,
                "groups": groups, "a": ca, "b": cb,
                "xmain": np.array([0.0]), "ax": np.zeros((52, 1)),
                "bx": np.zeros((52, 1)), "xlabels": ["NO2"],
                "x_var_indices": np.array([], dtype=int)}

    xlabels = ["O3", "NO2", "FO2"]
    xidx = [model["x_idx"][x] for x in xlabels]
    var_names = ([f"A_{e}" for e in model["a"]]
                 + [f"B_{e}" for e in model["b"]]
                 + [f"X_{e}" for e in xlabels])
    n = 107
    q = np.zeros((n, n), dtype=float)
    ix_a = np.arange(52)
    ix_b = np.arange(52, 104)
    ix_x = np.arange(104, 107)
    np.fill_diagonal(q, np.r_[model["am"], model["bm"], model["xm"][xidx]])
    for ai in range(52):
        for jj, xi in enumerate(xidx):
            q[ai, 104 + jj] = model["ax"][ai, xi]
            q[52 + ai, 104 + jj] = model["bx"][ai, xi]
    groups = [ix_a, ix_b, ix_x]
    return {"mode": mode, "names": var_names, "q0": q,
            "const0": model["intercept"], "groups": groups,
            "a": model["am"], "b": model["bm"],
            "xmain": model["xm"][xidx], "ax": model["ax"][:, xidx],
            "bx": model["bx"][:, xidx], "xlabels": xlabels,
            "x_var_indices": ix_x}


def add_penalty(problem: dict, p: float) -> tuple[np.ndarray, float]:
    q = problem["q0"].copy()
    const = float(problem["const0"])
    for g in problem["groups"]:
        q[g, g] -= p
        const += p
        for ii, i in enumerate(g):
            for j in g[ii + 1:]:
                q[i, j] += 2.0 * p
    return q, const


def prefix_sums(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(arr, kind="stable")
    return np.r_[0.0, np.cumsum(arr[order])], order


def patterns(problem: dict):
    pa, oa = prefix_sums(problem["a"])
    pb, ob = prefix_sums(problem["b"])
    if problem["mode"] == "Q2":
        for ka in range(53):
            for kb in range(53):
                raw = problem["const0"] + pa[ka] + pb[kb]
                vio = (ka - 1) ** 2 + (kb - 1) ** 2
                yield raw, vio, (ka, kb), (oa[:ka], ob[:kb], np.array([], dtype=int))
    else:
        px, ox = prefix_sums(problem["xmain"])
        for mask in range(8):
            chosen = np.array([j for j in range(3) if mask & (1 << j)], dtype=int)
            kx = len(chosen)
            aa = problem["a"] + (problem["ax"][:, chosen].sum(axis=1) if kx else 0.0)
            bb = problem["b"] + (problem["bx"][:, chosen].sum(axis=1) if kx else 0.0)
            paa, oaa = prefix_sums(aa)
            pbb, obb = prefix_sums(bb)
            xscore = float(problem["xmain"][chosen].sum()) if kx else 0.0
            for ka in range(53):
                for kb in range(53):
                    raw = problem["const0"] + xscore + paa[ka] + pbb[kb]
                    vio = (ka - 1) ** 2 + (kb - 1) ** 2 + (kx - 1) ** 2
                    yield raw, vio, (ka, kb, kx), (oaa[:ka], obb[:kb], chosen)


def penalty_analysis(problem: dict) -> dict:
    all_patterns = list(patterns(problem))
    feasible_opt = min(raw for raw, v, counts, _ in all_patterns if v == 0)
    threshold = max([0.0] + [(feasible_opt - raw) / v
                              for raw, v, _, _ in all_patterns if v > 0])
    # 5% margin and a 0.01 floor in the log1p(V) objective scale.
    margin = max(0.01, abs(threshold) * 0.05)
    pstar = threshold + margin
    return {"patterns": all_patterns, "feasible_opt": feasible_opt,
            "threshold": threshold, "margin": margin, "pstar": pstar}


def exact_penalty_state(problem: dict, p: float, analysis: dict) -> dict:
    best_energy = float("inf")
    best_raw = float("inf")
    best_counts = None
    infeasible_tie = False
    for raw, vio, counts, _ in analysis["patterns"]:
        energy = raw + p * vio
        if energy < best_energy - 1e-10:
            best_energy, best_raw, best_counts = energy, raw, counts
            infeasible_tie = (vio > 0)
        elif abs(energy - best_energy) <= 1e-10 and vio > 0:
            infeasible_tie = True
    # A ground state is robustly feasible only when no infeasible pattern ties it.
    feasible = bool(best_energy >= analysis["feasible_opt"] - 1e-9 and not infeasible_tie)
    return {"exact_ground_energy": best_energy, "exact_ground_objective": best_raw,
            "exact_counts": best_counts, "exact_ground_feasible": feasible}


def qubo_energy(q: np.ndarray, x: np.ndarray, const: float = 0.0) -> float:
    # Avoid BLAS warnings from Kaiwu's NumPy runtime; Q is small and upper-triangular.
    xx = np.asarray(x, dtype=float)
    return float(np.sum(q * np.outer(xx, xx)) + const)


def metropolis_sa(q: np.ndarray, p: float, n_groups: list[np.ndarray], seed: int,
                  temp_levels: int = 48, sweeps_per_temp: int = 2) -> np.ndarray:
    """One random-start, single-bit Metropolis SA read on an upper-triangular Q."""
    rng = random.Random(seed)
    n = q.shape[0]
    x = np.fromiter((rng.randrange(2) for _ in range(n)), dtype=np.int8, count=n)
    h = q + q.T
    diag = np.diag(q)
    field = np.sum(h * x.astype(float)[None, :], axis=1)
    # The penalty changes from a random half-full group by about O(P*n); start hot.
    max_group = max(len(g) for g in n_groups)
    t0 = max(0.2, 2.0 * p * max_group, 5.0 * float(np.max(np.sum(np.abs(q), axis=1))))
    temps = np.geomspace(t0, 0.002, temp_levels)
    for temp in temps:
        for _ in range(sweeps_per_temp * n):
            i = rng.randrange(n)
            xi = int(x[i])
            grad = field[i] + diag[i] - 2.0 * diag[i] * xi
            delta = (1 - 2 * xi) * grad
            if delta <= 0.0 or rng.random() < math.exp(-float(delta) / float(temp)):
                flip = 1 - 2 * xi
                x[i] = 1 - xi
                field += h[:, i] * flip
    return x


def counts_for(problem: dict, x: np.ndarray) -> tuple[int, ...]:
    return tuple(int(x[g].sum()) for g in problem["groups"])


def violation_from_counts(counts: tuple[int, ...]) -> int:
    return sum((k - 1) ** 2 for k in counts)


def objective_repair(problem: dict, state: np.ndarray) -> np.ndarray:
    """Project to one-hot groups and refine by exact conditional coordinate choices."""
    out = state.astype(np.int8, copy=True)
    if problem["mode"] == "Q2":
        # No A-B interaction: the exact one-hot minimizer is the projection optimum.
        out[:] = 0
        out[int(np.argmin(problem["a"]))] = 1
        out[52 + int(np.argmin(problem["b"]))] = 1
        return out
    # Start with minimum-contribution representatives of active groups, if any.
    a_active = np.flatnonzero(out[:52])
    b_active = np.flatnonzero(out[52:104])
    x_active = np.flatnonzero(out[104:107])
    ai = int(a_active[0]) if len(a_active) else int(np.argmin(problem["a"]))
    bi = int(b_active[0]) if len(b_active) else int(np.argmin(problem["b"]))
    xi = int(x_active[0]) if len(x_active) else int(np.argmin(problem["xmain"]))
    for _ in range(20):
        old = (ai, bi, xi)
        ai = int(np.argmin(problem["a"] + problem["ax"][:, xi]))
        bi = int(np.argmin(problem["b"] + problem["bx"][:, xi]))
        xi = int(np.argmin(problem["xmain"] + problem["ax"][ai, :] + problem["bx"][bi, :]))
        if (ai, bi, xi) == old:
            break
    out[:] = 0
    out[ai] = 1
    out[52 + bi] = 1
    out[104 + xi] = 1
    return out


def spins_for_candidates(problem: dict, rows: list[dict[str, str]], model: dict) -> np.ndarray:
    n = len(problem["names"])
    xmat = np.zeros((len(rows), n), dtype=np.int8)
    for rix, r in enumerate(rows):
        ai = model["a_idx"][r["A"]]
        bi = model["b_idx"][r["B"]]
        xmat[rix, ai] = 1
        xmat[rix, 52 + bi] = 1
        if problem["mode"] == "Q3":
            xi = problem["xlabels"].index(r["X"])
            xmat[rix, 104 + xi] = 1
    return xmat


def matrix_csv(path: Path, matrix: np.ndarray, names: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variable", *names])
        for n, row in zip(names, matrix):
            w.writerow([n, *[fmt(v, 12) for v in row]])


def coefficient_json(problem: dict, q: np.ndarray, const: float, p: float,
                     threshold: float, kaiwu_info: dict | None = None) -> dict:
    linear = {name: fmt(q[i, i]) for i, name in enumerate(problem["names"])
              if abs(q[i, i]) > 1e-14}
    quadratic = []
    for i in range(q.shape[0]):
        for j in range(i + 1, q.shape[1]):
            if abs(q[i, j]) > 1e-14:
                quadratic.append({"i": i, "j": j, "var_i": problem["names"][i],
                                  "var_j": problem["names"][j], "coefficient": fmt(q[i, j])})
    return {
        "problem": problem["mode"],
        "selected_model": "transfer__log1p__a10",
        "objective": "M3 final model raw log1p(V_hat); monotone with clipped V_hat on supplied pools",
        "matrix_convention": "upper triangular Q; binary energy x^T Q x + constant",
        "variable_order": problem["names"],
        "onehot_groups": [[int(i) for i in g] for g in problem["groups"]],
        "onehot_group_names": ["A", "B"] + (["X in {O3,NO2,FO2}"] if problem["mode"] == "Q3" else []),
        "onehot_penalty_P": fmt(p),
        "exact_penalty_threshold": fmt(threshold),
        "qubo_constant": fmt(const),
        "linear_coefficients": linear,
        "quadratic_coefficients": quadratic,
        "kaiwu_precision_check": kaiwu_info,
    }


def create_figures(summary: dict, quant_records: list[dict], penalty_records: list[dict]) -> None:
    import os
    mpl_cache = Path("/private/tmp/m4_matplotlib")
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/m4_cache")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for mode in ("Q2", "Q3"):
        rr = [r for r in penalty_records if r["problem"] == mode]
        axes[0].plot([r["penalty_P"] for r in rr], [r["exact_ground_feasible"] for r in rr],
                     marker="o", label=f"{mode} exact ground state")
        axes[0].plot([r["penalty_P"] for r in rr], [r["sample_feasibility_rate"] for r in rr],
                     marker="s", linestyle="--", label=f"{mode} SA sample rate")
    axes[0].set(xlabel="One-hot penalty P", ylabel="Feasible fraction / indicator",
                ylim=(-0.05, 1.05), title="Penalty scan")
    axes[0].legend(fontsize=7, ncol=2, loc="upper left", framealpha=0.9)
    q3 = [r for r in quant_records if r["problem"] == "Q3" and r["pool"] == "full"]
    if q3:
        axes[1].scatter([r["p1_log1p_score"] for r in q3],
                        [r["quantized_log1p_score"] for r in q3], s=7, alpha=0.4)
        vals = [r["p1_log1p_score"] for r in q3]
        lo, hi = min(vals), max(vals)
        axes[1].plot([lo, hi], [lo, hi], color="#555555", linewidth=1, label="identity")
    axes[1].set(xlabel="M3 final P1 log1p score", ylabel="8-bit Ising log1p score",
                title="Quantized Q3 pool scores")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.90, wspace=0.30)
    fig.savefig(FIGURES / "M4_罚项扫描与8位量化.png", dpi=180)
    plt.close(fig)


def main() -> None:
    for d in (TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    model = load_model()
    train = read_csv(DATA / "02_castelli_train.csv")
    val = read_csv(DATA / "03_castelli_val.csv")
    labels = {int(r["id"]): float(r["V"]) for r in train + val}
    holdout_pred = {int(r["id"]): float(r["V_hat"])
                    for r in read_csv(M3 / "tables/M3_04_最终预测_3703行.csv")}
    pools = {
        "Q2": read_csv(DATA / "07_castelli_q2_pool.csv"),
        "Q3": read_csv(DATA / "08_castelli_q3_pool.csv"),
    }
    blinds = {
        "Q2": {int(r["id"]) for r in read_csv(DATA / "11_castelli_q2_pool_blind.csv")},
        "Q3": {int(r["id"]) for r in read_csv(DATA / "12_castelli_q3_pool_blind.csv")},
    }

    score_metrics = []
    ranking_rows: dict[str, list[dict]] = {}
    problems = {m: make_problem(model, m) for m in ("Q2", "Q3")}
    analyses = {m: penalty_analysis(problems[m]) for m in problems}
    penalty_records = []
    quant_records = []
    model_validation = []

    # Verify the coefficient decoder against the saved M3 predictions on blind rows.
    for mode, rows in pools.items():
        z, vhat = score_rows(model, rows)
        blind_ix = [i for i, r in enumerate(rows) if int(r["id"]) in holdout_pred]
        blind_ids = [int(rows[i]["id"]) for i in blind_ix]
        current = np.array([vhat[i] for i in blind_ix], dtype=float)
        saved = np.array([holdout_pred[i] for i in blind_ids], dtype=float)
        diffs = np.abs(current - saved)
        current_ranks = rank_ids(blind_ids, current)
        saved_ranks = rank_ids(blind_ids, saved)
        model_validation.append({
            "problem": mode, "holdout_overlap_n": len(blind_ix),
            "max_abs_Vhat_diff_vs_M3_saved_04": fmt(float(np.max(diffs)) if len(diffs) else 0.0),
            "mean_abs_Vhat_diff_vs_M3_saved_04": fmt(float(np.mean(diffs)) if len(diffs) else 0.0),
            "spearman_rank_vs_M3_saved_04": fmt(spearman(current, saved)),
            "top10_overlap_vs_M3_saved_04": overlap_at(current_ranks, saved_ranks, 10),
            "top50_overlap_vs_M3_saved_04": overlap_at(current_ranks, saved_ranks, 50),
        })

    # Exact structured penalty threshold, robust P, matrices, quantized Ising and pool rankings.
    kaiwu_version = importlib.metadata.version("kaiwu")
    from kaiwu import qubo_matrix_to_ising_matrix
    from kaiwu.preprocess import calculate_ising_matrix_bit_width

    for mode, rows in pools.items():
        problem = problems[mode]
        analysis = analyses[mode]
        threshold = analysis["threshold"]
        pstar = analysis["pstar"]
        qstar, cstar = add_penalty(problem, pstar)
        qfile = TABLES / f"M4_{mode}_QUBO_penalized_Pstar.csv"
        matrix_csv(qfile, qstar, problem["names"])
        coeff_file = TABLES / f"M4_{mode}_QUBO_coefficients.json"

        ising, offset = qubo_matrix_to_ising_matrix(qstar)
        ising = np.asarray(ising, dtype=float)
        qpen = qstar - problem["q0"]
        ising_obj, offset_obj = qubo_matrix_to_ising_matrix(problem["q0"])
        ising_pen, offset_pen = qubo_matrix_to_ising_matrix(qpen)
        ising_obj = np.asarray(ising_obj, dtype=float)
        ising_pen = np.asarray(ising_pen, dtype=float)
        bit_info = calculate_ising_matrix_bit_width(ising, bit_width=8)
        max_abs = float(np.max(np.abs(ising)))
        uniform_scale = 127.0 / max_abs if max_abs > 0 else 1.0
        # Keep the one-hot penalty exact on every feasible state. The penalty-only
        # Ising coefficients are multiples of P/4, so choose scale=4m/P and round
        # only the business-objective component to nearest integer.
        m_units = max(1, int(math.floor(uniform_scale * pstar / 4.0)))
        scale = 1.0
        ising8 = None
        penalty8 = None
        objective8 = None
        while m_units >= 1:
            scale = 4.0 * m_units / pstar
            objective8 = np.rint(ising_obj * scale).astype(np.int16)
            penalty_scaled = ising_pen * scale
            penalty8 = np.rint(penalty_scaled).astype(np.int16)
            if np.max(np.abs(penalty_scaled - penalty8)) > 1e-7:
                raise AssertionError(f"{mode}: one-hot penalty is not on the expected P/4 grid")
            ising8 = objective8 + penalty8
            if int(ising8.min()) >= -128 and int(ising8.max()) <= 127:
                break
            m_units -= 1
        if ising8 is None or int(ising8.min()) < -128 or int(ising8.max()) > 127:
            # This fallback remains safe but does not preserve the penalty exactly.
            scale = uniform_scale
            ising8 = np.rint(ising * scale).astype(np.int16)
            objective8 = np.rint(ising_obj * scale).astype(np.int16)
            penalty8 = np.rint(ising_pen * scale).astype(np.int16)
        max_objective_coeff_error = float(np.max(np.abs(ising_obj - objective8.astype(float) / scale)))
        objective_score_error_bound = float(np.sum(np.abs(ising_obj - objective8.astype(float) / scale)))
        uniform8 = np.rint(ising * uniform_scale).astype(np.int16)
        assert int(ising8.min()) >= -128 and int(ising8.max()) <= 127
        names_with_ref = problem["names"] + ["reference_spin"]
        matrix_csv(TABLES / f"M4_{mode}_Ising_raw.csv", ising, names_with_ref)
        matrix_csv(TABLES / f"M4_{mode}_Ising_8bit_integer.csv", ising8, names_with_ref)
        precision_info = {
            "installed_kaiwu_distribution_version": kaiwu_version,
            "sdk_bit_width_helper": {
                "precision": (float(bit_info["precision"]) if np.isfinite(bit_info["precision"]) else "infinite"),
                "multiplier": (float(bit_info["multiplier"]) if np.isfinite(bit_info["multiplier"]) else "infinite"),
                "interpretation": "SDK 1.0.7 exact precision helper returned infinity for non-grid-aligned Ridge decimals; explicit uniform scale plus nearest-integer rounding is used below.",
            },
            "quantization_strategy": "penalty-preserving structured quantization; one-hot Ising penalty kept on exact integer grid, business Ising coefficients rounded separately",
            "penalty_grid_multiplier_units_m": m_units,
            "penalty_preserving_scale": scale,
            "simple_uniform_scale_comparator": uniform_scale,
            "integer_min": int(ising8.min()), "integer_max": int(ising8.max()),
            "max_business_coefficient_rounding_error": max_objective_coeff_error,
            "conservative_log1p_energy_error_bound_L1": objective_score_error_bound,
            "signed_int8_range_check": True,
            "matrix_dimension_before_reference_spin": len(problem["names"]),
            "matrix_dimension_with_reference_spin": len(names_with_ref),
            "sdk_offset": float(offset),
            "warning": "Offline coefficient check only; hardware dimension quota/license not verified.",
        }
        coeff_file.write_text(json.dumps(coefficient_json(problem, qstar, cstar, pstar,
                                                           threshold, precision_info),
                                         ensure_ascii=False, indent=2), encoding="utf-8")

        z, vhat = score_rows(model, rows)
        ids = [int(r["id"]) for r in rows]
        xmat = spins_for_candidates(problem, rows, model).astype(float)
        qubo_scores = np.einsum("bi,ij,bj->b", xmat, problem["q0"], xmat,
                                optimize=True) + problem["const0"]
        p1_rank = rank_ids(ids, vhat)
        q_rank = rank_ids(ids, qubo_scores)
        spins = np.c_[2.0 * xmat - 1.0, np.ones(len(rows))]
        qz = np.einsum("bi,ij,bj->b", spins, ising, spins, optimize=True) * -1.0 + float(offset) + cstar
        quant = np.einsum("bi,ij,bj->b", spins, ising8.astype(float), spins,
                          optimize=True) * (-1.0 / scale) + float(offset_obj + offset_pen) + cstar
        quant_vhat = np.expm1(np.clip(quant, 0.0, 30.0))
        vhat_error = quant_vhat - vhat
        quant_penalty_energy = (np.einsum("bi,ij,bj->b", spins, penalty8.astype(float), spins,
                                          optimize=True) * (-1.0 / scale)
                                + float(offset_pen) + len(problem["groups"]) * pstar)
        max_quantized_penalty_residual = float(np.max(np.abs(quant_penalty_energy)))
        max_ising_conversion_error = float(np.max(np.abs(qz - z)))
        if max_ising_conversion_error > 1e-8:
            raise AssertionError(f"{mode}: QUBO-to-Ising mismatch {max_ising_conversion_error}")
        quant_rank = rank_ids(ids, quant)
        err = quant - z
        full_pool_name = "full"
        q2_blind_set = blinds[mode]
        rank_rows = []
        for i, r in enumerate(rows):
            rid = ids[i]
            observed = labels.get(rid)
            rank_rows.append({
                "P1_rank": p1_rank[rid], "QUBO_rank": q_rank[rid], "Ising8_rank": quant_rank[rid],
                "id": rid, "formula": r["formula"], "A": r["A"], "B": r["B"], "X": r["X"],
                "a_eq_b": r["a_eq_b"], "log1p_score": fmt(z[i]), "V_hat": fmt(vhat[i]),
                "QUBO_energy_feasible": fmt(qubo_scores[i]), "Ising8_equivalent_score": fmt(quant[i]),
                "observed_V": "" if observed is None else fmt(observed),
                "label_available": observed is not None,
                "is_holdout_blind": rid in q2_blind_set,
            })
        rank_rows.sort(key=lambda r: r["P1_rank"])
        ranking_rows[mode] = rank_rows
        fields = ["P1_rank", "QUBO_rank", "Ising8_rank", "id", "formula", "A", "B", "X",
                  "a_eq_b", "log1p_score", "V_hat", "QUBO_energy_feasible",
                  "Ising8_equivalent_score", "observed_V", "label_available", "is_holdout_blind"]
        write_csv(TABLES / f"M4_{mode}_full_pool_排名与标签.csv", fields, rank_rows)
        blind_rows = [r for r in rank_rows if r["is_holdout_blind"]]
        write_csv(TABLES / f"M4_{mode}_blind_pool_排名.csv", fields, blind_rows)

        p1r = p1_rank
        metrics = {
            "problem": mode, "pool": "full", "n_candidates": len(rows),
            "spearman_P1_vs_exact_QUBO": spearman(z, qubo_scores),
            "top10_overlap_P1_QUBO": overlap_at(p1r, q_rank, 10),
            "top50_overlap_P1_QUBO": overlap_at(p1r, q_rank, 50),
            "max_abs_log1p_energy_error": fmt(float(np.max(np.abs(z - qubo_scores)))),
            "max_abs_Kaiwu_Ising_reconstruction_error": fmt(max_ising_conversion_error),
            "max_abs_quantized_penalty_residual_on_feasible_pool": fmt(max_quantized_penalty_residual),
            "spearman_P1_vs_Ising8": spearman(vhat, quant),
            "top10_overlap_P1_Ising8": overlap_at(p1r, quant_rank, 10),
            "top50_overlap_P1_Ising8": overlap_at(p1r, quant_rank, 50),
            "max_abs_quantized_log1p_score_error": fmt(float(np.max(np.abs(err)))),
            "rms_quantized_log1p_score_error": fmt(float(np.sqrt(np.mean(err**2)))),
            "log1p_score_error_L1_bound": fmt(objective_score_error_bound),
            "max_abs_quantized_Vhat_error": fmt(float(np.max(np.abs(vhat_error)))),
            "rms_quantized_Vhat_error": fmt(float(np.sqrt(np.mean(vhat_error**2)))),
            "simple_uniform_top10_overlap": overlap_at(p1r, rank_ids(ids, -np.einsum("bi,ij,bj->b", spins, uniform8.astype(float), spins, optimize=True) / uniform_scale + float(offset) + cstar), 10),
            "simple_uniform_top50_overlap": overlap_at(p1r, rank_ids(ids, -np.einsum("bi,ij,bj->b", spins, uniform8.astype(float), spins, optimize=True) / uniform_scale + float(offset) + cstar), 50),
            "quantized_nonzero_coefficients": int(np.count_nonzero(ising8)),
            "quantized_zeroed_coefficients": int(ising8.size - np.count_nonzero(ising8)),
            "quantized_min_integer": int(ising8.min()), "quantized_max_integer": int(ising8.max()),
            "scale_multiplier": scale,
        }
        score_metrics.append(metrics)
        for pool_name, subset in (("full", rows), ("blind", [r for r in rows if int(r["id"]) in q2_blind_set])):
            sub_ids = [int(r["id"]) for r in subset]
            indices = [ids.index(i) for i in sub_ids]
            subp1 = {i: p1_rank[i] for i in sub_ids}
            subq = {i: q_rank[i] for i in sub_ids}
            sub_quant = {i: quant_rank[i] for i in sub_ids}
            quant_records.extend({"problem": mode, "pool": pool_name,
                                  "p1_log1p_score": float(z[i]), "quantized_log1p_score": float(quant[i])}
                                 for i in indices)

        # Visible-label ranking: restrict to labels actually present in 02/03.
        observed_idx = [i for i, r in enumerate(rows) if ids[i] in labels]
        actual = np.array([labels[ids[i]] for i in observed_idx], dtype=float)
        pred = vhat[observed_idx]
        order = np.argsort(pred, kind="stable")
        actual_order = np.argsort(actual, kind="stable")
        pred_top10 = set(np.array(observed_idx)[order[:10]].tolist())
        actual_top10 = set(np.array(observed_idx)[actual_order[:10]].tolist())
        score_metrics.append({
            "problem": mode, "pool": "visible_labels_only", "n_candidates": len(observed_idx),
            "spearman_P1_Vhat_vs_observed_V": spearman(pred, actual),
            "top10_visible_label_overlap_pred_vs_true": len(pred_top10 & actual_top10),
            "predicted_top10_mean_observed_V": fmt(float(np.mean(actual[order[:10]]))),
            "true_top10_mean_observed_V": fmt(float(np.mean(actual[actual_order[:10]]))),
            "predicted_top10_count_V_lt_1": int(np.sum(actual[order[:10]] < 1.0)),
            "visible_true_zero_count": int(np.sum(actual == 0.0)),
            "scope_note": "02/03 visible subset only; holdout labels are absent and all 19 V=0 cases are in 04.",
        })

        # Ground-state scan and reference-SA sample feasibility.
        vals = sorted(set([0.0, threshold * 0.5, threshold * 0.9, pstar, threshold * 2.0]))
        sample_n = 12
        for pi, p in enumerate(vals):
            exact = exact_penalty_state(problem, p, analysis)
            qpen, cpen = add_penalty(problem, p)
            reads = [metropolis_sa(qpen, p, problem["groups"], 41000 + (0 if mode == "Q2" else 1000) + pi * 100 + j)
                     for j in range(sample_n)]
            read_counts = [counts_for(problem, x) for x in reads]
            read_vio = [violation_from_counts(c) for c in read_counts]
            feasible_reads = [i for i, c in enumerate(read_counts) if all(k == 1 for k in c)]
            raw_obj = [qubo_energy(problem["q0"], x, problem["const0"]) for x in reads]
            penalized = [qubo_energy(qpen, x, cpen) for x in reads]
            exact_feas_obj = analysis["feasible_opt"]
            penalty_records.append({
                "problem": mode, "penalty_P": fmt(p), "threshold_P_exact": fmt(threshold),
                "selected_Pstar": fmt(pstar), "sample_reads": sample_n,
                "sample_feasible_reads": len(feasible_reads),
                "sample_feasibility_rate": len(feasible_reads) / sample_n,
                "sample_mean_group_violation": float(np.mean(read_vio)),
                "best_sample_penalized_energy": fmt(min(penalized)),
                "best_sample_objective_unpenalized": fmt(min(raw_obj)),
                "best_feasible_sample_objective": "" if not feasible_reads else fmt(min(raw_obj[i] for i in feasible_reads)),
                "exact_ground_energy": fmt(exact["exact_ground_energy"]),
                "exact_ground_objective": fmt(exact["exact_ground_objective"]),
                "exact_ground_counts": "|".join(map(str, exact["exact_counts"])),
                "exact_ground_feasible": exact["exact_ground_feasible"],
                "exact_feasible_optimum": fmt(exact_feas_obj),
            })

        # P=0 best SA read and a reproducible one-hot projection/refinement example.
        qzero, czero = add_penalty(problem, 0.0)
        zero_reads = [metropolis_sa(qzero, 0.0, problem["groups"], 91000 + (0 if mode == "Q2" else 1000) + j,
                                    temp_levels=48, sweeps_per_temp=2) for j in range(12)]
        best0 = min(zero_reads, key=lambda x: qubo_energy(problem["q0"], x, problem["const0"]))
        repaired = objective_repair(problem, best0)
        before_counts = counts_for(problem, best0)
        after_counts = counts_for(problem, repaired)
        repair = {
            "problem": mode, "P_before_repair": 0.0,
            "before_group_counts": "|".join(map(str, before_counts)),
            "before_group_violation": violation_from_counts(before_counts),
            "before_unpenalized_objective": fmt(qubo_energy(problem["q0"], best0, problem["const0"])),
            "after_group_counts": "|".join(map(str, after_counts)),
            "after_group_violation": violation_from_counts(after_counts),
            "after_unpenalized_objective": fmt(qubo_energy(problem["q0"], repaired, problem["const0"])),
            "exact_feasible_optimum": fmt(analysis["feasible_opt"]),
            "postrepair_gap_to_exact_feasible": fmt(qubo_energy(problem["q0"], repaired, problem["const0"]) - analysis["feasible_opt"]),
            "method": "group one-hot projection followed by conditional coordinate refinement; reference SA state at P=0",
        }
        if mode == "Q2":
            repair["before_selected_variables"] = ",".join(problem["names"][i] for i in np.flatnonzero(best0))
            repair["after_selected_variables"] = ",".join(problem["names"][i] for i in np.flatnonzero(repaired))
        else:
            repair["before_selected_variables"] = ",".join(problem["names"][i] for i in np.flatnonzero(best0))
            repair["after_selected_variables"] = ",".join(problem["names"][i] for i in np.flatnonzero(repaired))
        problem.setdefault("repair_result", repair)

    # Candidate-pool tables are written after each problem's precision results exist.
    metric_fields = list(dict.fromkeys(k for row in score_metrics for k in row))
    write_csv(TABLES / "M4_保真度与标签排序指标.csv", metric_fields, score_metrics)
    write_csv(TABLES / "M4_模型系数复算校验.csv", list(model_validation[0].keys()), model_validation)
    write_csv(TABLES / "M4_onehot罚系数扫描.csv", list(penalty_records[0].keys()), penalty_records)
    repairs = [problems[m]["repair_result"] for m in ("Q2", "Q3")]
    write_csv(TABLES / "M4_修复前后对比.csv", list(repairs[0].keys()), repairs)

    # Summary for explicit technical check and report.
    penalty_summary = {}
    quant_summary = {}
    for mode in ("Q2", "Q3"):
        penalty_summary[mode] = {
            "threshold": analyses[mode]["threshold"],
            "pstar": analyses[mode]["pstar"],
            "feasible_optimum": analyses[mode]["feasible_opt"],
            "scan": [r for r in penalty_records if r["problem"] == mode],
            "repair": problems[mode]["repair_result"],
        }
        quant_summary[mode] = next(r for r in score_metrics if r["problem"] == mode and r["pool"] == "full")
    summary = {"selected_config": model["raw"]["selected_config"],
               "model_validation": model_validation,
               "penalty": penalty_summary, "quantization": quant_summary,
               "known_label_metrics": [r for r in score_metrics if r.get("pool") == "visible_labels_only"]}
    (TABLES / "M4_结果摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    hw_rows = []
    for mode in ("Q2", "Q3"):
        r = quant_summary[mode]
        hw_rows.append({
            "problem": mode, "official_spec": "SPQC signed 8-bit Ising coefficients [-128,127]",
            "official_spec_source": "https://kaiwu-sdk-docs.qboson.com/zh/latest/source/advanced/precision.html",
            "integer_min": r["quantized_min_integer"], "integer_max": r["quantized_max_integer"],
            "signed_int8_range_pass": r["quantized_min_integer"] >= -128 and r["quantized_max_integer"] <= 127,
            "decision_variables": len(problems[mode]["names"]),
            "reference_spin_dimension": len(problems[mode]["names"]) + 1,
            "hardware_dimension_quota_verified": False,
            "Kaiwu_distribution_version": kaiwu_version,
            "quantization_method": "penalty-preserving structured rounding",
            "scale": r["scale_multiplier"],
            "log1p_score_error_L1_bound": r["log1p_score_error_L1_bound"],
            "quantized_penalty_residual": r["max_abs_quantized_penalty_residual_on_feasible_pool"],
            "P1_vs_Ising8_spearman": r["spearman_P1_vs_Ising8"],
            "top10_overlap": r["top10_overlap_P1_Ising8"],
            "top50_overlap": r["top50_overlap_P1_Ising8"],
            "engineering_decision": "coefficient range passes; ranking distortion remains and hardware quota/license are unverified",
        })
    write_csv(TABLES / "M4_SPQC硬件规格核对表.csv", list(hw_rows[0].keys()), hw_rows)
    create_figures(summary, quant_records, penalty_records)

    # Full report is generated from the same values exported to tables.
    lines = [
        "# M4：二次代理与 QUBO 构造报告", "",
        "## 结论", "",
        "M3 选定模型 `transfer__log1p__a10` 的输入只含 A、B、X one-hot 主效应及 A×X、B×X 交互项，因此在本赛题变量上本来就是二次多项式。M4 将其精确转写成 QUBO；无需再做有损蒸馏。",
        "", "## 4.4 二次代理保真度", "",
        f"M3 配置：`{model['raw']['selected_config']['config_id']}`。Q2 使用 104 个变量（A、B 各 52）；Q3 使用 107 个变量（A、B 各 52，X 为 O3/NO2/FO2）。候选池上的 QUBO 能量逐项等于原始 log1p 评分；表中给出 Spearman、Top-10/50 与量化排名。",
    ]
    for v in model_validation:
        lines.append(f"- {v['problem']}：按 M3 保存的 04 预测复算 {v['holdout_overlap_n']} 个 holdout 候选，最大 V_hat 绝对差 {v['max_abs_Vhat_diff_vs_M3_saved_04']}；rank Spearman={v['spearman_rank_vs_M3_saved_04']:.9f}，Top-10/50 重合 {v['top10_overlap_vs_M3_saved_04']}/10、{v['top50_overlap_vs_M3_saved_04']}/50。")
    lines += ["", "该保真度是同一 M3 最终模型的代数等价核验，并非独立外部验证。可见标签指标只使用 02/03 与 07/08 的交集；04 的真值不可见，README 说明 19 个 V=0 样本全在 04。", "", "## 4.5 one-hot 罚系数扫描", ""]
    for mode in ("Q2", "Q3"):
        p = penalty_summary[mode]
        lines.append(f"- {mode}：精确阈值 P* = {p['threshold']:.8g}；采用带 5%（至少 0.01）裕量的 P = {p['pstar']:.8g}。阈值来自对全部 one-hot cardinality 模式的结构化精确枚举，不是抽样估计。")
        lines.append(f"- {mode} 修复示例：罚项为 0 时参考 SA 的组计数 {p['repair']['before_group_counts']}，违约度 {p['repair']['before_group_violation']}；投影后计数 {p['repair']['after_group_counts']}，未罚业务目标由 {p['repair']['before_unpenalized_objective']} 变为 {p['repair']['after_unpenalized_objective']}，可行最优值为 {p['feasible_optimum']:.8g}。")
        for rr in p["scan"]:
            lines.append(f"  - P={rr['penalty_P']}: 精确基态可行={rr['exact_ground_feasible']}；参考 SA 可行 {rr['sample_feasible_reads']}/{rr['sample_reads']} ({rr['sample_feasibility_rate']:.0%})。")
    lines += ["", "参考采样为本地自编 NumPy/Python 单比特 Metropolis SA（固定随机种子，48 温度层，每层 2n 次翻转，12 reads/罚系数）；它不是 Kaiwu Enterprise SA 或 SPQC 结果。M5 仍须用项目授权的 Kaiwu 求解器复核。", "", "## 4.6 8 位 Ising 量化", ""]
    for mode in ("Q2", "Q3"):
        r = quant_summary[mode]
        lines.append(f"- {mode}：8 位矩阵整数范围 [{r['quantized_min_integer']}, {r['quantized_max_integer']}]；采用罚项保真缩放 {r['scale_multiplier']:.8g}，保守 log1p 能量误差上界 {r['log1p_score_error_L1_bound']:.6g}。量化后池内 Spearman={r['spearman_P1_vs_Ising8']:.6f}，Top-10 重合 {r['top10_overlap_P1_Ising8']}/10，Top-50 重合 {r['top50_overlap_P1_Ising8']}/50；逐候选最大 log1p 误差 {r['max_abs_quantized_log1p_score_error']:.6g}，one-hot 罚项可行态残差 {r['max_abs_quantized_penalty_residual_on_feasible_pool']:.3g}。")
    lines += ["", f"当前可访问 Python 环境的 Kaiwu distribution 版本为 {kaiwu_version}。整数范围按官方文档 [-128,127] 检查；量化时将 one-hot 罚项单独处理并保持可行态惩罚为零。结果显示位宽范围通过，但排序精度下降，因此该矩阵暂不作为真机排名结论；还需评估官方 split/自适应精度流程及设备变量上限。设备账户授权和硬件提交尚未核验。", "", "## 交付文件", "",
              "- `tables/M4_Q2_full_pool_排名与标签.csv`、`tables/M4_Q3_full_pool_排名与标签.csv`：全量池排序、可见标签与量化排序。",
              "- `tables/M4_*_blind_pool_排名.csv`：盲池候选排序。",
              "- `tables/M4_*_QUBO_penalized_Pstar.csv`、`tables/M4_*_QUBO_coefficients.json`：变量顺序、上三角 Q 矩阵、常数与 one-hot 罚项。",
              "- `tables/M4_*_Ising_raw.csv`、`tables/M4_*_Ising_8bit_integer.csv`：SDK 转换矩阵及罚项保真量化矩阵。",
              "- `tables/M4_onehot罚系数扫描.csv`、`tables/M4_修复前后对比.csv`、`tables/M4_保真度与标签排序指标.csv`：罚项、修复和排序指标。",
              "- `tables/M4_SPQC硬件规格核对表.csv`：范围、维数和量化排序核对结果。",
              "- `figures/M4_罚项扫描与8位量化.png`：罚系数及量化结果图。",
              "", "## 规格来源", "", "Kaiwu SDK 参数精度文档：<https://kaiwu-sdk-docs.qboson.com/zh/latest/source/advanced/precision.html>。", ""]
    (OUT / "M4_二次代理与QUBO构造报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "kaiwu_version": kaiwu_version,
                      "model_validation": model_validation,
                      "penalty": {m: {"threshold": analyses[m]["threshold"], "pstar": analyses[m]["pstar"]}
                                  for m in analyses},
                      "quantization": quant_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
