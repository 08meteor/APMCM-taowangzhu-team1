#!/usr/bin/env python3
"""Run reproducible offline simulated-annealing reads for APMCM D Q2/Q3.

Uses the full-precision M4 QUBO matrices and the offline reference SA function
from task4. It does not call the licensed Kaiwu optimizer or hardware backend.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASK4 = ROOT / "modeling" / "results" / "qubo"
OUT = ROOT / "modeling" / "results" / "solver"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
M4_SCRIPT = ROOT / "modeling" / "qubo" / "analyze_qubo.py"

sys.path.insert(0, str(M4_SCRIPT.parent))
import M4_qubo_analysis as m4  # noqa: E402


READS = {"Q2": 100, "Q3_joint": 100, "Q3_O3": 50, "Q3_NO2": 50, "Q3_FO2": 50}
TEMP_LEVELS = 48
SWEEPS_PER_TEMP = 2
T_MIN = 0.002


def _kaiwu_version() -> str:
    try:
        return importlib.metadata.version("kaiwu")
    except importlib.metadata.PackageNotFoundError:
        return "not installed (offline solver)"


def csv_rows(path: Path) -> list[dict[str, str]]:
    return m4.read_csv(path)


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_matrix(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        names = header[1:]
        rows = list(r)
    matrix_names = [row[0] for row in rows]
    if names != matrix_names:
        raise ValueError(f"Matrix row/column order differs: {path}")
    q = np.asarray([[float(v) for v in row[1:]] for row in rows], dtype=float)
    if q.shape != (len(names), len(names)):
        raise ValueError(f"Unexpected matrix shape {q.shape}: {path}")
    return names, q


def fixed_x_problem(model: dict, x_label: str) -> dict:
    xi = model["x_idx"][x_label]
    a = model["am"] + model["ax"][:, xi]
    b = model["bm"] + model["bx"][:, xi]
    q = np.zeros((104, 104), dtype=float)
    np.fill_diagonal(q, np.r_[a, b])
    return {
        "mode": "Q2", "names": [f"A_{e}" for e in model["a"]] + [f"B_{e}" for e in model["b"]],
        "q0": q, "const0": float(model["intercept"] + model["xm"][xi]),
        "groups": [np.arange(0, 52), np.arange(52, 104)], "a": a, "b": b,
        "xmain": np.array([0.0]), "ax": np.zeros((52, 1)), "bx": np.zeros((52, 1)),
        "xlabels": [x_label], "x_var_indices": np.array([], dtype=int), "fixed_x": x_label,
    }


def decode(problem: dict, bits: np.ndarray, candidate_lookup: dict[tuple[str, str, str], dict],
           fallback_x: str | None = None) -> dict | None:
    if any(int(bits[g].sum()) != 1 for g in problem["groups"]):
        return None
    ai = int(np.flatnonzero(bits[:52])[0])
    bi = int(np.flatnonzero(bits[52:104])[0])
    if len(problem["names"]) == 107:
        xi = int(np.flatnonzero(bits[104:107])[0])
        x = problem["xlabels"][xi]
    else:
        x = fallback_x or problem.get("fixed_x", "NO2")
    key = (problem["names"][ai][2:], problem["names"][52 + bi][2:], x)
    return candidate_lookup.get(key)


def rank_value(record: dict | None) -> int | str:
    return "" if record is None else int(record["P1_rank"])


def label_fields(record: dict | None, labels: dict[int, tuple[float, str]], holdout_ids: set[int]) -> dict:
    if record is None:
        return {"candidate_id": "", "formula": "", "P1_rank": "", "label_status": "not_decoded",
                "observed_V": "", "label_source": ""}
    cid = int(record["id"])
    if cid in labels:
        v, src = labels[cid]
        return {"candidate_id": cid, "formula": record["formula"], "P1_rank": int(record["P1_rank"]),
                "label_status": "visible", "observed_V": v, "label_source": src}
    if cid in holdout_ids:
        status = "04 holdout; true V hidden"
    else:
        status = "no supplied label"
    return {"candidate_id": cid, "formula": record["formula"], "P1_rank": int(record["P1_rank"]),
            "label_status": status, "observed_V": "", "label_source": ""}


def variant_problem(model: dict, variant: str, m4_json: dict) -> tuple[dict, np.ndarray, float, float, dict]:
    """Return problem structure, penalized Q, constant, P, and penalty analysis."""
    if variant == "Q2":
        problem = m4.make_problem(model, "Q2")
        coeff_path = TASK4 / "tables/M4_Q2_QUBO_coefficients.json"
        matrix_path = TASK4 / "tables/M4_Q2_QUBO_penalized_Pstar.csv"
        meta = json.loads(coeff_path.read_text(encoding="utf-8"))
        names, q = read_matrix(matrix_path)
        if names != meta["variable_order"]:
            raise AssertionError("Q2 variable order mismatch")
        p = float(meta["onehot_penalty_P"])
        const = float(meta["qubo_constant"])
        analysis = m4.penalty_analysis(problem)
        return problem, q, const, p, analysis
    if variant == "Q3_joint":
        problem = m4.make_problem(model, "Q3")
        coeff_path = TASK4 / "tables/M4_Q3_QUBO_coefficients.json"
        matrix_path = TASK4 / "tables/M4_Q3_QUBO_penalized_Pstar.csv"
        meta = json.loads(coeff_path.read_text(encoding="utf-8"))
        names, q = read_matrix(matrix_path)
        if names != meta["variable_order"]:
            raise AssertionError("Q3 variable order mismatch")
        p = float(meta["onehot_penalty_P"])
        const = float(meta["qubo_constant"])
        analysis = m4.penalty_analysis(problem)
        return problem, q, const, p, analysis
    x_label = variant.removeprefix("Q3_")
    problem = fixed_x_problem(model, x_label)
    analysis = m4.penalty_analysis(problem)
    p = float(analysis["pstar"])
    q, const = m4.add_penalty(problem, p)
    return problem, q, const, p, analysis


def run_variant(variant: str, n_reads: int, model: dict, candidate_rows: list[dict[str, str]],
                candidate_rank: dict[tuple[str, str, str], dict], labels: dict[int, tuple[float, str]],
                holdout_ids: set[int], exact_candidate: dict, seed_start: int) -> tuple[list[dict], dict, dict]:
    problem, q, const, p, analysis = variant_problem(model, variant, {})
    q0, c0 = problem["q0"], float(problem["const0"])
    exact_score = float(exact_candidate["log1p_score"])
    exact_feasible_obj = float(analysis["feasible_opt"])
    if abs(exact_score - exact_feasible_obj) > 1e-8:
        raise AssertionError(f"{variant}: exact pool minimum differs from structured enumeration")

    # M4 stores Q in its upper-triangle form. Verify the saved objective on the
    # exact feasible minimizer before sampling.
    key = (exact_candidate["A"], exact_candidate["B"], exact_candidate["X"])
    exact_bits = np.zeros(len(problem["names"]), dtype=np.int8)
    exact_bits[problem["names"].index(f"A_{key[0]}")] = 1
    exact_bits[problem["names"].index(f"B_{key[1]}")] = 1
    if len(problem["names"]) == 107:
        exact_bits[problem["names"].index(f"X_{key[2]}")] = 1
    if abs(m4.qubo_energy(q0, exact_bits, c0) - exact_score) > 1e-8:
        raise AssertionError(f"{variant}: QUBO objective does not match candidate score")

    n = len(problem["names"])
    max_group = max(len(g) for g in problem["groups"])
    temp0 = max(0.2, 2.0 * p * max_group, 5.0 * float(np.max(np.sum(np.abs(q), axis=1))))
    raw_rows = []
    repaired_hits = 0
    for run_idx in range(n_reads):
        seed = seed_start + run_idx
        bits = m4.metropolis_sa(q, p, problem["groups"], seed,
                                temp_levels=TEMP_LEVELS, sweeps_per_temp=SWEEPS_PER_TEMP)
        counts = m4.counts_for(problem, bits)
        violation = m4.violation_from_counts(counts)
        feasible = violation == 0
        objective = m4.qubo_energy(q0, bits, c0)
        energy = m4.qubo_energy(q, bits, const)
        candidate = decode(problem, bits, candidate_rank,
                           fallback_x=problem.get("fixed_x")) if feasible else None
        gap = "" if not feasible else objective - exact_score
        exact_score_hit = bool(feasible and abs(objective - exact_score) <= 1e-9)
        exact_candidate_hit = bool(candidate is not None and int(candidate["id"]) == int(exact_candidate["id"]))

        repaired = None
        repaired_score = ""
        repaired_rank = ""
        if not feasible:
            repaired_bits = m4.objective_repair(problem, bits)
            repaired = decode(problem, repaired_bits, candidate_rank,
                              fallback_x=problem.get("fixed_x"))
            if repaired is not None and abs(m4.qubo_energy(q0, repaired_bits, c0) - exact_score) <= 1e-9:
                repaired_hits += 1
            if repaired is not None:
                repaired_score = float(m4.qubo_energy(q0, repaired_bits, c0))
                repaired_rank = rank_value(repaired)

        fields = label_fields(candidate, labels, holdout_ids)
        repaired_fields = label_fields(repaired, labels, holdout_ids)
        raw_rows.append({
            "variant": variant, "read": run_idx + 1, "seed": seed,
            "P": p, "temp0": temp0, "temp_min": T_MIN, "temp_levels": TEMP_LEVELS,
            "sweeps_per_temp": SWEEPS_PER_TEMP, "attempted_flips": TEMP_LEVELS * SWEEPS_PER_TEMP * n,
            "raw_bitstring": "".join(map(str, bits.tolist())),
            "onehot_counts": "|".join(map(str, counts)), "onehot_violation": violation,
            "feasible": feasible, "unpenalized_log1p_objective": objective,
            "penalty_energy": energy - objective, "total_qubo_energy": energy,
            "exact_objective": exact_score, "objective_gap_to_exact": gap,
            "exact_score_hit": exact_score_hit, "exact_candidate_hit": exact_candidate_hit,
            **fields,
            "repaired_bitstring": "" if repaired is None else "".join(map(str, repaired_bits.tolist())),
            "repaired_objective": repaired_score, "repaired_P1_rank": repaired_rank,
            "repaired_candidate_id": repaired_fields["candidate_id"],
            "repaired_label_status": repaired_fields["label_status"],
            "repaired_observed_V": repaired_fields["observed_V"],
        })

    feas = [r for r in raw_rows if r["feasible"]]
    best_feas = min(feas, key=lambda r: (r["unpenalized_log1p_objective"], int(r["candidate_id"]))) if feas else None
    best_energy = min(raw_rows, key=lambda r: r["total_qubo_energy"])
    summary = {
        "variant": variant, "n_reads": n_reads, "variables": n,
        "penalty_P": p, "exact_penalty_threshold": float(analysis["threshold"]),
        "exact_feasible_objective": exact_score, "exact_candidate_id": int(exact_candidate["id"]),
        "feasible_reads": len(feas), "feasibility_rate": len(feas) / n_reads,
        "exact_score_hits": sum(bool(r["exact_score_hit"]) for r in raw_rows),
        "exact_score_hit_rate": sum(bool(r["exact_score_hit"]) for r in raw_rows) / n_reads,
        "exact_candidate_hits": sum(bool(r["exact_candidate_hit"]) for r in raw_rows),
        "exact_candidate_hit_rate": sum(bool(r["exact_candidate_hit"]) for r in raw_rows) / n_reads,
        "repaired_to_exact_score_hits": repaired_hits,
        "repairable_infeasible_reads": n_reads - len(feas),
        "best_feasible_objective": "" if best_feas is None else best_feas["unpenalized_log1p_objective"],
        "best_feasible_candidate_id": "" if best_feas is None else best_feas["candidate_id"],
        "best_feasible_P1_rank": "" if best_feas is None else best_feas["P1_rank"],
        "best_feasible_gap": "" if best_feas is None else best_feas["unpenalized_log1p_objective"] - exact_score,
        "best_total_energy_counts": best_energy["onehot_counts"],
        "best_total_energy": best_energy["total_qubo_energy"],
        "mean_feasible_gap": "" if not feas else float(np.mean([r["objective_gap_to_exact"] for r in feas])),
    }
    best_record = best_feas if best_feas else best_energy
    best = {"variant": variant, "sample_best_selection_rule": "lowest unpenalized objective among feasible reads; otherwise lowest QUBO energy",
            "objective_log1p": best_record["unpenalized_log1p_objective"],
            "P1_rank": best_record["P1_rank"], "selected_candidate_id": best_record["candidate_id"],
            "selected_formula": best_record["formula"], "selected_label_status": best_record["label_status"],
            "selected_observed_V": best_record["observed_V"], "selected_label_source": best_record["label_source"],
            "exact_candidate_id": int(exact_candidate["id"]), "exact_formula": exact_candidate["formula"],
            "exact_label_status": label_fields(exact_candidate, labels, holdout_ids)["label_status"],
            "exact_observed_V": label_fields(exact_candidate, labels, holdout_ids)["observed_V"],
            "exact_label_source": label_fields(exact_candidate, labels, holdout_ids)["label_source"],
            "exact_P1_rank": int(exact_candidate["P1_rank"]),
            "best_candidate_exact": bool(best_record["candidate_id"] == int(exact_candidate["id"])),
            "feasibility_rate": summary["feasibility_rate"],
            "exact_candidate_hit_rate": summary["exact_candidate_hit_rate"]}
    return raw_rows, summary, best


def plot_results(summaries: list[dict], fixed_rows: list[dict]) -> None:
    import os
    cache = Path("/private/tmp/m5_matplotlib")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib.pyplot as plt

    labels = [r["variant"] for r in summaries]
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [r["feasibility_rate"] for r in summaries], width, label="Feasibility rate")
    ax.bar(x + width / 2, [r["exact_candidate_hit_rate"] for r in summaries], width, label="Exact optimum hit rate")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction of reads")
    ax.set_title("Offline SA results versus exact pool minima")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "M5_SA成功率.png", dpi=180)
    plt.close(fig)


def main() -> None:
    for d in (TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    model = m4.load_model()
    q2_rows = csv_rows(TASK4 / "tables/M4_Q2_full_pool_排名与标签.csv")
    q3_rows = csv_rows(TASK4 / "tables/M4_Q3_full_pool_排名与标签.csv")
    q3_pool_source = csv_rows(ROOT / "data/raw/08_castelli_q3_pool.csv")
    q2_pool_source = csv_rows(ROOT / "data/raw/07_castelli_q2_pool.csv")
    # Build visible labels while keeping their source explicit.
    labels = {}
    for fname, src in (("02_castelli_train.csv", "02"), ("03_castelli_val.csv", "03")):
        for r in csv_rows(ROOT / "data/raw" / fname):
            labels[int(r["id"])] = (float(r["V"]), src)
    holdout_ids = {int(r["id"]) for r in csv_rows(ROOT / "data/raw/04_castelli_test_holdout.csv")}

    rank_maps = {
        "Q2": {(r["A"], r["B"], r["X"]): r for r in q2_rows},
        "Q3_joint": {(r["A"], r["B"], r["X"]): r for r in q3_rows},
        "Q3_O3": {(r["A"], r["B"], r["X"]): r for r in q3_rows if r["X"] == "O3"},
        "Q3_NO2": {(r["A"], r["B"], r["X"]): r for r in q3_rows if r["X"] == "NO2"},
        "Q3_FO2": {(r["A"], r["B"], r["X"]): r for r in q3_rows if r["X"] == "FO2"},
    }
    full_rows = {"Q2": q2_rows, "Q3_joint": q3_rows}
    exacts = {}
    for variant in READS:
        subset = full_rows["Q2"] if variant == "Q2" else (
            [r for r in q3_rows if r["X"] == variant.removeprefix("Q3_")] if variant != "Q3_joint" else q3_rows)
        exacts[variant] = min(subset, key=lambda r: (float(r["log1p_score"]), int(r["id"])))

    raw_all = []
    summaries = []
    bests = []
    for i, (variant, n_reads) in enumerate(READS.items()):
        raw, summary, best = run_variant(variant, n_reads, model, [], rank_maps[variant],
                                         labels, holdout_ids, exacts[variant],
                                         202611270000 + i * 100000)
        raw_all.extend(raw)
        summaries.append(summary)
        bests.append(best)

    raw_fields = list(dict.fromkeys(k for r in raw_all for k in r))
    write_csv(TABLES / "M5_SA原始运行记录.csv", raw_all, raw_fields)
    write_csv(TABLES / "M5_求解汇总.csv", summaries)
    write_csv(TABLES / "M5_最优候选与标签核验.csv", bests)

    # Compare the three fixed-X exact and annealed minima with the joint Q3 result.
    joint = next(r for r in bests if r["variant"] == "Q3_joint")
    joint_exact_score = float(next(r for r in summaries if r["variant"] == "Q3_joint")["exact_feasible_objective"])
    fixed_rows = []
    q3_exact_by_x = {}
    for x in ("O3", "NO2", "FO2"):
        variant = f"Q3_{x}"
        best = next(r for r in bests if r["variant"] == variant)
        summ = next(r for r in summaries if r["variant"] == variant)
        subset = [r for r in q3_rows if r["X"] == x]
        exact = min(subset, key=lambda r: (float(r["log1p_score"]), int(r["id"])))
        q3_exact_by_x[x] = exact
        fixed_rows.append({
            "X_fixed": x, "reads": READS[variant], "penalty_P": summ["penalty_P"],
            "exact_subproblem_candidate": int(exact["id"]), "exact_subproblem_formula": exact["formula"],
            "exact_subproblem_log1p_score": float(exact["log1p_score"]),
            "exact_subproblem_global_Q3_rank": int(exact["P1_rank"]),
            "joint_exact_gap": float(exact["log1p_score"]) - joint_exact_score,
            "SA_best_candidate": best["selected_candidate_id"], "SA_best_formula": best["selected_formula"],
            "SA_best_global_Q3_rank": best["P1_rank"],
            "SA_best_gap_to_fixed_exact": float(summ["best_feasible_gap"] or 0.0),
            "SA_feasibility_rate": summ["feasibility_rate"],
            "SA_exact_candidate_hit_rate": summ["exact_candidate_hit_rate"],
        })
    min_fixed_score = min(float(r["exact_subproblem_log1p_score"]) for r in fixed_rows)
    joint_exact = next(r for r in q3_rows if int(r["id"]) == int(joint["exact_candidate_id"]))
    for r in fixed_rows:
        r["min_of_three_fixed_X_scores"] = min_fixed_score
        r["fixed_decomposition_matches_joint_exact"] = abs(min_fixed_score - joint_exact_score) <= 1e-9
        r["joint_exact_candidate_X"] = joint_exact["X"]
    write_csv(TABLES / "M5_Q3固定X与联合结果对照.csv", fixed_rows)

    # Visible-label audit for every feasible decoded read and the selected minima.
    read_label_rows = []
    for r in raw_all:
        if not r["feasible"]:
            continue
        read_label_rows.append({"variant": r["variant"], "read": r["read"], "seed": r["seed"],
                                "candidate_id": r["candidate_id"], "formula": r["formula"],
                                "P1_rank": r["P1_rank"], "label_status": r["label_status"],
                                "observed_V": r["observed_V"], "label_source": r["label_source"],
                                "exact_candidate_hit": r["exact_candidate_hit"]})
    audit_rows = []
    for variant in READS:
        feasible = [r for r in read_label_rows if r["variant"] == variant]
        visible = [r for r in feasible if r["label_status"] == "visible"]
        audit_rows.append({
            "variant": variant, "feasible_decoded_reads": len(feasible),
            "visible_label_reads": len(visible), "hidden_holdout_reads": len(feasible) - len(visible),
            "visible_label_fraction_of_feasible_reads": "" if not feasible else len(visible) / len(feasible),
            "mean_observed_V_visible_samples": "" if not visible else float(np.mean([float(r["observed_V"]) for r in visible])),
            "visible_V_lt_1_count": sum(float(r["observed_V"]) < 1 for r in visible),
            "visible_V_eq_0_count": sum(float(r["observed_V"]) == 0 for r in visible),
            "independent_validation_labels_available": False,
            "interpretation": "02/03 labels are not independent of fitting/calibration/development; 04 holdout V is hidden and not counted as a hit",
        })
    write_csv(TABLES / "M5_可见标签抽查_逐样本.csv", read_label_rows)
    write_csv(TABLES / "M5_可见标签抽查_汇总.csv", audit_rows)

    input_files = [
        TASK4 / "tables/M4_Q2_QUBO_coefficients.json",
        TASK4 / "tables/M4_Q2_QUBO_penalized_Pstar.csv",
        TASK4 / "tables/M4_Q3_QUBO_coefficients.json",
        TASK4 / "tables/M4_Q3_QUBO_penalized_Pstar.csv",
        ROOT / "data/raw/02_castelli_train.csv", ROOT / "data/raw/03_castelli_val.csv",
        ROOT / "data/raw/04_castelli_test_holdout.csv", ROOT / "data/raw/07_castelli_q2_pool.csv",
        ROOT / "data/raw/08_castelli_q3_pool.csv",
    ]
    cfg = {
        "method": "offline single-bit Metropolis simulated annealing reference; full-precision QUBO",
        "kaiwu_enterprise_solver_used": False,
        "hardware_submitted": False,
        "python_version": platform.python_version(),
        "kaiwu_distribution_version": _kaiwu_version(),
        "reads_per_variant": READS,
        "temperature_schedule": {"T0": "max(0.2, 2*P*max_group_size, 5*max_abs_row_sum(Q))",
                                 "temperature_levels": TEMP_LEVELS, "T_min": T_MIN,
                                 "sweeps_per_temperature": SWEEPS_PER_TEMP,
                                 "attempted_bit_flips_per_read": {k: TEMP_LEVELS * SWEEPS_PER_TEMP * (104 if k != "Q3_joint" else 107) for k in READS}},
        "seed_policy": "202611270000 + variant_index*100000 + read_index_zero_based",
        "objective": "M3 transfer__log1p__a10 raw log1p score; lower is better; one-hot penalty is separate",
        "quantization": "not used for ranking search because M4 8-bit quantization distorted Q3 Top-10; use full-precision M4 QUBO",
        "input_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in input_files},
    }
    (TABLES / "M5_运行配置与输入哈希.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(summaries, fixed_rows)

    fixed_ok = abs(min_fixed_score - joint_exact_score) <= 1e-9
    lines = [
        "# M5：Q2/Q3 求解与排名核验报告", "",
        "## 求解方式", "",
        f"使用任务4输出的全精度 QUBO 矩阵和离线单比特 Metropolis 参考退火器，不调用 Kaiwu Enterprise SA，也未提交 SPQC。采用固定随机种子、多次随机读；参数、输入 SHA-256 和每次原始 bitstring 均已保存。由于 M4 的 8 位量化会影响 Q3 Top-10 排序，本轮搜索采用全精度矩阵。",
        "", "## Q2 与穷举对照", "",
    ]
    for s in summaries:
        if s["variant"] in ("Q2", "Q3_joint"):
            lines.append(f"- {s['variant']}：{s['n_reads']} 次读取；可行率 {s['feasibility_rate']:.1%}；精确最优候选命中率 {s['exact_candidate_hit_rate']:.1%}；最佳可行解与精确最优能量差 {s['best_feasible_gap']}。精确最优 ID={s['exact_candidate_id']}，SA 最佳 ID={s['best_feasible_candidate_id']}。")
    lines += ["", "## Q3 固定 X 子问题", "", f"将 O3、NO2、FO2 分别固定后求解；三个子问题的精确最小值与 107 变量联合 Q3 的精确最小值一致：{fixed_ok}。"]
    for r in fixed_rows:
        lines.append(f"- X={r['X_fixed']}：穷举最优 {r['exact_subproblem_formula']}（全 Q3 排名 {r['exact_subproblem_global_Q3_rank']}），SA 命中率 {r['SA_exact_candidate_hit_rate']:.0%}，可行率 {r['SA_feasibility_rate']:.0%}。")
    lines += ["", "## 可见真值核验", ""]
    for b in bests:
        lines.append(f"- {b['variant']} 预测最优 {b['selected_formula']}，P1 池内排名 {b['P1_rank']}；标签状态={b['selected_label_status']}，V={b['selected_observed_V']}，来源={b['selected_label_source']}。")
    lines += ["", "02/03 的标签可用于描述性复核，但它们参与过模型拟合、校准或开发，不是独立测试集；04 holdout 的 V 未公开。因此 5.5 的独立真实标签验证仍未完成，19 个 V=0 样本也无法据此判断是否被捕获。", "", "## 限制与后续", "", "本轮结果验证了离线退火器和 QUBO 的数值一致性，但不代表 Kaiwu Enterprise 或 SPQC 的求解性能。后续若需报告官方求解结果，需完成 Kaiwu 本地授权；硬件结果还需按设备维数上限和参数精度适配进行独立核验。", "", "## 主要文件", "", "- `tables/M5_SA原始运行记录.csv`：每次 run 的种子、bitstring、能量、可行性、修复输出与标签状态。", "- `tables/M5_求解汇总.csv`：各问题的可行率、最优命中率和能量差。", "- `tables/M5_Q3固定X与联合结果对照.csv`：固定 X 与联合枚举/SA 对照。", "- `tables/M5_可见标签抽查_逐样本.csv`、`tables/M5_可见标签抽查_汇总.csv`：公开真实标签核验。", "- `tables/M5_运行配置与输入哈希.json`：参数、种子策略、版本和输入哈希。", ""]
    (OUT / "M5_Q2Q3求解与真实标签核验报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"reads": READS, "summaries": summaries, "fixed_x": fixed_rows,
                      "visible_label_audit": audit_rows, "fixed_matches_joint_exact": fixed_ok},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
