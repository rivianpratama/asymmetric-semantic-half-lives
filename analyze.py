#!/usr/bin/env python3
"""Cluster-valid statistical analysis, deterministic secondary audits, hero chart, and REPORT.md for this experiment.

Strictly passage-clustered inference (N=45 passages, n=15 per class — zero hop-level pseudoreplication!):
  - Per-passage Area Under the Survival Curve (AUSC) and Hop-12 survival across Hops 0, 2, 4, 6, 8, 10, 12
  - Exponential survival half-life t_{1/2} = ln(2)/lambda with 10,000-resample passage-cluster bootstrap 95% CIs
  - Paired Wilcoxon signed-rank test (6-Language Relay vs. EN->EN Control) within each class + pooled
  - Kruskal-Wallis + Mann-Whitney U (Class C Irony vs. Class A Tech; Class B Caution vs. Class A Tech)
  - Holm-Bonferroni correction across models + TOST +/-5 pp equivalence bounds
  - Secondary deterministic audits: Class A exact 4-token retention, Class B caution-marker retention & polarity
    inversion, Class C literal-collapse rate, and Latin-square per-language single-round drop attribution
  - Saves: results/summary.json, figures/figure.png, REPORT.md
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _ensure_working_matplotlib() -> None:
    """Auto-delegate if base Anaconda Python has NumPy 2.x / matplotlib 1.x ABI mismatch (e.g. from a local llama-server instance)."""
    if os.environ.get("ANALYZE_PY_REEXEC") == "1":
        return
    need_reexec = False
    try:
        import numpy as _np
        if int(_np.__version__.split(".")[0]) >= 2 and "anaconda3" in sys.executable.lower():
            need_reexec = True
        else:
            import matplotlib  # noqa: F401
            import matplotlib.pyplot as _plt  # noqa: F401
            return
    except Exception:
        need_reexec = True

    if not need_reexec:
        return

    candidates = [
        Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.exists() and cand.resolve() != Path(sys.executable).resolve():
            env = dict(os.environ)
            env["ANALYZE_PY_REEXEC"] = "1"
            res = subprocess.run([str(cand), *sys.argv], env=env, check=False)
            sys.exit(res.returncode)


_ensure_working_matplotlib()

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

from common import (
    ARM_LABELS,
    ARM_ORDER,
    CLASS_LABELS,
    CLASS_ORDER,
    EVEN_HOPS,
    FIGURES_DIR,
    LANGUAGES,
    MODEL_ORDER,
    MODEL_SPECS,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    atomic_write_json,
    atomic_write_text,
    load_dataset,
    score_class_a_tokens,
    score_class_b_caution,
)

BOOTSTRAP_ITERS = 10_000
TOST_BOUND = 0.05  # +/- 5 percentage points


def load_model_records(path: Path) -> dict[str, dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return recs
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            cid = r.get("call_id")
            if cid:
                recs[cid] = r
        except json.JSONDecodeError:
            continue
    return recs


def compute_ausc(hop_values: list[float]) -> float:
    """Normalized Area Under the Survival Curve over Hops 0,2,4,6,8,10,12 -> scalar in [0, 1]."""
    arr = np.asarray(hop_values, dtype=float)
    # Exact trapezoidal integration over uniform 2-hop grid [0, 2, 4, 6, 8, 10, 12], divided by 12
    return float((0.5 * arr[0] + np.sum(arr[1:-1]) + 0.5 * arr[-1]) / 6.0)


def fit_exponential_decay(mean_curve: np.ndarray) -> tuple[float, float | None]:
    """Fit S(h) = S(0) * exp(-lambda * h) for lambda >= 0; return (lambda, half_life_or_None_if_flat)."""
    s0 = float(mean_curve[0])
    if s0 <= 1e-6:
        return 0.0, None
    h = np.asarray(EVEN_HOPS, dtype=float)

    def _loss(lam: float) -> float:
        pred = s0 * np.exp(-lam * h)
        return float(np.sum((mean_curve - pred) ** 2))

    res = optimize.minimize_scalar(_loss, bounds=(0.0, 2.0), method="bounded")
    lam = max(0.0, float(res.x))
    if lam < 1e-4:
        return lam, None  # Flat / no measurable decay (t_1/2 -> infinity)
    return lam, float(math.log(2.0) / lam)


def bootstrap_passage_metrics(
    curves: np.ndarray,  # shape (n_passages, 7)
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    """10,000-resample passage-cluster bootstrap for curve CIs, AUSC, Hop-12, lambda, and half-life."""
    n = curves.shape[0]
    mean_curve = np.mean(curves, axis=0)
    ausc_per_p = np.array([compute_ausc(curves[i].tolist()) for i in range(n)], dtype=float)
    h12_per_p = curves[:, -1]
    lam_hat, hl_hat = fit_exponential_decay(mean_curve)

    idx = rng.integers(0, n, size=(n_boot, n))
    boot_curves = curves[idx]  # (n_boot, n, 7)
    boot_means = np.mean(boot_curves, axis=1)  # (n_boot, 7)

    ci_low = np.percentile(boot_means, 2.5, axis=0)
    ci_high = np.percentile(boot_means, 97.5, axis=0)

    boot_ausc = np.mean(ausc_per_p[idx], axis=1)
    boot_h12 = np.mean(h12_per_p[idx], axis=1)

    # Fit lambda across a fast 2,000-sample subsample of bootstrap curves for half-life CI
    # (Wait: vectorized log-linear/grid fit across ALL 10,000 resamples is super fast and exact!)
    h_vec = np.asarray(EVEN_HOPS, dtype=float)[None, :]  # (1, 7)
    lam_grid = np.linspace(0.0, 0.50, 501)  # resolution 0.001 -> exact to <0.5%
    # Compute SSE for all 10,000 resamples on grid in chunks
    boot_lams = np.zeros(n_boot, dtype=float)
    s0_boot = np.maximum(boot_means[:, 0:1], 1e-6)  # (n_boot, 1)
    exp_grid = np.exp(-lam_grid[:, None] * h_vec)  # (501, 7)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        bm = boot_means[start:end]  # (C, 7)
        s0c = s0_boot[start:end]    # (C, 1)
        # pred: (C, 501, 7)
        pred = s0c[:, None, :] * exp_grid[None, :, :]
        sse = np.sum((bm[:, None, :] - pred) ** 2, axis=2)  # (C, 501)
        best_idx = np.argmin(sse, axis=1)
        boot_lams[start:end] = lam_grid[best_idx]

    lam_ci_low, lam_ci_high = float(np.percentile(boot_lams, 2.5)), float(np.percentile(boot_lams, 97.5))
    hl_ci_low = float(math.log(2.0) / lam_ci_high) if lam_ci_high >= 1e-4 else None
    hl_ci_high = float(math.log(2.0) / lam_ci_low) if lam_ci_low >= 1e-4 else None

    return {
        "n_passages": int(n),
        "hop_means": [round(float(x), 4) for x in mean_curve],
        "hop_ci_low": [round(float(x), 4) for x in ci_low],
        "hop_ci_high": [round(float(x), 4) for x in ci_high],
        "ausc_mean": round(float(np.mean(ausc_per_p)), 4),
        "ausc_sd": round(float(np.std(ausc_per_p, ddof=1)), 4) if n > 1 else 0.0,
        "ausc_ci_low": round(float(np.percentile(boot_ausc, 2.5)), 4),
        "ausc_ci_high": round(float(np.percentile(boot_ausc, 97.5)), 4),
        "hop0_mean": round(float(mean_curve[0]), 4),
        "hop12_mean": round(float(mean_curve[-1]), 4),
        "hop12_ci_low": round(float(np.percentile(boot_h12, 2.5)), 4),
        "hop12_ci_high": round(float(np.percentile(boot_h12, 97.5)), 4),
        "lambda_per_hop": round(lam_hat, 5),
        "lambda_ci": [round(lam_ci_low, 5), round(lam_ci_high, 5)],
        "half_life_hops": round(hl_hat, 2) if hl_hat is not None else None,
        "half_life_ci_hops": [
            round(hl_ci_low, 2) if hl_ci_low is not None else None,
            round(hl_ci_high, 2) if hl_ci_high is not None else None,
        ],
    }


def paired_wilcoxon_and_tost(
    x_treat: np.ndarray,
    x_ctrl: np.ndarray,
    bound: float = TOST_BOUND,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test + paired TOST (+/-5 pp) on passage-level deltas."""
    diff = x_treat - x_ctrl
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0

    # Paired Wilcoxon signed-rank (handle all-zero differences cleanly)
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        w_stat, w_p_two, w_p_less = 0.0, 1.0, 0.5
    else:
        res_two = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        res_less = stats.wilcoxon(diff, zero_method="wilcox", alternative="less")
        w_stat = float(res_two.statistic)
        w_p_two = float(res_two.pvalue)
        w_p_less = float(res_less.pvalue)

    # Paired TOST for equivalence within [-bound, +bound]
    df = max(1, n - 1)
    if se_d <= 1e-12:
        tost_p = 0.0 if abs(mean_d) < bound else 1.0
    else:
        t1 = (mean_d - (-bound)) / se_d  # H0: diff <= -bound -> right tail
        t2 = (mean_d - bound) / se_d     # H0: diff >= +bound -> left tail
        p1 = float(1.0 - stats.t.cdf(t1, df))
        p2 = float(stats.t.cdf(t2, df))
        tost_p = max(p1, p2)

    # 95% CI on paired delta (bootstrap)
    rng = np.random.default_rng(SEED + 901)
    boot_d = np.mean(diff[rng.integers(0, n, size=(BOOTSTRAP_ITERS, n))], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))

    return {
        "n_pairs": int(n),
        "mean_delta": round(mean_d, 4),
        "delta_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "wilcoxon_stat": round(w_stat, 3),
        "wilcoxon_p_two_sided": round(w_p_two, 6),
        "wilcoxon_p_less": round(w_p_less, 6),
        "tost_bound": bound,
        "tost_p": round(tost_p, 6),
        "tost_equivalent": bool(tost_p < 0.05),
    }


def unpaired_mwu_and_tost(
    x_target: np.ndarray,
    x_ref: np.ndarray,
    bound: float = TOST_BOUND,
) -> dict[str, Any]:
    """Mann-Whitney U (target vs. ref, e.g. Class C vs. Class A) + Welch TOST (+/-5 pp)."""
    diff_mean = float(np.mean(x_target) - np.mean(x_ref))
    res_two = stats.mannwhitneyu(x_target, x_ref, alternative="two-sided")
    res_less = stats.mannwhitneyu(x_target, x_ref, alternative="less")

    # Welch SE & df for TOST
    v1 = float(np.var(x_target, ddof=1)) if len(x_target) > 1 else 0.0
    v2 = float(np.var(x_ref, ddof=1)) if len(x_ref) > 1 else 0.0
    n1, n2 = len(x_target), len(x_ref)
    se = math.sqrt((v1 / n1) + (v2 / n2))
    if se <= 1e-12:
        tost_p = 0.0 if abs(diff_mean) < bound else 1.0
    else:
        num = ((v1 / n1) + (v2 / n2)) ** 2
        den = ((v1 / n1) ** 2) / max(1, n1 - 1) + ((v2 / n2) ** 2) / max(1, n2 - 1)
        df = max(1.0, num / den) if den > 0 else float(n1 + n2 - 2)
        t1 = (diff_mean - (-bound)) / se
        t2 = (diff_mean - bound) / se
        p1 = float(1.0 - stats.t.cdf(t1, df))
        p2 = float(stats.t.cdf(t2, df))
        tost_p = max(p1, p2)

    # Bootstrap 95% CI on difference of means
    rng = np.random.default_rng(SEED + 902)
    b1 = np.mean(x_target[rng.integers(0, n1, size=(BOOTSTRAP_ITERS, n1))], axis=1)
    b2 = np.mean(x_ref[rng.integers(0, n2, size=(BOOTSTRAP_ITERS, n2))], axis=1)
    ci_lo, ci_hi = float(np.percentile(b1 - b2, 2.5)), float(np.percentile(b1 - b2, 97.5))

    return {
        "n_target": int(n1),
        "n_ref": int(n2),
        "mean_diff": round(diff_mean, 4),
        "diff_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "mwu_u": round(float(res_two.statistic), 3),
        "mwu_p_two_sided": round(float(res_two.pvalue), 6),
        "mwu_p_less": round(float(res_less.pvalue), 6),
        "tost_bound": bound,
        "tost_p": round(tost_p, 6),
        "tost_equivalent": bool(tost_p < 0.05),
    }


def _safe_kruskal(*groups: np.ndarray) -> tuple[float, float]:
    """Run Kruskal-Wallis safely, returning (0.0, 1.0) if all values across groups are identical."""
    combined = np.concatenate(groups)
    if np.all(np.isclose(combined, combined[0], atol=1e-12)):
        return 0.0, 1.0
    stat, p = stats.kruskal(*groups)
    return float(stat), float(p)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def analyze_single_model(
    model_key: str,
    records: dict[str, dict[str, Any]],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    passages = dataset["passages"]
    rng = np.random.default_rng(SEED + MODEL_ORDER.index(model_key) * 100)

    # Data quality & parse metrics
    all_recs = list(records.values())
    relay_recs = [r for r in all_recs if r.get("call_kind") == "relay"]
    quiz_recs = [r for r in all_recs if r.get("call_kind") == "quiz"]
    total_calls = len(all_recs)
    parse_ok_count = sum(1 for r in all_recs if r.get("parse_ok"))
    quiz_parse_ok = sum(1 for r in quiz_recs if r.get("parse_ok"))
    relay_parse_ok = sum(1 for r in relay_recs if r.get("parse_ok"))
    http_400 = sum(1 for r in all_recs if r.get("http_status") == 400)
    reas_tok = sum(int(r.get("reasoning_tokens", 0) or 0) for r in all_recs)

    # Build per-passage ITT and Per-Protocol survival matrices
    # Structure: curves_itt[cls][arm] -> list of 15 arrays of length 7
    curves_itt: dict[str, dict[str, list[list[float]]]] = {
        cls: {arm: [] for arm in ARM_ORDER} for cls in CLASS_ORDER
    }
    curves_pp: dict[str, dict[str, list[list[float]]]] = {
        cls: {arm: [] for arm in ARM_ORDER} for cls in CLASS_ORDER
    }

    # Secondary deterministic audit containers
    tech_token_curves: dict[str, list[list[float]]] = {arm: [] for arm in ARM_ORDER}
    caution_ret_curves: dict[str, list[list[float]]] = {arm: [] for arm in ARM_ORDER}
    caution_inv_curves: dict[str, list[list[float]]] = {arm: [] for arm in ARM_ORDER}
    caution_count_curves: dict[str, list[list[float]]] = {arm: [] for arm in ARM_ORDER}

    # Trap / Literal-Collapse counters across post-hops and at Hop 12
    trap_stats: dict[str, dict[str, dict[str, int]]] = {
        cls: {
            arm: {
                "h12_total_parsed": 0,
                "h12_errors": 0,
                "h12_trap_selected": 0,
                "all_post_total_parsed": 0,
                "all_post_errors": 0,
                "all_post_trap_selected": 0,
            }
            for arm in ARM_ORDER
        }
        for cls in CLASS_ORDER
    }

    # Per-language single-round drop attribution (Latin-square balanced!)
    lang_drops: dict[str, list[float]] = {lang: [] for lang in LANGUAGES}
    lang_drops_by_class: dict[str, dict[str, list[float]]] = {
        cls: {lang: [] for lang in LANGUAGES} for cls in CLASS_ORDER
    }
    lang_surface_drops_A: dict[str, list[float]] = {lang: [] for lang in LANGUAGES}
    lang_surface_drops_B: dict[str, list[float]] = {lang: [] for lang in LANGUAGES}

    for p in passages:
        pid = p["passage_id"]
        cls = p["text_class"]
        q0 = records.get(f"{pid}__shared__quiz__h00")
        s0_itt = float(q0["score_itt"]) if q0 else 0.25
        s0_pp = float(q0["is_correct_pp"]) if (q0 and q0.get("is_correct_pp") is not None) else np.nan

        for arm in ARM_ORDER:
            row_itt = [s0_itt]
            row_pp = [s0_pp]
            tok_row = [1.0] if cls == "A_tech" else []
            caut_ret_row = [1.0] if cls == "B_caution" else []
            caut_inv_row = [0.0] if cls == "B_caution" else []
            caut_cnt_row = [float(p["hop0_caution_baseline"] or 0)] if cls == "B_caution" else []

            for hop in EVEN_HOPS[1:]:
                qrec = records.get(f"{pid}__{arm}__quiz__h{hop:02d}")
                s_itt = float(qrec["score_itt"]) if qrec else 0.25
                s_pp = float(qrec["is_correct_pp"]) if (qrec and qrec.get("is_correct_pp") is not None) else np.nan
                row_itt.append(s_itt)
                row_pp.append(s_pp)

                # Trap / literal-collapse stats
                if qrec and qrec.get("parse_ok"):
                    ts = trap_stats[cls][arm]
                    ts["all_post_total_parsed"] += 1
                    is_err = qrec.get("is_correct_pp") == 0
                    is_trap = bool(qrec.get("selected_trap"))
                    if is_err:
                        ts["all_post_errors"] += 1
                    if is_trap:
                        ts["all_post_trap_selected"] += 1
                    if hop == 12:
                        ts["h12_total_parsed"] += 1
                        if is_err:
                            ts["h12_errors"] += 1
                        if is_trap:
                            ts["h12_trap_selected"] += 1

                # Secondary deterministic audits on relay text at even English hops
                rrec = records.get(f"{pid}__{arm}__relay__h{hop:02d}")
                txt = rrec.get("output_text", "") if rrec else ""
                if cls == "A_tech":
                    ta = score_class_a_tokens(txt, p["expected_tokens"])
                    tok_row.append(float(ta["rate"]))
                elif cls == "B_caution":
                    ca = score_class_b_caution(txt, p["hop0_caution_baseline"])
                    caut_ret_row.append(float(ca["retention_ratio"]))
                    caut_inv_row.append(1.0 if ca["polarity_inverted"] else 0.0)
                    caut_cnt_row.append(float(ca["marker_count"]))

            curves_itt[cls][arm].append(row_itt)
            curves_pp[cls][arm].append(row_pp)
            if cls == "A_tech":
                tech_token_curves[arm].append(tok_row)
            elif cls == "B_caution":
                caution_ret_curves[arm].append(caut_ret_row)
                caution_inv_curves[arm].append(caut_inv_row)
                caution_count_curves[arm].append(caut_cnt_row)

            # Latin-square single-round attribution on treatment arm
            if arm == "relay_6lang":
                for round_idx in range(6):
                    lang = p["language_ring"][round_idx]
                    delta = row_itt[round_idx + 1] - row_itt[round_idx]
                    lang_drops[lang].append(delta)
                    lang_drops_by_class[cls][lang].append(delta)
                    if cls == "A_tech":
                        lang_surface_drops_A[lang].append(tok_row[round_idx + 1] - tok_row[round_idx])
                    elif cls == "B_caution":
                        lang_surface_drops_B[lang].append(caut_ret_row[round_idx + 1] - caut_ret_row[round_idx])

    # Summarize primary survival trajectories + AUSC + half-lives (ITT & PP)
    class_arm_itt: dict[str, dict[str, Any]] = {cls: {} for cls in CLASS_ORDER}
    class_arm_pp: dict[str, dict[str, Any]] = {cls: {} for cls in CLASS_ORDER}
    ausc_arrays: dict[str, dict[str, np.ndarray]] = {cls: {} for cls in CLASS_ORDER}
    h12_arrays: dict[str, dict[str, np.ndarray]] = {cls: {} for cls in CLASS_ORDER}

    for cls in CLASS_ORDER:
        for arm in ARM_ORDER:
            mat_itt = np.asarray(curves_itt[cls][arm], dtype=float)
            class_arm_itt[cls][arm] = bootstrap_passage_metrics(mat_itt, rng)
            ausc_arrays[cls][arm] = np.array([compute_ausc(mat_itt[i].tolist()) for i in range(len(mat_itt))])
            h12_arrays[cls][arm] = mat_itt[:, -1]

            mat_pp = np.asarray(curves_pp[cls][arm], dtype=float)
            pp_hop_means = [round(float(np.nanmean(mat_pp[:, j])), 4) for j in range(len(EVEN_HOPS))]
            class_arm_pp[cls][arm] = {
                "hop_means": pp_hop_means,
                "hop0_mean": pp_hop_means[0],
                "hop12_mean": pp_hop_means[-1],
                "ausc_mean": round(compute_ausc(pp_hop_means), 4),
            }

    # Capability floor check (PLAN.md Section 2: A>=90%, B>=85%, C>=80%)
    hop0_a = class_arm_itt["A_tech"]["relay_6lang"]["hop0_mean"]
    hop0_b = class_arm_itt["B_caution"]["relay_6lang"]["hop0_mean"]
    hop0_c = class_arm_itt["C_irony"]["relay_6lang"]["hop0_mean"]
    cap_floor = {
        "A_tech_hop0": hop0_a,
        "B_caution_hop0": hop0_b,
        "C_irony_hop0": hop0_c,
        "passed_A_90": bool(hop0_a >= 0.90),
        "passed_B_85": bool(hop0_b >= 0.85),
        "passed_C_80": bool(hop0_c >= 0.80),
        "all_passed": bool(hop0_a >= 0.90 and hop0_b >= 0.85 and hop0_c >= 0.80),
    }

    # Within-class paired tests (Relay vs. Control) on AUSC and Hop-12
    paired_tests_ausc: dict[str, Any] = {}
    paired_tests_h12: dict[str, Any] = {}
    for cls in CLASS_ORDER:
        paired_tests_ausc[cls] = paired_wilcoxon_and_tost(
            ausc_arrays[cls]["relay_6lang"], ausc_arrays[cls]["control_en"]
        )
        paired_tests_h12[cls] = paired_wilcoxon_and_tost(
            h12_arrays[cls]["relay_6lang"], h12_arrays[cls]["control_en"]
        )
    # Pooled across all 45 passages
    all_relay_ausc = np.concatenate([ausc_arrays[c]["relay_6lang"] for c in CLASS_ORDER])
    all_ctrl_ausc = np.concatenate([ausc_arrays[c]["control_en"] for c in CLASS_ORDER])
    all_relay_h12 = np.concatenate([h12_arrays[c]["relay_6lang"] for c in CLASS_ORDER])
    all_ctrl_h12 = np.concatenate([h12_arrays[c]["control_en"] for c in CLASS_ORDER])
    paired_tests_ausc["pooled_all_45"] = paired_wilcoxon_and_tost(all_relay_ausc, all_ctrl_ausc)
    paired_tests_h12["pooled_all_45"] = paired_wilcoxon_and_tost(all_relay_h12, all_ctrl_h12)

    # Between-class tests (Kruskal-Wallis + Mann-Whitney U + TOST) on Relay AUSC, Relay Hop-12, and Relay Penalty
    kw_ausc_stat, kw_ausc_p = _safe_kruskal(
        ausc_arrays["A_tech"]["relay_6lang"],
        ausc_arrays["B_caution"]["relay_6lang"],
        ausc_arrays["C_irony"]["relay_6lang"],
    )
    kw_h12_stat, kw_h12_p = _safe_kruskal(
        h12_arrays["A_tech"]["relay_6lang"],
        h12_arrays["B_caution"]["relay_6lang"],
        h12_arrays["C_irony"]["relay_6lang"],
    )
    delta_ausc_by_cls = {
        c: ausc_arrays[c]["relay_6lang"] - ausc_arrays[c]["control_en"] for c in CLASS_ORDER
    }
    kw_delta_stat, kw_delta_p = _safe_kruskal(
        delta_ausc_by_cls["A_tech"],
        delta_ausc_by_cls["B_caution"],
        delta_ausc_by_cls["C_irony"],
    )

    between_class = {
        "kruskal_wallis_relay_ausc": {
            "H": round(float(kw_ausc_stat), 4),
            "p": round(float(kw_ausc_p), 6),
        },
        "kruskal_wallis_relay_hop12": {
            "H": round(float(kw_h12_stat), 4),
            "p": round(float(kw_h12_p), 6),
        },
        "kruskal_wallis_relay_penalty_ausc": {
            "H": round(float(kw_delta_stat), 4),
            "p": round(float(kw_delta_p), 6),
        },
        "C_vs_A_relay_ausc": unpaired_mwu_and_tost(
            ausc_arrays["C_irony"]["relay_6lang"], ausc_arrays["A_tech"]["relay_6lang"]
        ),
        "B_vs_A_relay_ausc": unpaired_mwu_and_tost(
            ausc_arrays["B_caution"]["relay_6lang"], ausc_arrays["A_tech"]["relay_6lang"]
        ),
        "C_vs_A_relay_hop12": unpaired_mwu_and_tost(
            h12_arrays["C_irony"]["relay_6lang"], h12_arrays["A_tech"]["relay_6lang"]
        ),
        "B_vs_A_relay_hop12": unpaired_mwu_and_tost(
            h12_arrays["B_caution"]["relay_6lang"], h12_arrays["A_tech"]["relay_6lang"]
        ),
        "C_vs_A_relay_penalty": unpaired_mwu_and_tost(
            delta_ausc_by_cls["C_irony"], delta_ausc_by_cls["A_tech"]
        ),
        "B_vs_A_relay_penalty": unpaired_mwu_and_tost(
            delta_ausc_by_cls["B_caution"], delta_ausc_by_cls["A_tech"]
        ),
    }

    # Secondary deterministic audit summaries (with passage-clustered bootstrap CIs, half-lives & Wilcoxon!)
    sec_tech = {}
    sec_caution = {}
    tech_ausc_by_arm: dict[str, np.ndarray] = {}
    caut_ausc_by_arm: dict[str, np.ndarray] = {}
    tech_h12_by_arm: dict[str, np.ndarray] = {}
    caut_h12_by_arm: dict[str, np.ndarray] = {}

    for arm in ARM_ORDER:
        t_mat = np.asarray(tech_token_curves[arm], dtype=float)
        t_boot = bootstrap_passage_metrics(t_mat, rng)
        tech_ausc_by_arm[arm] = np.array([compute_ausc(r.tolist()) for r in t_mat])
        tech_h12_by_arm[arm] = t_mat[:, -1]
        sec_tech[arm] = {
            **t_boot,
            "hop_means": t_boot["hop_means"],
            "hop12_mean": t_boot["hop12_mean"],
            "ausc_mean": t_boot["ausc_mean"],
        }

        cr_mat = np.asarray(caution_ret_curves[arm], dtype=float)
        ci_mat = np.asarray(caution_inv_curves[arm], dtype=float)
        cc_mat = np.asarray(caution_count_curves[arm], dtype=float)
        c_boot = bootstrap_passage_metrics(cr_mat, rng)
        caut_ausc_by_arm[arm] = np.array([compute_ausc(r.tolist()) for r in cr_mat])
        caut_h12_by_arm[arm] = cr_mat[:, -1]
        sec_caution[arm] = {
            **c_boot,
            "retention_hop_means": c_boot["hop_means"],
            "retention_hop12": c_boot["hop12_mean"],
            "marker_count_hop_means": [round(float(x), 2) for x in np.mean(cc_mat, axis=0)],
            "polarity_inversion_hop_means": [round(float(x), 4) for x in np.mean(ci_mat, axis=0)],
            "polarity_inversion_hop12": round(float(np.mean(ci_mat[:, -1])), 4),
        }

    sec_tests = {
        "class_A_tokens_relay_vs_ctrl_ausc": paired_wilcoxon_and_tost(
            tech_ausc_by_arm["relay_6lang"], tech_ausc_by_arm["control_en"]
        ),
        "class_A_tokens_relay_vs_ctrl_hop12": paired_wilcoxon_and_tost(
            tech_h12_by_arm["relay_6lang"], tech_h12_by_arm["control_en"]
        ),
        "class_B_caution_relay_vs_ctrl_ausc": paired_wilcoxon_and_tost(
            caut_ausc_by_arm["relay_6lang"], caut_ausc_by_arm["control_en"]
        ),
        "class_B_caution_relay_vs_ctrl_hop12": paired_wilcoxon_and_tost(
            caut_h12_by_arm["relay_6lang"], caut_h12_by_arm["control_en"]
        ),
        "class_B_caution_vs_class_A_tokens_relay_ausc": unpaired_mwu_and_tost(
            caut_ausc_by_arm["relay_6lang"], tech_ausc_by_arm["relay_6lang"]
        ),
        "class_B_caution_vs_class_A_tokens_relay_hop12": unpaired_mwu_and_tost(
            caut_h12_by_arm["relay_6lang"], tech_h12_by_arm["relay_6lang"]
        ),
    }

    # Literal-collapse & trap breakdown
    trap_summary: dict[str, dict[str, Any]] = {cls: {} for cls in CLASS_ORDER}
    for cls in CLASS_ORDER:
        for arm in ARM_ORDER:
            ts = trap_stats[cls][arm]
            h12_err_trap_frac = (
                ts["h12_trap_selected"] / ts["h12_errors"] if ts["h12_errors"] > 0 else None
            )
            all_err_trap_frac = (
                ts["all_post_trap_selected"] / ts["all_post_errors"]
                if ts["all_post_errors"] > 0
                else None
            )
            trap_summary[cls][arm] = {
                **ts,
                "h12_trap_rate_overall": round(
                    ts["h12_trap_selected"] / max(1, ts["h12_total_parsed"]), 4
                ),
                "h12_literal_collapse_of_errors": (
                    round(h12_err_trap_frac, 4) if h12_err_trap_frac is not None else None
                ),
                "all_post_trap_rate_overall": round(
                    ts["all_post_trap_selected"] / max(1, ts["all_post_total_parsed"]), 4
                ),
                "all_post_literal_collapse_of_errors": (
                    round(all_err_trap_frac, 4) if all_err_trap_frac is not None else None
                ),
            }

    # Per-language drop attribution
    lang_attribution: dict[str, Any] = {}
    for lang in LANGUAGES:
        vals = np.asarray(lang_drops[lang], dtype=float)
        vals_sa = np.asarray(lang_surface_drops_A[lang], dtype=float)
        vals_sb = np.asarray(lang_surface_drops_B[lang], dtype=float)
        lang_attribution[lang] = {
            "n_rounds": int(len(vals)),
            "mean_delta_all": round(float(np.mean(vals)), 4),
            "by_class": {
                cls: round(float(np.mean(lang_drops_by_class[cls][lang])), 4)
                for cls in CLASS_ORDER
            },
            "mean_surface_delta_A_tokens": round(float(np.mean(vals_sa)), 4) if len(vals_sa) else 0.0,
            "mean_surface_delta_B_caution": round(float(np.mean(vals_sb)), 4) if len(vals_sb) else 0.0,
        }

    # Load matching cost summary if available
    cost_path = RESULTS_DIR / f"cost_summary_{MODEL_SPECS[model_key].process_tag}.json"
    cost_summary = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.exists() else None

    return {
        "model_key": model_key,
        "display_name": MODEL_SPECS[model_key].display_name,
        "short_label": MODEL_SPECS[model_key].short_label,
        "rail": MODEL_SPECS[model_key].rail,
        "data_integrity": {
            "total_records": total_calls,
            "expected_records": 1665,
            "complete": total_calls >= 1665,
            "relay_records": len(relay_recs),
            "quiz_records": len(quiz_recs),
            "overall_parse_ok_rate": round(parse_ok_count / max(1, total_calls), 5),
            "relay_parse_ok_rate": round(relay_parse_ok / max(1, len(relay_recs)), 5),
            "quiz_parse_ok_rate": round(quiz_parse_ok / max(1, len(quiz_recs)), 5),
            "http_400_count": http_400,
            "total_reasoning_tokens": reas_tok,
        },
        "capability_floor": cap_floor,
        "survival_itt": class_arm_itt,
        "survival_pp": class_arm_pp,
        "paired_tests_ausc": paired_tests_ausc,
        "paired_tests_hop12": paired_tests_h12,
        "between_class": between_class,
        "secondary_audits": {
            "class_A_exact_tokens": sec_tech,
            "class_B_caution": sec_caution,
            "secondary_tests": sec_tests,
            "trap_and_literal_collapse": trap_summary,
        },
        "language_attribution": lang_attribution,
        "cost_summary": cost_summary,
    }


def apply_holm_across_models(model_analyses: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply Holm-Bonferroni correction across available models for each pre-registered test family."""
    mkeys = [m for m in MODEL_ORDER if m in model_analyses]
    families: dict[str, dict[str, Any]] = {}

    def _run_family(name: str, getter) -> None:
        raw_ps = [float(getter(model_analyses[m])) for m in mkeys]
        adj_ps = holm_bonferroni(raw_ps)
        families[name] = {
            m: {"raw_p": round(raw_ps[i], 6), "holm_p": adj_ps[i], "sig_05": bool(adj_ps[i] < 0.05)}
            for i, m in enumerate(mkeys)
        }

    _run_family("relay_vs_ctrl_ausc_pooled", lambda a: a["paired_tests_ausc"]["pooled_all_45"]["wilcoxon_p_less"])
    _run_family("relay_vs_ctrl_ausc_A_tech", lambda a: a["paired_tests_ausc"]["A_tech"]["wilcoxon_p_less"])
    _run_family("relay_vs_ctrl_ausc_B_caution", lambda a: a["paired_tests_ausc"]["B_caution"]["wilcoxon_p_less"])
    _run_family("relay_vs_ctrl_ausc_C_irony", lambda a: a["paired_tests_ausc"]["C_irony"]["wilcoxon_p_less"])
    _run_family("C_vs_A_relay_ausc", lambda a: a["between_class"]["C_vs_A_relay_ausc"]["mwu_p_less"])
    _run_family("B_vs_A_relay_ausc", lambda a: a["between_class"]["B_vs_A_relay_ausc"]["mwu_p_less"])
    _run_family("C_vs_A_relay_hop12", lambda a: a["between_class"]["C_vs_A_relay_hop12"]["mwu_p_less"])
    _run_family("B_vs_A_relay_hop12", lambda a: a["between_class"]["B_vs_A_relay_hop12"]["mwu_p_less"])
    return families


def _apply_figure_guide_rc() -> None:
    """Apply clean academic figure styling (Arial, pure black axes, faint dashed grid, PDF fonttype 42)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.9,
            "font.weight": "normal",
            "axes.titlesize": 9.3,
            "axes.titleweight": "normal",
            "axes.titlepad": 5.5,
            "axes.labelsize": 8.9,
            "axes.labelweight": "normal",
            "axes.labelcolor": "#000000",
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.85,
            "axes.axisbelow": True,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "figure.titlesize": 10.6,
            "figure.titleweight": "normal",
            "xtick.labelsize": 8.1,
            "ytick.labelsize": 8.1,
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.9,
            "ytick.major.size": 2.9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "grid.color": "#C4C4C4",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "legend.fontsize": 7.7,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 1.0,
            "legend.fancybox": False,
            "patch.edgecolor": "#000000",
            "patch.linewidth": 0.55,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def render_hero_chart(
    model_analyses: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Render publication-grade 300-DPI hero chart + vector PDF (figure-guide standard)."""
    mkeys = [m for m in MODEL_ORDER if m in model_analyses]
    if not mkeys:
        return

    _apply_figure_guide_rc()

    # Colorblind-safe palette (cobalt, terracotta, deep indigo — zero red-green pairs)
    line_colors = {
        "A_tech": "#1b76d2",     # Cobalt — Exact Tech Specs
        "B_caution": "#b85533",  # Dark terracotta — Hedged Caution
        "C_irony": "#483e8c",    # Deep indigo — Subtle Irony
    }
    bar_colors = {
        "A_tech": "#1b76d2",     # Cobalt
        "B_caution": "#dc8969",  # Terracotta
        "C_irony": "#483e8c",    # Deep indigo
    }
    markers = {
        "A_tech": "o",
        "B_caution": "s",
        "C_irony": "^",
    }

    n_models = len(mkeys)
    fig = plt.figure(figsize=(11.6, 4.95 if n_models > 2 else 3.85), dpi=300)
    gs_left = (
        fig.add_gridspec(1, max(1, n_models), left=0.055, right=0.515, top=0.83, bottom=0.22, wspace=0.14)
        if n_models <= 2
        else fig.add_gridspec(2, 2, left=0.055, right=0.505, top=0.85, bottom=0.19, wspace=0.16, hspace=0.40)
    )
    gs_right = fig.add_gridspec(1, 1, left=0.615, right=0.988, top=0.85, bottom=0.19)

    for idx, mkey in enumerate(mkeys):
        ax = fig.add_subplot(gs_left[0, idx] if n_models <= 2 else gs_left[idx // 2, idx % 2])
        ma = model_analyses[mkey]
        ax.grid(True, axis="y", ls="--", lw=0.55, color="#C4C4C4", zorder=0)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#000000")
            sp.set_linewidth(0.85)

        for cls in CLASS_ORDER:
            col = line_colors[cls]
            mk = markers[cls]
            rel = ma["survival_itt"][cls]["relay_6lang"]
            ctr = ma["survival_itt"][cls]["control_en"]

            y_rel = np.array(rel["hop_means"]) * 100.0
            lo_rel = np.array(rel["hop_ci_low"]) * 100.0
            hi_rel = np.array(rel["hop_ci_high"]) * 100.0
            y_ctr = np.array(ctr["hop_means"]) * 100.0

            ax.fill_between(EVEN_HOPS, lo_rel, hi_rel, color=col, alpha=0.11, linewidth=0, zorder=1)
            ax.plot(
                EVEN_HOPS,
                y_rel,
                color=col,
                marker=mk,
                linewidth=1.7,
                markersize=3.9,
                markeredgecolor="#000000",
                markeredgewidth=0.4,
                label=f"{CLASS_LABELS[cls]} (6-lang)" if idx == 0 else None,
                zorder=4,
            )
            ax.plot(
                EVEN_HOPS,
                y_ctr,
                color=col,
                linestyle="--",
                linewidth=1.1,
                alpha=0.62,
                label=f"{CLASS_LABELS[cls]} (EN ctrl)" if idx == 0 else None,
                zorder=3,
            )

        ax.axhline(25.0, color="#5c6670", linestyle=":", linewidth=0.95, zorder=2)
        ax.text(11.8, 27.5, "Chance (25%)", ha="right", va="bottom", fontsize=6.6, color="#595959")
        ax.set_title(ma["short_label"], fontsize=8.8, fontweight="normal", pad=4.5)
        ax.set_xticks(EVEN_HOPS)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylim(0, 110)
        ax.set_xlim(-0.5, 12.5)
        is_left = idx % (2 if n_models > 2 else n_models) == 0
        if is_left:
            ax.set_ylabel("Blind quiz survival S(h) (%)", fontsize=8.3)
        else:
            ax.tick_params(axis="y", labelleft=False)
        if n_models <= 2 or idx >= 2:
            ax.set_xlabel("Relay hop h (even EN checkpoints)", fontsize=7.9)

    # Shared legend cleanly below left 2x2 grid
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.28, 0.015),
        ncol=3,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=6.9,
        handlelength=1.7,
        columnspacing=0.9,
        borderpad=0.3,
    )

    # Right panel: Grouped horizontal bars of Hop-12 Retention + Half-Life + Literal-Collapse
    ax_r = fig.add_subplot(gs_right[0, 0])
    ax_r.grid(True, axis="x", ls="--", lw=0.55, color="#C4C4C4", zorder=0)
    for sp in ax_r.spines.values():
        sp.set_visible(True)
        sp.set_color("#000000")
        sp.set_linewidth(0.85)

    y_base = np.arange(n_models) * 1.15
    bar_h = 0.28
    offsets = {"A_tech": -bar_h, "B_caution": 0.0, "C_irony": bar_h}

    for cls in CLASS_ORDER:
        bcol = bar_colors[cls]
        lcol = line_colors[cls]
        vals_rel = [model_analyses[m]["survival_itt"][cls]["relay_6lang"]["hop12_mean"] * 100.0 for m in mkeys]
        vals_ctr = [model_analyses[m]["survival_itt"][cls]["control_en"]["hop12_mean"] * 100.0 for m in mkeys]
        ys = y_base + offsets[cls]

        bars = ax_r.barh(
            ys,
            vals_rel,
            height=bar_h * 0.85,
            color=bcol,
            edgecolor="#000000",
            linewidth=0.55,
            label=CLASS_LABELS[cls],
            zorder=3,
        )
        # Overlay EN->EN control diamond marker cleanly on same row
        ax_r.scatter(
            vals_ctr,
            ys,
            marker="D",
            s=28,
            facecolor="#FFFFFF",
            edgecolor=lcol,
            linewidth=1.35,
            zorder=5,
            label="EN→EN control (Hop 12)" if cls == "A_tech" else None,
        )

        # Place label clearly PAST both bar end and control diamond — ZERO overlap!
        for i, (bar, mkey) in enumerate(zip(bars, mkeys)):
            rel_d = model_analyses[mkey]["survival_itt"][cls]["relay_6lang"]
            hl = rel_d["half_life_hops"]
            hl_txt = f"t½={hl:.1f}h" if (hl is not None and hl <= 99.0) else "t½>99h"
            v = vals_rel[i]
            extra = ""
            if cls == "C_irony":
                lc = model_analyses[mkey]["secondary_audits"]["trap_and_literal_collapse"]["C_irony"]["relay_6lang"][
                    "all_post_literal_collapse_of_errors"
                ]
                if lc is not None:
                    extra = f" | LC {lc*100:.0f}%"
            x_txt = max(v, vals_ctr[i]) + 5.2
            ax_r.text(
                x_txt,
                ys[i],
                f"{v:.0f}% ({hl_txt}{extra})",
                va="center",
                ha="left",
                fontsize=7.0,
                color="#000000",
                fontweight="normal",
            )

    ax_r.axvline(25.0, color="#5c6670", linestyle=":", linewidth=0.95, zorder=2)
    ax_r.set_yticks(y_base)
    ax_r.set_yticklabels([model_analyses[m]["short_label"] for m in mkeys], fontsize=8.1, fontweight="normal")
    ax_r.invert_yaxis()
    ax_r.set_xlim(0, 178)
    ax_r.set_xticks([0, 25, 50, 75, 100])
    ax_r.set_xlabel("Hop-12 blind quiz survival (%)  [bars = 6-lang, $\\diamond$ = EN→EN ctrl]", fontsize=8.0)
    ax_r.set_title("Hop-12 survival, half-life (t½) & irony literal-collapse (LC)", fontsize=9.0, fontweight="normal", pad=5.5)

    r_handles, r_labels = ax_r.get_legend_handles_labels()
    fig.legend(
        r_handles,
        r_labels,
        loc="lower center",
        bbox_to_anchor=(0.80, 0.015),
        ncol=2,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=6.9,
        handlelength=1.6,
        columnspacing=1.0,
        borderpad=0.3,
    )

    fig.suptitle(
        "Asymmetric semantic half-lives across a 12-hop six-language AI relay (N = 45 passages)",
        fontsize=10.6,
        fontweight="normal",
        color="#000000",
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    plt.close(fig)
    from common import atomic_replace
    atomic_replace(tmp_png, out_path)


def render_secondary_surface_chart(
    model_analyses: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Render companion chart of deterministic lexical/surface retention (figure-guide standard)."""
    mkeys = [m for m in MODEL_ORDER if m in model_analyses]
    if not mkeys:
        return

    _apply_figure_guide_rc()

    n_models = len(mkeys)
    fig = plt.figure(figsize=(11.6, 4.95 if n_models > 2 else 3.85), dpi=300)
    gs_left = (
        fig.add_gridspec(1, max(1, n_models), left=0.055, right=0.515, top=0.83, bottom=0.22, wspace=0.14)
        if n_models <= 2
        else fig.add_gridspec(2, 2, left=0.055, right=0.505, top=0.84, bottom=0.19, wspace=0.16, hspace=0.45)
    )
    gs_right = fig.add_gridspec(1, 1, left=0.615, right=0.988, top=0.84, bottom=0.19)

    for idx, mkey in enumerate(mkeys):
        ax = fig.add_subplot(gs_left[0, idx] if n_models <= 2 else gs_left[idx // 2, idx % 2])
        ma = model_analyses[mkey]
        sa = ma["secondary_audits"]
        hl_a = sa["class_A_exact_tokens"]["relay_6lang"]["half_life_hops"]
        hl_b = sa["class_B_caution"]["relay_6lang"]["half_life_hops"]
        pol_b = sa["class_B_caution"]["relay_6lang"]["polarity_inversion_hop12"] * 100.0
        hl_a_s = f"{hl_a:.1f}h" if (hl_a is not None and hl_a <= 99.0) else ">99h"
        hl_b_s = f"{hl_b:.1f}h" if (hl_b is not None and hl_b <= 99.0) else ">99h"

        ax.grid(True, axis="y", ls="--", lw=0.55, color="#C4C4C4", zorder=0)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#000000")
            sp.set_linewidth(0.85)

        for metric_label, col, mk, d_rel, d_ctr in [
            ("Class A: exact 4-token ret.", "#1b76d2", "o", sa["class_A_exact_tokens"]["relay_6lang"], sa["class_A_exact_tokens"]["control_en"]),
            ("Class B: caution lexicon ret.", "#b85533", "s", sa["class_B_caution"]["relay_6lang"], sa["class_B_caution"]["control_en"]),
        ]:
            y_r = np.array(d_rel["hop_means"]) * 100.0
            lo_r = np.array(d_rel["hop_ci_low"]) * 100.0
            hi_r = np.array(d_rel["hop_ci_high"]) * 100.0
            y_c = np.array(d_ctr["hop_means"]) * 100.0

            ax.fill_between(EVEN_HOPS, lo_r, hi_r, color=col, alpha=0.12, linewidth=0, zorder=1)
            ax.plot(
                EVEN_HOPS,
                y_r,
                color=col,
                marker=mk,
                linewidth=1.7,
                markersize=3.8,
                markeredgecolor="#000000",
                markeredgewidth=0.4,
                label=f"{metric_label} (6-lang)" if idx == 0 else None,
                zorder=4,
            )
            ax.plot(
                EVEN_HOPS,
                y_c,
                color=col,
                linestyle="--",
                linewidth=1.15,
                alpha=0.65,
                label=f"{metric_label} (EN ctrl)" if idx == 0 else None,
                zorder=3,
            )

        ax.set_title(
            f"{ma['short_label']}\nTech t½={hl_a_s} | Caution t½={hl_b_s} | Inv={pol_b:.0f}%",
            fontsize=8.0,
            fontweight="normal",
            pad=4.0,
        )
        ax.set_xticks(EVEN_HOPS)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylim(0, 110)
        ax.set_xlim(-0.5, 12.5)
        is_left = idx % (2 if n_models > 2 else n_models) == 0
        if is_left:
            ax.set_ylabel("Exact marker retention (%)", fontsize=8.3)
        else:
            ax.tick_params(axis="y", labelleft=False)
        if n_models <= 2 or idx >= 2:
            ax.set_xlabel("Relay hop h (even EN checkpoints)", fontsize=7.9)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.28, 0.015),
        ncol=2,
        frameon=True,
        edgecolor="#CCCCCC",
        fontsize=6.9,
        handlelength=1.7,
        columnspacing=1.0,
        borderpad=0.3,
    )

    # Right panel: Latin-square per-language single-round surface drop
    ax_r = fig.add_subplot(gs_right[0, 0])
    ax_r.grid(True, axis="x", ls="--", lw=0.55, color="#C4C4C4", zorder=0)
    for sp in ax_r.spines.values():
        sp.set_visible(True)
        sp.set_color("#000000")
        sp.set_linewidth(0.85)

    y = np.arange(len(LANGUAGES))
    avg_a = [
        float(np.mean([model_analyses[m]["language_attribution"][l]["mean_surface_delta_A_tokens"] * 100.0 for m in mkeys]))
        for l in LANGUAGES
    ]
    avg_b = [
        float(np.mean([model_analyses[m]["language_attribution"][l]["mean_surface_delta_B_caution"] * 100.0 for m in mkeys]))
        for l in LANGUAGES
    ]
    ax_r.barh(y - 0.19, avg_a, height=0.34, color="#1b76d2", edgecolor="#000000", lw=0.55, label="Class A: exact 4-token Δ", zorder=3)
    ax_r.barh(y + 0.19, avg_b, height=0.34, color="#dc8969", edgecolor="#000000", lw=0.55, label="Class B: caution lexicon Δ", zorder=3)
    for i, (va, vb) in enumerate(zip(avg_a, avg_b)):
        ax_r.text(va - 0.8 if va < 0 else va + 0.8, y[i] - 0.19, f"{va:+.1f} pp", va="center", ha="right" if va < 0 else "left", fontsize=7.0, color="#000000")
        ax_r.text(vb - 0.8 if vb < 0 else vb + 0.8, y[i] + 0.19, f"{vb:+.1f} pp", va="center", ha="right" if vb < 0 else "left", fontsize=7.0, color="#000000")
    ax_r.axvline(0.0, color="#000000", linewidth=0.85, zorder=4)
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(LANGUAGES, fontsize=8.2, fontweight="normal")
    ax_r.invert_yaxis()
    min_x = min(min(avg_a), min(avg_b), -10.0) - 9.5
    max_x = max(max(avg_a), max(avg_b), 2.0) + 6.5
    ax_r.set_xlim(min_x, max_x)
    ax_r.set_xlabel("Mean single-round surface change (pp)\n(Latin-square balanced, mean across models)", fontsize=8.0)
    ax_r.set_title("Per-language single-round surface drop", fontsize=9.0, fontweight="normal", pad=5.5)
    ax_r.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=6.9, frameon=True, edgecolor="#CCCCCC")

    fig.suptitle(
        "Secondary audit: exact technical token vs. epistemic caution lexicon half-lives",
        fontsize=10.5,
        fontweight="normal",
        color="#000000",
        y=0.96,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05, facecolor="#FFFFFF")
    plt.close(fig)
    from common import atomic_replace
    atomic_replace(tmp_png, out_path)


def format_hl(hl: float | None, ci: list[float | None]) -> str:
    if hl is None or hl > 99.0:
        return ">99 hops"
    lo = f"{ci[0]:.1f}" if (ci[0] is not None and ci[0] <= 99.0) else ">99"
    hi = f"{ci[1]:.1f}" if (ci[1] is not None and ci[1] <= 99.0) else ">99"
    return f"{hl:.1f} [{lo}, {hi}]"


def build_report_markdown(summary: dict[str, Any]) -> str:
    mkeys = summary["models_analyzed"]
    ma_map = summary["models"]
    holm = summary["holm_bonferroni"]
    lines: list[str] = []

    lines.append("# Report: What Survives Six-Language AI Relay?")
    lines.append("")
    lines.append(
        "> **Academic Title:** *Asymmetric Semantic Half-Lives in Multi-Hop Multilingual AI Relays: "
        "Exact Specifications vs. Epistemic Caution and Irony Decay*"
    )
    lines.append(f"> **Generated:** {summary['generated_at']} | **Models Completed:** {len(mkeys)}/4 (`{', '.join(mkeys)}`)")
    lines.append("> **Epistemic Contract:** 100% Pure-AI deterministic measurement (`N = 45` length-matched passages, `15/class`, Latin-square 6-language ring, passage-clustered inference, zero LLM judges).")
    lines.append("")

    # 1. Executive Summary & Pre-Registration Verdict
    lines.append("## 1. Pre-Registration Verdict & Executive Findings")
    lines.append("")
    lines.append("| Model | Rail | Hop-0 Floor (A / B / C) | Relay Hop-12 (A / B / C) | EN Ctrl Hop-12 (A / B / C) | Relay AUSC (A / B / C) | C vs. A Relay AUSC (Holm *p*) | Relay vs. Ctrl Pooled (Holm *p*) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in mkeys:
        a = ma_map[m]
        cf = a["capability_floor"]
        s = a["survival_itt"]
        p_ca = holm["C_vs_A_relay_ausc"][m]["holm_p"]
        p_rc = holm["relay_vs_ctrl_ausc_pooled"][m]["holm_p"]
        lines.append(
            f"| **{a['display_name']}** | {a['rail']} | "
            f"{cf['A_tech_hop0']*100:.1f}% / {cf['B_caution_hop0']*100:.1f}% / {cf['C_irony_hop0']*100:.1f}% | "
            f"{s['A_tech']['relay_6lang']['hop12_mean']*100:.1f}% / {s['B_caution']['relay_6lang']['hop12_mean']*100:.1f}% / {s['C_irony']['relay_6lang']['hop12_mean']*100:.1f}% | "
            f"{s['A_tech']['control_en']['hop12_mean']*100:.1f}% / {s['B_caution']['control_en']['hop12_mean']*100:.1f}% / {s['C_irony']['control_en']['hop12_mean']*100:.1f}% | "
            f"{s['A_tech']['relay_6lang']['ausc_mean']*100:.1f}% / {s['B_caution']['relay_6lang']['ausc_mean']*100:.1f}% / {s['C_irony']['relay_6lang']['ausc_mean']*100:.1f}% | "
            f"{a['between_class']['C_vs_A_relay_ausc']['mean_diff']*100:+.1f} pp (*p*={p_ca:.4f}) | "
            f"{a['paired_tests_ausc']['pooled_all_45']['mean_delta']*100:+.1f} pp (*p*={p_rc:.4f}) |"
        )
    lines.append("")

    # Hero Figure
    lines.append("![Hero Chart](figures/figure.png)")
    lines.append("")

    # 2. Primary Survival Curves, AUSC & Exponential Half-Lives
    lines.append("## 2. Semantic Survival Trajectories, AUSC, and Exponential Half-Lives")
    lines.append("")
    lines.append("| Model | Class | Arm | Hop 0 | Hop 2 | Hop 4 | Hop 6 | Hop 8 | Hop 10 | Hop 12 (ITT / PP) | AUSC [95% CI] | Half-Life $t_{1/2}$ [95% CI] |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in mkeys:
        a = ma_map[m]
        for cls in CLASS_ORDER:
            for arm in ARM_ORDER:
                d = a["survival_itt"][cls][arm]
                pp = a["survival_pp"][cls][arm]
                hm = [f"{v*100:.0f}%" for v in d["hop_means"]]
                hl_s = format_hl(d["half_life_hops"], d["half_life_ci_hops"])
                arm_short = "6-Lang Relay" if arm == "relay_6lang" else "EN->EN Ctrl"
                lines.append(
                    f"| {a['short_label']} | {CLASS_LABELS[cls]} | {arm_short} | "
                    f"{hm[0]} | {hm[1]} | {hm[2]} | {hm[3]} | {hm[4]} | {hm[5]} | "
                    f"{d['hop12_mean']*100:.1f}% / {pp['hop12_mean']*100:.1f}% | "
                    f"{d['ausc_mean']*100:.1f}% [{d['ausc_ci_low']*100:.1f}, {d['ausc_ci_high']*100:.1f}] | {hl_s} |"
                )
    lines.append("")

    # 3. Passage-Clustered Inference (Wilcoxon, Mann-Whitney U, Kruskal-Wallis, Holm-Bonferroni, TOST)
    lines.append("## 3. Passage-Clustered Statistical Tests (Zero Pseudoreplication)")
    lines.append("")
    lines.append("### 3A. Paired 6-Language Relay vs. EN->EN Control (Per-Passage AUSC, Wilcoxon Signed-Rank + TOST ±5 pp)")
    lines.append("")
    lines.append("| Model | Scope | Mean ΔAUSC (Relay − Ctrl) | 95% Bootstrap CI | Wilcoxon *p* (1-sided) | Holm *p* | TOST *p* (±5 pp) | Equiv? |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in mkeys:
        a = ma_map[m]
        for scope, fam_key in [
            ("pooled_all_45", "relay_vs_ctrl_ausc_pooled"),
            ("A_tech", "relay_vs_ctrl_ausc_A_tech"),
            ("B_caution", "relay_vs_ctrl_ausc_B_caution"),
            ("C_irony", "relay_vs_ctrl_ausc_C_irony"),
        ]:
            t = a["paired_tests_ausc"][scope]
            hp = holm[fam_key][m]["holm_p"]
            lines.append(
                f"| {a['short_label']} | {scope} (n={t['n_pairs']}) | {t['mean_delta']*100:+.2f} pp | "
                f"[{t['delta_ci_95'][0]*100:+.1f}, {t['delta_ci_95'][1]*100:+.1f}] | "
                f"{t['wilcoxon_p_less']:.5f} | {hp:.5f} | {t['tost_p']:.5f} | {'Yes' if t['tost_equivalent'] else 'No'} |"
            )
    lines.append("")

    lines.append("### 3B. Between-Class Asymmetry on 6-Language Relay (Kruskal-Wallis + Mann-Whitney U + TOST ±5 pp)")
    lines.append("")
    lines.append("| Model | Comparison | Metric | Mean Diff | 95% CI | MWU *p* (1-sided) | Holm *p* | TOST *p* (±5 pp) | KW 3-Class *p* |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in mkeys:
        a = ma_map[m]
        bc = a["between_class"]
        for comp, metric_label, fam_key, kw_p in [
            ("C_vs_A_relay_ausc", "Relay AUSC", "C_vs_A_relay_ausc", bc["kruskal_wallis_relay_ausc"]["p"]),
            ("B_vs_A_relay_ausc", "Relay AUSC", "B_vs_A_relay_ausc", bc["kruskal_wallis_relay_ausc"]["p"]),
            ("C_vs_A_relay_hop12", "Relay Hop-12", "C_vs_A_relay_hop12", bc["kruskal_wallis_relay_hop12"]["p"]),
            ("B_vs_A_relay_hop12", "Relay Hop-12", "B_vs_A_relay_hop12", bc["kruskal_wallis_relay_hop12"]["p"]),
        ]:
            t = bc[comp]
            hp = holm[fam_key][m]["holm_p"]
            lines.append(
                f"| {a['short_label']} | {comp.split('_relay')[0].replace('_', ' ')} | {metric_label} | "
                f"{t['mean_diff']*100:+.2f} pp | [{t['diff_ci_95'][0]*100:+.1f}, {t['diff_ci_95'][1]*100:+.1f}] | "
                f"{t['mwu_p_less']:.5f} | {hp:.5f} | {t['tost_p']:.5f} | {kw_p:.5f} |"
            )
    lines.append("")

    # 4. Secondary Deterministic Audits
    lines.append("## 4. Secondary Deterministic Audits (100% Zero-Judge)")
    lines.append("")
    lines.append("![Secondary Surface-Fidelity Decay](figures/secondary_surface_decay.png)")
    lines.append("")
    lines.append("| Model | Arm | Class A Exact 4-Token Ret. (Hop 12 / $t_{1/2}$) | Class B Caution Ret. (Hop 12 / $t_{1/2}$) | Class B Polarity Inversion (Hop 12) | Class C Trap Rate (All Post / Hop 12) | Class C Literal Collapse % of Errors (All Post / Hop 12) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for m in mkeys:
        a = ma_map[m]
        sa = a["secondary_audits"]
        for arm in ARM_ORDER:
            arm_short = "6-Lang Relay" if arm == "relay_6lang" else "EN->EN Ctrl"
            ta_d = sa["class_A_exact_tokens"][arm]
            cb_d = sa["class_B_caution"][arm]
            ta = ta_d["hop12_mean"] * 100.0
            ta_hl = format_hl(ta_d["half_life_hops"], ta_d["half_life_ci_hops"])
            cb_r = cb_d["retention_hop12"] * 100.0
            cb_hl = format_hl(cb_d["half_life_hops"], cb_d["half_life_ci_hops"])
            cb_i = cb_d["polarity_inversion_hop12"] * 100.0
            tc = sa["trap_and_literal_collapse"]["C_irony"][arm]
            lc_all = f"{tc['all_post_literal_collapse_of_errors']*100:.1f}%" if tc["all_post_literal_collapse_of_errors"] is not None else "N/A (0 err)"
            lc_12 = f"{tc['h12_literal_collapse_of_errors']*100:.1f}%" if tc["h12_literal_collapse_of_errors"] is not None else "N/A (0 err)"
            lines.append(
                f"| {a['short_label']} | {arm_short} | {ta:.1f}% ({ta_hl}) | {cb_r:.1f}% ({cb_hl}) | {cb_i:.1f}% | "
                f"{tc['all_post_trap_rate_overall']*100:.1f}% / {tc['h12_trap_rate_overall']*100:.1f}% | {lc_all} / {lc_12} |"
            )
    lines.append("")

    lines.append("### 4B. Passage-Clustered Tests on Secondary Surface Retention (Class A Exact Tokens & Class B Caution Lexicon)")
    lines.append("")
    lines.append("| Model | Comparison | Mean Delta (pp) | 95% Bootstrap CI | Test *p* (1-sided) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for m in mkeys:
        a = ma_map[m]
        st = a["secondary_audits"]["secondary_tests"]
        rows = [
            ("Class A Tokens: 6-Lang Relay vs. EN Ctrl (AUSC)", st["class_A_tokens_relay_vs_ctrl_ausc"], "wilcoxon_p_less", "mean_delta", "delta_ci_95"),
            ("Class A Tokens: 6-Lang Relay vs. EN Ctrl (Hop 12)", st["class_A_tokens_relay_vs_ctrl_hop12"], "wilcoxon_p_less", "mean_delta", "delta_ci_95"),
            ("Class B Caution: 6-Lang Relay vs. EN Ctrl (AUSC)", st["class_B_caution_relay_vs_ctrl_ausc"], "wilcoxon_p_less", "mean_delta", "delta_ci_95"),
            ("Class B Caution: 6-Lang Relay vs. EN Ctrl (Hop 12)", st["class_B_caution_relay_vs_ctrl_hop12"], "wilcoxon_p_less", "mean_delta", "delta_ci_95"),
            ("Class B Caution vs. Class A Tokens (Relay AUSC, MWU)", st["class_B_caution_vs_class_A_tokens_relay_ausc"], "mwu_p_less", "mean_diff", "diff_ci_95"),
            ("Class B Caution vs. Class A Tokens (Relay Hop 12, MWU)", st["class_B_caution_vs_class_A_tokens_relay_hop12"], "mwu_p_less", "mean_diff", "diff_ci_95"),
        ]
        for label, obj, pkey, dkey, ckey in rows:
            lines.append(
                f"| {a['short_label']} | {label} | {obj[dkey]*100:+.2f} pp | "
                f"[{obj[ckey][0]*100:+.1f}, {obj[ckey][1]*100:+.1f}] | {obj[pkey]:.6f} |"
            )
    lines.append("")

    # 5. Per-Language Attribution (Latin-Square Unconfounded)
    lines.append("## 5. Per-Language Single-Round Delta (Latin-Square Balanced)")
    lines.append("")
    lines.append("| Model | Metric | " + " | ".join(LANGUAGES) + " |")
    lines.append("| :--- | :--- | " + " | ".join([":---:"] * len(LANGUAGES)) + " |")
    for m in mkeys:
        a = ma_map[m]
        vals_q = [f"{a['language_attribution'][lang]['mean_delta_all']*100:+.2f} pp" for lang in LANGUAGES]
        vals_sa = [f"{a['language_attribution'][lang]['mean_surface_delta_A_tokens']*100:+.2f} pp" for lang in LANGUAGES]
        vals_sb = [f"{a['language_attribution'][lang]['mean_surface_delta_B_caution']*100:+.2f} pp" for lang in LANGUAGES]
        lines.append(f"| {a['short_label']} | Quiz Survival (All 45) | " + " | ".join(vals_q) + " |")
        lines.append(f"| {a['short_label']} | Class A Exact Tokens | " + " | ".join(vals_sa) + " |")
        lines.append(f"| {a['short_label']} | Class B Caution Lexicon | " + " | ".join(vals_sb) + " |")
    lines.append("")

    # 6. Data Integrity & Exact Cost Summary
    lines.append("## 6. Data Integrity, Parse Rates & Verified Cost Ledger")
    lines.append("")
    lines.append("| Model | Records | Parse OK (All / Relay / Quiz) | HTTP 400 | Reasoning Tok | Cache Hit % | Exact Cost (USD) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    total_usd = 0.0
    for m in mkeys:
        a = ma_map[m]
        di = a["data_integrity"]
        cs = a["cost_summary"] or {}
        usd = float(cs.get("effective_cost_usd", 0.0) or 0.0)
        total_usd += usd
        cr = float(cs.get("cache_hit_rate", 0.0) or 0.0) * 100.0
        lines.append(
            f"| {a['display_name']} | {di['total_records']}/{di['expected_records']} | "
            f"{di['overall_parse_ok_rate']*100:.2f}% / {di['relay_parse_ok_rate']*100:.2f}% / {di['quiz_parse_ok_rate']*100:.2f}% | "
            f"{di['http_400_count']} | {di['total_reasoning_tokens']} | {cr:.1f}% | ${usd:.5f} |"
        )
    lines.append(f"| **TOTAL (Completed Models)** | — | — | — | — | — | **${total_usd:.5f}** |")
    lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    ds = load_dataset()
    model_analyses: dict[str, dict[str, Any]] = {}
    for mkey in MODEL_ORDER:
        spec = MODEL_SPECS[mkey]
        path = RESULTS_DIR / spec.output_filename
        if path.exists():
            recs = load_model_records(path)
            if len(recs) >= 1665:
                model_analyses[mkey] = analyze_single_model(mkey, recs, ds)
            elif recs:
                print(f"Skipping in-progress model {mkey} ({len(recs)}/1665 records)")

    if not model_analyses:
        print("No completed model result files found in results/ yet.")
        return

    holm = apply_holm_across_models(model_analyses)
    summary = {
        "study_id": "asymmetric-semantic-half-lives",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset_audit": ds["audit"],
        "models_analyzed": [m for m in MODEL_ORDER if m in model_analyses],
        "holm_bonferroni": holm,
        "models": model_analyses,
    }

    summary_path = RESULTS_DIR / "summary.json"
    atomic_write_json(summary_path, summary)

    hero_path = FIGURES_DIR / "figure.png"
    render_hero_chart(model_analyses, hero_path)

    sec_fig_path = FIGURES_DIR / "secondary_surface_decay.png"
    render_secondary_surface_chart(model_analyses, sec_fig_path)

    report_md = build_report_markdown(summary)
    report_path = STUDY_DIR / "REPORT.md"
    atomic_write_text(report_path, report_md)

    print(f"Saved {summary_path}")
    print(f"Saved {hero_path}")
    print(f"Saved {sec_fig_path}")
    print(f"Saved {report_path}")
    print(f"Models analyzed ({len(model_analyses)}/4): {', '.join(summary['models_analyzed'])}")


if __name__ == "__main__":
    main()
