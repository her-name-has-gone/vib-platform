#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download sn_summary.json from 192.168.12.73, fit S-N / P-S-N / Weibull / FDS models,
generate 5 figures, and write SN_曲线分析报告.md.
"""
import argparse
import json
import math
import os
import sys
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_LOCAL = os.path.join(LOCAL_DIR, "sn_summary.json")
FIG_DIR = os.path.join(LOCAL_DIR, "figures")
REPORT_PATH = os.path.join(LOCAL_DIR, "SN_曲线分析报告.md")

REMOTE_HOST = os.environ.get("VIB_SSH_HOST", "192.168.12.73")
REMOTE_PORT = int(os.environ.get("VIB_SSH_PORT", "222"))
REMOTE_USER = os.environ.get("VIB_SSH_USER", "bear")
REMOTE_PASS = os.environ.get("VIB_SSH_PASS", "")
REMOTE_JSON = "/home/bear/projects/vib_platform/sn_analysis/sn_summary.json"


def sync_summary_from_server():
    import paramiko
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(REMOTE_HOST, port=REMOTE_PORT, username=REMOTE_USER, password=REMOTE_PASS, timeout=15)
    sftp = client.open_sftp()
    sftp.get(REMOTE_JSON, JSON_LOCAL)
    sftp.close()
    client.close()
    print(f"Synced {REMOTE_JSON} -> {JSON_LOCAL}", flush=True)


def fit_basquin(S, N):
    """Fit log10(N) = a - m * log10(S)  <=>  S^m * N = 10^a.

    Returns dict with m, log10_C, C, r2, p_val, se_slope, x_log, y_log.
    """
    S = np.asarray(S, dtype=float)
    N = np.asarray(N, dtype=float)
    mask = np.isfinite(S) & np.isfinite(N) & (S > 0) & (N > 0)
    S, N = S[mask], N[mask]
    x = np.log10(S)
    y = np.log10(N)
    res = stats.linregress(x, y)
    m = -float(res.slope)
    a = float(res.intercept)
    r2 = float(res.rvalue ** 2)
    return {
        "n": int(len(S)),
        "m": m,
        "log10_C": a,
        "C": float(10.0 ** a) if abs(a) < 300 else float("inf"),
        "r2": r2,
        "p_value": float(res.pvalue),
        "se_m": float(res.stderr),
        "x_log": x,
        "y_log": y,
    }


def basquin_band(fit, S_grid, conf=0.95):
    """Compute predicted N and two-sided confidence band on the mean regression line."""
    x = fit["x_log"]
    y = fit["y_log"]
    n = len(x)
    xg = np.log10(np.asarray(S_grid, dtype=float))
    yg = fit["log10_C"] - fit["m"] * xg
    if n < 3 or np.var(x) == 0:
        N_hat = 10.0 ** yg
        return N_hat, N_hat, N_hat
    y_hat = fit["log10_C"] - fit["m"] * x
    s_err = np.sqrt(np.sum((y - y_hat) ** 2) / (n - 2))
    t_val = stats.t.ppf(0.5 + conf / 2.0, df=n - 2)
    sxx = np.sum((x - np.mean(x)) ** 2)
    se_mean = s_err * np.sqrt(1.0 / n + ((xg - np.mean(x)) ** 2) / sxx)
    return 10.0 ** yg, 10.0 ** (yg - t_val * se_mean), 10.0 ** (yg + t_val * se_mean)


def weibull_quantiles(N_vals, reliabilities=(0.50, 0.90, 0.95)):
    """2-parameter Weibull fit (floc=0) returning shape beta, scale eta, and quantile lives."""
    N_vals = np.asarray(N_vals, dtype=float)
    beta, _loc, eta = stats.weibull_min.fit(N_vals, floc=0)
    out = {"beta": float(beta), "eta": float(eta)}
    for R in reliabilities:
        # Survival R(t) = exp(-(t/eta)^beta) => t_R = eta * (-ln R)^(1/beta)
        out[f"R{int(round(R * 100))}"] = float(eta * ((-math.log(R)) ** (1.0 / beta)))
    return out


def make_fig1_xjtu_psn(xjtu):
    """Fig 1: XJTU-SY 15 bearings Fr-N P-S-N curves (R=50%, 90%, 95%) colored by failure mode."""
    by_load = {}
    for r in xjtu:
        by_load.setdefault(r["load_kn"], []).append(r)

    loads = sorted(by_load.keys())
    weibull_table = {}
    for ld in loads:
        n_vals = [r["N_fail"] for r in by_load[ld]]
        weibull_table[ld] = weibull_quantiles(n_vals, (0.50, 0.90, 0.95))

    fits_psn = {}
    for key in ("R50", "R90", "R95"):
        fits_psn[key] = fit_basquin(loads, [weibull_table[ld][key] for ld in loads])
    fit_ols = fit_basquin([r["load_kn"] for r in xjtu], [r["N_fail"] for r in xjtu])

    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=180)
    mode_colors = {
        "Outer race": ("#2563eb", "o", "外圈失效 (Outer)"),
        "Inner race": ("#dc2626", "s", "内圈失效 (Inner)"),
        "Cage": ("#d97706", "^", "保持架失效 (Cage)"),
        "Inner+Outer": ("#7c3aed", "D", "复合失效 (Inner+Outer)"),
        "Inner+Ball+Cage+Outer": ("#059669", "P", "全部件复合失效"),
    }
    plotted_modes = set()
    rng = np.random.default_rng(42)
    for r in xjtu:
        fm = r["failure_mode"]
        col, mk, lbl = mode_colors.get(fm, ("#475569", "o", fm))
        # Slight vertical jitter on load for readability of overlapping points
        y_jit = r["load_kn"] * (1.0 + rng.uniform(-0.008, 0.008))
        ax.scatter(
            r["N_fail"], y_jit, c=col, marker=mk, s=78, alpha=0.88,
            edgecolors="white", linewidths=0.8,
            label=lbl if fm not in plotted_modes else None, zorder=4
        )
        plotted_modes.add(fm)

    S_grid = np.linspace(9.4, 12.6, 80)
    psn_styles = [
        ("R50", "#111827", "-", f"P-S-N R=50% (L50): m={fits_psn['R50']['m']:.2f}, R²={fits_psn['R50']['r2']:.3f}"),
        ("R90", "#0284c7", "--", f"P-S-N R=90% (L10): m={fits_psn['R90']['m']:.2f}, R²={fits_psn['R90']['r2']:.3f}"),
        ("R95", "#be123c", ":", f"P-S-N R=95% (L5):  m={fits_psn['R95']['m']:.2f}, R²={fits_psn['R95']['r2']:.3f}"),
    ]
    for rkey, col, ls, lbl in psn_styles:
        N_pred, _, _ = basquin_band(fits_psn[rkey], S_grid)
        ax.plot(N_pred, S_grid, color=col, linestyle=ls, linewidth=2.1, label=lbl, zorder=3)

    _, N_lo, N_hi = basquin_band(fit_ols, S_grid)
    ax.fill_betweenx(S_grid, N_lo, N_hi, color="#94a3b8", alpha=0.18, label="全样本 OLS 95% 置信带", zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([10.0, 11.0, 12.0])
    ax.set_yticklabels(["10.0 kN", "11.0 kN", "12.0 kN"])
    ax.set_xlabel("循环寿命 N（转数 revolutions，对数坐标）", fontsize=11)
    ax.set_ylabel("径向载荷 Fr（kN，对数坐标）", fontsize=11)
    ax.set_title("图 1：XJTU-SY 15 轴承 Weibull P-S-N 曲线族与失效模式分布", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92, ncol=1)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_xjtu_psn.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"weibull_by_load": weibull_table, "psn_fits": fits_psn, "ols_all": fit_ols, "fig": out}


def make_fig2_cross_dataset_sn(xjtu, pronostia, ims):
    """Fig 2: Cross-dataset dimensionless (P/Cr)-N S-N curve + ISO 281 reference slopes."""
    uncens_S, uncens_N = [], []
    for r in xjtu:
        uncens_S.append(r["load_ratio"])
        uncens_N.append(r["N_fail"])
    pron_learn = [r for r in pronostia if not r["censored"]]
    pron_test = [r for r in pronostia if r["censored"]]
    for r in pron_learn:
        uncens_S.append(r["load_ratio"])
        uncens_N.append(r["N_fail"])
    for r in ims:
        uncens_S.append(r["load_ratio"])
        uncens_N.append(r["N_fail"])

    fit_joint = fit_basquin(uncens_S, uncens_N)
    fit_xp = fit_basquin(
        [r["load_ratio"] for r in xjtu + pron_learn],
        [r["N_fail"] for r in xjtu + pron_learn],
    )

    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=180)
    ax.scatter(
        [r["N_fail"] for r in xjtu], [r["load_ratio"] for r in xjtu],
        c="#2563eb", marker="o", s=72, alpha=0.88, edgecolors="white",
        label=f"XJTU-SY 全寿命 (n={len(xjtu)}, Cr=12.82kN)", zorder=4
    )
    ax.scatter(
        [r["N_fail"] for r in pron_learn], [r["load_ratio"] for r in pron_learn],
        c="#059669", marker="^", s=82, alpha=0.9, edgecolors="white",
        label=f"PRONOSTIA Learning 全寿命 (n={len(pron_learn)}, Cr=4.0kN)", zorder=4
    )
    ax.scatter(
        [r["N_fail"] for r in pron_test], [r["load_ratio"] for r in pron_test],
        facecolors="none", edgecolors="#d97706", marker=">", s=75, linewidths=1.6,
        label=f"PRONOSTIA Full_Test 截断右删失 (n={len(pron_test)})", zorder=4
    )
    ax.scatter(
        [r["N_fail"] for r in ims], [r["load_ratio"] for r in ims],
        c="#dc2626", marker="D", s=86, alpha=0.92, edgecolors="white",
        label=f"IMS NASA 3组失效轴承 (n={len(ims)}, Cr=39.8kN)", zorder=5
    )

    S_grid = np.geomspace(0.60, 1.32, 100)
    N_joint, N_lo, N_hi = basquin_band(fit_joint, S_grid)
    ax.plot(
        N_joint, S_grid, color="#111827", linewidth=2.2,
        label=f"跨平台联合 Basquin 拟合 (全寿命 n={fit_joint['n']}): m={fit_joint['m']:.2f}, R²={fit_joint['r2']:.3f}",
        zorder=3
    )
    ax.fill_betweenx(S_grid, N_lo, N_hi, color="#94a3b8", alpha=0.16, zorder=2)

    # ISO 281 L10 = (Cr/P)^p * 10^6 => for p=3 (ball) and p=10/3 (roller)
    N_iso_ball = 1e6 * (1.0 / S_grid) ** 3.0
    N_iso_roller = 1e6 * (1.0 / S_grid) ** (10.0 / 3.0)
    ax.plot(N_iso_ball, S_grid, color="#64748b", linestyle="--", linewidth=1.6,
            label="ISO 281 球轴承理论 L10 (p=3.0)", zorder=2)
    ax.plot(N_iso_roller, S_grid, color="#7c3aed", linestyle="-.", linewidth=1.6,
            label="ISO 281 滚子轴承理论 L10 (p=3.33)", zorder=2)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.58, 1.38)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25])
    ax.set_yticklabels(["0.60", "0.70", "0.80", "0.90", "1.00", "1.10", "1.25"])
    ax.set_xlabel("循环寿命 N（转数 revolutions，对数坐标）", fontsize=11)
    ax.set_ylabel("无量纲载荷比 P / Cr（对数坐标）", fontsize=11)
    ax.set_title("图 2：跨试验台无量纲 (P/Cr)-N 联合 S-N 曲线与 ISO 281 基准对比", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_cross_dataset_normalized_sn.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"joint_fit": fit_joint, "xjtu_pron_fit": fit_xp, "fig": out}


def make_fig3_initiation_vs_failure(xjtu):
    """Fig 3: XJTU-SY initiation life N_init (FPT) vs final failure life N_fail."""
    S = [r["load_kn"] for r in xjtu]
    N_init = [r["N_init"] for r in xjtu]
    N_fail = [r["N_fail"] for r in xjtu]
    fit_init = fit_basquin(S, N_init)
    fit_fail = fit_basquin(S, N_fail)

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=180)
    rng = np.random.default_rng(7)
    for r in xjtu:
        y_j = r["load_kn"] * (1.0 + rng.uniform(-0.007, 0.007))
        ax.plot([r["N_init"], r["N_fail"]], [y_j, y_j], color="#cbd5e1", linewidth=1.4, zorder=2)
        ax.scatter(r["N_init"], y_j, c="#0284c7", marker="o", s=58, zorder=4)
        ax.scatter(r["N_fail"], y_j, c="#dc2626", marker="s", s=58, zorder=4)

    # Dummy legend points
    ax.scatter([], [], c="#0284c7", marker="o", s=58, label="故障萌生寿命 N_init (FPT 拐点)")
    ax.scatter([], [], c="#dc2626", marker="s", s=58, label="完全失效寿命 N_fail (试验终点)")

    S_grid = np.linspace(9.4, 12.6, 80)
    N_i_pred, _, _ = basquin_band(fit_init, S_grid)
    N_f_pred, _, _ = basquin_band(fit_fail, S_grid)
    ax.plot(N_i_pred, S_grid, color="#0369a1", linestyle="--", linewidth=2.1,
            label=f"萌生曲线 N_init: m={fit_init['m']:.2f}, R²={fit_init['r2']:.3f}", zorder=3)
    ax.plot(N_f_pred, S_grid, color="#b91c1c", linestyle="-", linewidth=2.1,
            label=f"终末曲线 N_fail: m={fit_fail['m']:.2f}, R²={fit_fail['r2']:.3f}", zorder=3)
    ax.fill_betweenx(S_grid, N_i_pred, N_f_pred, color="#fbbf24", alpha=0.18,
                     label="可观测退化 RUL 窗口 (N_fail - N_init)", zorder=1)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_yticks([10.0, 11.0, 12.0])
    ax.set_yticklabels(["10.0 kN", "11.0 kN", "12.0 kN"])
    ax.set_xlabel("循环寿命 N（转数 revolutions，对数坐标）", fontsize=11)
    ax.set_ylabel("径向载荷 Fr（kN，对数坐标）", fontsize=11)
    ax.set_title("图 3：XJTU-SY 失效判据分层 S-N 曲线（故障萌生 N_init vs 终末失效 N_fail）", fontsize=12.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, framealpha=0.92)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_initiation_vs_failure_sn.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"fit_init": fit_init, "fit_fail": fit_fail, "fig": out}


def make_fig4_vib_proxy_sn(xjtu, pronostia):
    """Fig 4: Vibration-severity proxy S-N curves (healthy RMS and life-weighted cubic RMS)."""
    fit_xj_eq = fit_basquin([r["vib_eq_m3"] for r in xjtu], [r["N_fail"] for r in xjtu])
    fit_xj_h = fit_basquin([r["rms_healthy"] for r in xjtu], [r["N_fail"] for r in xjtu])

    pron_learn = [r for r in pronostia if not r["censored"]]
    pron_test = [r for r in pronostia if r["censored"]]
    fit_pr_eq = fit_basquin([r["vib_eq_m3"] for r in pron_learn], [r["N_fail"] for r in pron_learn])

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4), dpi=180)

    # Left: XJTU-SY
    ax = axes[0]
    ax.scatter([r["N_fail"] for r in xjtu], [r["rms_healthy"] for r in xjtu],
               c="#0284c7", marker="o", s=65, alpha=0.88, label="早期稳态 RMS (rms_healthy)")
    ax.scatter([r["N_fail"] for r in xjtu], [r["vib_eq_m3"] for r in xjtu],
               c="#dc2626", marker="^", s=70, alpha=0.88, label="全寿命立方等效 RMS (S_eq, m=3)")
    for r in xjtu:
        ax.plot([r["N_fail"], r["N_fail"]], [r["rms_healthy"], r["vib_eq_m3"]],
                color="#cbd5e1", linewidth=1.0, zorder=1)
    s_eq_grid = np.geomspace(min(r["vib_eq_m3"] for r in xjtu) * 0.9, max(r["vib_eq_m3"] for r in xjtu) * 1.1, 60)
    n_eq_pred, _, _ = basquin_band(fit_xj_eq, s_eq_grid)
    ax.plot(n_eq_pred, s_eq_grid, color="#991b1b", linewidth=2.0,
            label=f"S_eq 拟合: m={fit_xj_eq['m']:.2f}, R²={fit_xj_eq['r2']:.3f}")
    s_h_grid = np.geomspace(min(r["rms_healthy"] for r in xjtu) * 0.9, max(r["rms_healthy"] for r in xjtu) * 1.1, 60)
    n_h_pred, _, _ = basquin_band(fit_xj_h, s_h_grid)
    ax.plot(n_h_pred, s_h_grid, color="#0369a1", linestyle="--", linewidth=1.8,
            label=f"rms_healthy 拟合: m={fit_xj_h['m']:.2f}, R²={fit_xj_h['r2']:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("失效寿命 N_fail（转数）", fontsize=10.5)
    ax.set_ylabel("振动加速度幅值 (g，对数坐标)", fontsize=10.5)
    ax.set_title("XJTU-SY 振动等效烈度代理 S-N", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.0, frameon=True)

    # Right: PRONOSTIA
    ax = axes[1]
    ax.scatter([r["N_fail"] for r in pron_learn], [r["vib_eq_m3"] for r in pron_learn],
               c="#059669", marker="^", s=76, alpha=0.9, label="Learning 全寿命 S_eq (n=6)")
    ax.scatter([r["N_fail"] for r in pron_test], [r["vib_eq_m3"] for r in pron_test],
               facecolors="none", edgecolors="#d97706", marker=">", s=72, linewidths=1.5,
               label="Full_Test 右删失 S_eq (n=11)")
    sp_grid = np.geomspace(min(r["vib_eq_m3"] for r in pron_learn) * 0.88, max(r["vib_eq_m3"] for r in pron_learn) * 1.12, 60)
    np_pred, _, _ = basquin_band(fit_pr_eq, sp_grid)
    ax.plot(np_pred, sp_grid, color="#065f46", linewidth=2.0,
            label=f"Learning S_eq 拟合: m={fit_pr_eq['m']:.2f}, R²={fit_pr_eq['r2']:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("观测寿命 N_obs（转数）", fontsize=10.5)
    ax.set_ylabel("立方等效振动 RMS S_eq (g)", fontsize=10.5)
    ax.set_title("PRONOSTIA 振动等效烈度代理 S-N", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.0, frameon=True)

    fig.suptitle("图 4：无力传感器工况下的振动等效烈度代理 S-N 曲线", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_vib_proxy_sn.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"fit_xj_eq": fit_xj_eq, "fit_xj_healthy": fit_xj_h, "fit_pr_eq": fit_pr_eq, "fig": out}


def make_fig5_panbo_fds(panbo):
    """Fig 5: PANBO rainflow pseudo-damage ranking + FDS curves."""
    recs = panbo["records"]
    freqs = np.asarray(panbo["fds_freqs_hz"], dtype=float)
    tims = sorted([r for r in recs if r["kind"] == "tim"], key=lambda r: -r["D_rate_m3"])
    imus = sorted([r for r in recs if r["kind"] == "imu"], key=lambda r: -r["D_rate_m3"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=180)

    # Left: top-15 events damage rate comparison (tim + imu normalized to each sensor's median)
    ax = axes[0]
    top_tim = tims[:12]
    labels = [r["label"][:22] for r in top_tim][::-1]
    d3_vals = [r["D_rate_m3"] for r in top_tim][::-1]
    d5_vals = [r["D_rate_m5"] for r in top_tim][::-1]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos + 0.18, d3_vals, height=0.34, color="#2563eb", alpha=0.88, label="雨流损伤率 D_rate (m=3)")
    ax.barh(y_pos - 0.18, d5_vals, height=0.34, color="#dc2626", alpha=0.82, label="雨流损伤率 D_rate (m=5)")
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.set_xlabel("每秒伪损伤率 D_rate = Σ(n_i · a_i^m) / T（对数坐标）", fontsize=10)
    ax.set_title("PANBO 发生传感器 (.tim) 严酷度 Top-12 路试事件", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)

    # Right: FDS curves (m=3) for Top-5 .tim events + mean spectrum
    ax = axes[1]
    palette = ["#dc2626", "#ea580c", "#2563eb", "#059669", "#7c3aed"]
    for idx, r in enumerate(tims[:5]):
        dur = max(r["duration_s"], 1e-6)
        fds_rate = np.asarray(r["fds_m3"], dtype=float) / dur
        ax.plot(freqs, fds_rate, color=palette[idx], linewidth=1.8, marker="o", markersize=3.5,
                label=f"{r['label'][:18]} (RMS={r['rms']:.2f})")
    mean_fds = np.mean([np.asarray(r["fds_m3"], dtype=float) / max(r["duration_s"], 1e-6) for r in tims], axis=0)
    ax.plot(freqs, mean_fds, color="#111827", linestyle="--", linewidth=2.2, label="20 个 .tim 事件均值 FDS")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("固有频率 fn（Hz，ζ=5%，对数坐标）", fontsize=10)
    ax.set_ylabel("每秒疲劳损伤谱 FDS_rate (m=3)", fontsize=10)
    ax.set_title("PANBO 路试疲劳损伤谱 FDS（m=3，SDOF 传递+雨流）", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.0, frameon=True)

    fig.suptitle("图 5：PANBO 自有路试数据雨流伪损伤排序与疲劳损伤谱（FDS）", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig5_panbo_fds_damage.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return {"top_tim": tims[:5], "top_imu": imus[:5], "n_tim": len(tims), "n_imu": len(imus), "fig": out}


def check_no_nan(data):
    def _scan(obj, path="root"):
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                raise ValueError(f"NaN/Inf detected at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _scan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _scan(v, f"{path}[{i}]")
    _scan(data)


def write_report(data, r1, r2, r3, r4, r5):
    xjtu = data["xjtu"]
    pron = data["pronostia"]
    ims = data["ims"]

    lines = [
        "# 振动数据集寿命 S-N / P-S-N / FDS 曲线量化分析报告",
        "",
        f"- **数据提取时间**：{data.get('generated_at', '')}（服务端提取耗时 {data.get('elapsed_s', '?')}s）",
        f"- **数据覆盖**：XJTU-SY 全寿命 `{len(xjtu)}` 个轴承 · PRONOSTIA_PHM2012 `{len(pron)}` 个轴承（Learning `{sum(1 for r in pron if not r['censored'])}` + Full_Test `{sum(1 for r in pron if r['censored'])}`） · IMS `{len(ims)}` 个失效轴承记录（覆盖 3 组试验） · PANBO 自有路试 `{r5['n_tim']}` 个 `.tim` + `{r5['n_imu']}` 段 IMU",
        "",
        "---",
        "",
        "## 一、核心拟合公式汇总（Basquin 模型 $S^m \\cdot N = C$）",
        "",
        "| 曲线类型 | 数据范围 | 样本数 $n$ | 拟合斜率 $m$ | $\\log_{10} C$ | 决定系数 $R^2$ | 工程说明 |",
        "|---|---|---|---|---|---|---|",
        f"| **XJTU-SY P-S-N ($R=50\\%, L_{{50}}$)** | 10/11/12 kN | 3 载荷档 (15 轴承) | `{r1['psn_fits']['R50']['m']:.3f}` | `{r1['psn_fits']['R50']['log10_C']:.3f}` | `{r1['psn_fits']['R50']['r2']:.4f}` | 中位寿命曲线 |",
        f"| **XJTU-SY P-S-N ($R=90\\%, L_{{10}}$)** | 10/11/12 kN | 3 载荷档 (15 轴承) | `{r1['psn_fits']['R90']['m']:.3f}` | `{r1['psn_fits']['R90']['log10_C']:.3f}` | `{r1['psn_fits']['R90']['r2']:.4f}` | 工程 90% 可靠度设计曲线 |",
        f"| **XJTU-SY P-S-N ($R=95\\%, L_5$)** | 10/11/12 kN | 3 载荷档 (15 轴承) | `{r1['psn_fits']['R95']['m']:.3f}` | `{r1['psn_fits']['R95']['log10_C']:.3f}` | `{r1['psn_fits']['R95']['r2']:.4f}` | 高可靠度下界曲线 |",
        f"| **XJTU-SY 全样本 OLS ($F_r\\text{–}N_{{\\text{{fail}}}}$)** | 15 轴承直回归 | {r1['ols_all']['n']} | `{r1['ols_all']['m']:.3f}` | `{r1['ols_all']['log10_C']:.3f}` | `{r1['ols_all']['r2']:.4f}` | 高载荷加速试验散点较大 |",
        f"| **跨平台无量纲 $(P/C_r)\\text{–}N$** | XJTU+PRONOSTIA(Learn)+IMS | {r2['joint_fit']['n']} | `{r2['joint_fit']['m']:.3f}` | `{r2['joint_fit']['log10_C']:.3f}` | `{r2['joint_fit']['r2']:.4f}` | 对比 ISO 281 $p=3.0$（球）/$3.33$（滚子） |",
        f"| **XJTU-SY 故障萌生 ($N_{{\\text{{init}}}}$ FPT)** | 15 轴承 | {r3['fit_init']['n']} | `{r3['fit_init']['m']:.3f}` | `{r3['fit_init']['log10_C']:.3f}` | `{r3['fit_init']['r2']:.4f}` | 退化起始拐点寿命 |",
        f"| **XJTU-SY 振动等效 $S_{{\\text{{eq}}}}\\text{–}N$** | 15 轴承 | {r4['fit_xj_eq']['n']} | `{r4['fit_xj_eq']['m']:.3f}` | `{r4['fit_xj_eq']['log10_C']:.3f}` | `{r4['fit_xj_eq']['r2']:.4f}` | 以立方等效 RMS 为纵轴 |",
        f"| **PRONOSTIA 振动等效 $S_{{\\text{{eq}}}}\\text{–}N$** | 6 Learning 全寿命 | {r4['fit_pr_eq']['n']} | `{r4['fit_pr_eq']['m']:.3f}` | `{r4['fit_pr_eq']['log10_C']:.3f}` | `{r4['fit_pr_eq']['r2']:.4f}` | 立方等效 RMS 代理曲线 |",
        "",
        "---",
        "",
        "## 二、五类 S-N / FDS 曲线详析与图表",
        "",
        "### 1. XJTU-SY 15 轴承 Weibull P-S-N 曲线族",
        "![图 1 XJTU-SY P-S-N](file:///D:/项目/vib_platform_archive/sn_analysis/figures/fig1_xjtu_psn.png)",
        "",
        "| 径向载荷 $F_r$ | 样本数 | Weibull 形状 $\\beta$ | 特征寿命 $\\eta$ (转) | $L_{50}$ (转) | $L_{10}$ (转) | $L_5$ (转) |",
        "|---|---|---|---|---|---|---|",
    ]
    for ld, wb in sorted(r1["weibull_by_load"].items()):
        lines.append(
            f"| {ld:.1f} kN | 5 | `{wb['beta']:.3f}` | `{wb['eta']:.3e}` | `{wb['R50']:.3e}` | `{wb['R90']:.3e}` | `{wb['R95']:.3e}` |"
        )

    lines += [
        "",
        "### 2. 跨数据集无量纲载荷比 $(P/C_r)\\text{–}N$ 联合曲线",
        "![图 2 跨数据集无量纲 S-N](file:///D:/项目/vib_platform_archive/sn_analysis/figures/fig2_cross_dataset_normalized_sn.png)",
        "",
        "- 将 XJTU-SY（$C_r=12.82\\text{ kN}$）、PRONOSTIA（$C_r=4.0\\text{ kN}$）和 IMS（$C_r=39.8\\text{ kN}$）统一到无量纲比 $P/C_r$。",
        "- `PRONOSTIA Full_Test_Set`（11 个截断样本）以右删失箭头标记，避免将其截断时间误当成真实失效寿命从而拉低拟合线。",
        "",
        "### 3. 失效判据分层：故障萌生 $N_{\\text{init}}$ vs 终末失效 $N_{\\text{fail}}$",
        "![图 3 萌生 vs 失效 S-N](file:///D:/项目/vib_platform_archive/sn_analysis/figures/fig3_initiation_vs_failure_sn.png)",
        "",
        "- 使用稳健基线阈值 $\\text{median} + 3\\max(1.4826\\cdot\\text{MAD}, \\sigma)$ 连续 3 点超限定义 FPT 拐点寿命 $N_{\\text{init}}$。",
        f"- XJTU-SY 15 轴承中位可观测 RUL 占比（$(N_{{\\text{{fail}}}}-N_{{\\text{{init}}}})/N_{{\\text{{fail}}}}$）为 `{np.median([r['rul_ratio'] for r in xjtu])*100:.1f}%`。",
        "",
        "### 4. 振动等效烈度代理 S-N 曲线",
        "![图 4 振动等效烈度 S-N](file:///D:/项目/vib_platform_archive/sn_analysis/figures/fig4_vib_proxy_sn.png)",
        "",
        "- 当现场缺少外加载荷测量时，全寿命立方等效 RMS $S_{\\text{eq}}=(\\frac{1}{N}\\sum \\text{RMS}_i^3)^{1/3}$ 与早期健康基线 RMS 可直接作为代理纵轴 $S_{\\text{vib}}$。",
        "",
        "### 5. PANBO 自有路试数据：雨流计数伪损伤与疲劳损伤谱（FDS）",
        "![图 5 PANBO FDS](file:///D:/项目/vib_platform_archive/sn_analysis/figures/fig5_panbo_fds_damage.png)",
        "",
        "**发生传感器（.tim, 512 Hz）每秒伪损伤最严酷 Top-5 事件（$m=3$）：**",
        "",
        "| 事件名 | 时长 (s) | RMS | 峰值 | 峭度 | 雨流循环数 | $D_{\\text{rate}}(m=3)$ | $D_{\\text{rate}}(m=5)$ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in r5["top_tim"]:
        lines.append(
            f"| `{r['label']}` | {r['duration_s']:.1f} | {r['rms']:.4f} | {r['peak']:.4f} | {r['kurtosis']:.2f} | {r['n_cycles']:.0f} | `{r['D_rate_m3']:.3e}` | `{r['D_rate_m5']:.3e}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 三、数据集逐轴承明细表",
        "",
        "### A. XJTU-SY 全 15 轴承明细",
        "| 工况 | 轴承 | 失效模式 | 文件数 | $N_{\\text{init}}$ (转) | $N_{\\text{fail}}$ (转) | RUL 占比 | $S_{\\text{eq}}$ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in xjtu:
        lines.append(
            f"| {r['condition']} | {r['bearing']} | {r['failure_mode']} | {r['n_files']} | `{r['N_init']:.3e}` | `{r['N_fail']:.3e}` | {r['rul_ratio']*100:.1f}% | {r['vib_eq_m3']:.4f} |"
        )

    lines += [
        "",
        "### B. PRONOSTIA_PHM2012 全 17 轴承明细",
        "| 子集 | 轴承 | 载荷比 $P/C_r$ | 文件数 | 观测寿命 $N_{\\text{obs}}$ (转) | 是否右删失 | $S_{\\text{eq}}$ |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in pron:
        lines.append(
            f"| {r['split']} | {r['bearing']} | {r['load_ratio']:.3f} | {r['n_files']} | `{r['N_fail']:.3e}` | {'是 (截断)' if r['censored'] else '否 (全寿命)'} | {r['vib_eq_m3']:.4f} |"
        )

    lines += [
        "",
        "### C. IMS 3 组试验失效轴承明细",
        "| 试验组 | 通道 | 失效描述 | 快照数 | $P/C_r$ | $N_{\\text{init}}$ (转) | $N_{\\text{fail}}$ (转) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in ims:
        lines.append(
            f"| {r['test_set']} | ch{r['channel']} | {r['failure_desc']} | {r['n_files']} | {r['load_ratio']:.3f} | `{r['N_init']:.3e}` | `{r['N_fail']:.3e}` |"
        )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote report -> {REPORT_PATH}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-only", action="store_true", help="Skip SFTP download and use local sn_summary.json")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    if not args.local_only:
        sync_summary_from_server()

    with open(JSON_LOCAL, "r", encoding="utf-8") as f:
        data = json.load(f)
    check_no_nan(data)

    xjtu = data["xjtu"]
    pronostia = data["pronostia"]
    ims = data["ims"]
    panbo = data["panbo"]

    r1 = make_fig1_xjtu_psn(xjtu)
    r2 = make_fig2_cross_dataset_sn(xjtu, pronostia, ims)
    r3 = make_fig3_initiation_vs_failure(xjtu)
    r4 = make_fig4_vib_proxy_sn(xjtu, pronostia)
    r5 = make_fig5_panbo_fds(panbo)

    write_report(data, r1, r2, r3, r4, r5)
    print(
        f"ALL FIGURES GENERATED: XJTU={len(xjtu)}, PRONOSTIA={len(pronostia)}, "
        f"IMS={len(ims)}, PANBO={r5['n_tim']+r5['n_imu']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
