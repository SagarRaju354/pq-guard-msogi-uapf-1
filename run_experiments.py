"""Headless experiment suite & Matplotlib report generator (free MATLAB alternative).

Runs all paper scenarios (IV-A to IV-E + Normal baseline), compares SOGI vs ESOGI vs
MSOGI and Uncompensated modes, exports verified JSON/CSV tables and PNG figures to results/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.filters import compute_bode_response
from simulation.parameters import DEFAULT_PARAMS, PAPER_BENCHMARKS
from simulation.pq_monitor import analyze_power_quality
from simulation.uapf_engine import SimulationConfig, run_simulation

OUT_DIR = ROOT / "results"


def run_all_experiments(save_plots: bool = True) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    summary_rows: list[dict] = []
    scenarios = ["normal", "harmonics", "sag_swell", "irradiance", "unbalanced_load", "dc_offset"]
    filters = ["SOGI", "ESOGI", "MSOGI"]

    saved_sims: dict[str, dict] = {}
    saved_pq: dict[str, dict] = {}

    for sc in scenarios:
        for flt in filters:
            cfg = SimulationConfig(scenario=sc, filter_type=flt, compensation_enabled=True)
            sim = run_simulation(cfg)
            pq = analyze_power_quality(sim)
            key = f"{sc}_{flt}"
            saved_sims[key] = sim
            saved_pq[key] = pq
            k = pq["kpis"]
            summary_rows.append({
                "scenario": sc,
                "filter": flt,
                "compensated": True,
                "v_thd_before_pct": k["v_thd_before_pct"],
                "v_thd_after_pct": k["v_thd_after_pct"],
                "i_thd_before_pct": k["i_thd_before_pct"],
                "i_thd_after_pct": k["i_thd_after_pct"],
                "pf_uncomp": k["pf_uncompensated"],
                "pf_comp": k["pf_compensated"],
                "v_dc_min": k["v_dc_min"],
                "v_dc_max": k["v_dc_max"],
                "dc_offset_res_a": k["dc_offset_residual_a"],
                "convergence_ms": k["convergence_ms"],
                "state": pq["operating_status"]["state"],
                "health_score": pq["operating_status"]["health_score"],
                "alerts": k["total_events"],
            })

    # Uncompensated baseline check for harmonics & sag_swell
    for sc in ["harmonics", "sag_swell"]:
        sim_u = run_simulation(SimulationConfig(scenario=sc, filter_type="MSOGI", compensation_enabled=False))
        pq_u = analyze_power_quality(sim_u)
        saved_sims[f"{sc}_BYPASS"] = sim_u
        saved_pq[f"{sc}_BYPASS"] = pq_u
        k = pq_u["kpis"]
        summary_rows.append({
            "scenario": sc,
            "filter": "BYPASS",
            "compensated": False,
            "v_thd_before_pct": k["v_thd_before_pct"],
            "v_thd_after_pct": k["v_thd_after_pct"],
            "i_thd_before_pct": k["i_thd_before_pct"],
            "i_thd_after_pct": k["i_thd_after_pct"],
            "pf_uncomp": k["pf_uncompensated"],
            "pf_comp": k["pf_compensated"],
            "v_dc_min": k["v_dc_min"],
            "v_dc_max": k["v_dc_max"],
            "dc_offset_res_a": k["dc_offset_residual_a"],
            "convergence_ms": k["convergence_ms"],
            "state": pq_u["operating_status"]["state"],
            "health_score": pq_u["operating_status"]["health_score"],
            "alerts": k["total_events"],
        })

    # Sensitivity matrix matching Table 8
    sens_cases = [
        (0.707, 0.3535, 314.0),
        (1.414, 0.3535, 314.0),
        (2.121, 0.3535, 314.0),
        (1.414, 0.707, 314.0),
        (1.414, 1.414, 314.0),
        (1.414, 0.707, 301.0),
    ]
    sens_rows = []
    for m_v, k_v, w_v in sens_cases:
        s = run_simulation(SimulationConfig(scenario="dc_offset", filter_type="MSOGI", m=m_v, k=k_v, omega_n=w_v))
        p = analyze_power_quality(s)
        sens_rows.append({
            "m": m_v, "k": k_v, "omega_n": w_v,
            "i_thd_after_pct": p["kpis"]["i_thd_after_pct"],
            "v_thd_after_pct": p["kpis"]["v_thd_after_pct"],
            "dc_offset_res_a": p["kpis"]["dc_offset_residual_a"],
            "convergence_ms": p["kpis"]["convergence_ms"],
        })

    bode = compute_bode_response(DEFAULT_PARAMS.omega_n, DEFAULT_PARAMS.m_damping, DEFAULT_PARAMS.k_notch)

    # Write CSV summary
    csv_path = OUT_DIR / "experiment_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    report = {
        "runtime_s": round(time.perf_counter() - t0, 3),
        "system_parameters": DEFAULT_PARAMS.to_dict(),
        "summary": summary_rows,
        "sensitivity": sens_rows,
        "bode_rejection_table": bode["rejection_table"],
        "bode_fundamental_check": bode["fundamental_check"],
        "stability": bode["stability"],
        "paper_benchmarks": PAPER_BENCHMARKS,
    }
    json_path = OUT_DIR / "experiment_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if save_plots:
        _plot_bode(bode)
        _plot_harmonics(saved_sims["harmonics_MSOGI"], saved_pq["harmonics_MSOGI"])
        _plot_sag_swell(saved_sims["sag_swell_MSOGI"])
        _plot_irradiance(saved_sims["irradiance_MSOGI"], saved_pq["irradiance_MSOGI"])
        _plot_dc_offset_comparison(
            saved_sims["dc_offset_SOGI"],
            saved_sims["dc_offset_ESOGI"],
            saved_sims["dc_offset_MSOGI"],
            saved_pq["dc_offset_SOGI"],
            saved_pq["dc_offset_ESOGI"],
            saved_pq["dc_offset_MSOGI"],
        )

    return report


def _style_ax(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", pad=5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_bode(bode: dict) -> None:
    w = np.array(bode["w_rad_s"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=140)
    fig.suptitle("Exact Analytical Bode Analysis: SOGI vs ESOGI vs MSOGI-NF (Eq. 1-8)", fontweight="bold")

    colors = {"SOGI": "#10b981", "ESOGI": "#f59e0b", "MSOGI": "#2563eb"}
    styles = {"SOGI": ":", "ESOGI": "--", "MSOGI": "-"}

    for flt in ("SOGI", "ESOGI", "MSOGI"):
        axes[0, 0].semilogx(w, bode["g_ip"][flt]["mag_db"], styles[flt], color=colors[flt], lw=2, label=flt)
        axes[1, 0].semilogx(w, bode["g_ip"][flt]["phase_deg"], styles[flt], color=colors[flt], lw=2, label=flt)
        axes[0, 1].semilogx(w, bode["g_qp"][flt]["mag_db"], styles[flt], color=colors[flt], lw=2, label=flt)
        axes[1, 1].semilogx(w, bode["g_qp"][flt]["phase_deg"], styles[flt], color=colors[flt], lw=2, label=flt)

    _style_ax(axes[0, 0], "In-Phase G_IP Magnitude", "dB")
    _style_ax(axes[1, 0], "In-Phase G_IP Phase", "deg")
    _style_ax(axes[0, 1], "Quadrature G_QP Magnitude", "dB")
    _style_ax(axes[1, 1], "Quadrature G_QP Phase", "deg")
    axes[1, 0].set_xlabel("Frequency (rad/s)")
    axes[1, 1].set_xlabel("Frequency (rad/s)")
    for ax in axes.ravel():
        ax.axvline(314.16, color="#ef4444", lw=0.8, alpha=0.6, linestyle="-.")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_bode_analysis.png")
    plt.close(fig)


def _plot_harmonics(sim: dict, pq: dict) -> None:
    t = sim["t"] * 1000.0
    m = (t >= 100.0) & (t <= 260.0)
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), dpi=140, sharex=True)
    fig.suptitle(
        f"Scenario IV-A: Grid Harmonics (MSOGI-UAPF) | V_THD: {pq['kpis']['v_thd_before_pct']}% -> {pq['kpis']['v_thd_after_pct']}% | "
        f"I_THD: {pq['kpis']['i_thd_before_pct']}% -> {pq['kpis']['i_thd_after_pct']}%",
        fontweight="bold", fontsize=10.5,
    )
    axes[0].plot(t[m], sim["v_gr"][m], color="#dc2626", lw=1.1, label="R")
    axes[0].plot(t[m], sim["v_gy"][m], color="#d97706", lw=1.0, label="Y")
    axes[0].plot(t[m], sim["v_gb"][m], color="#2563eb", lw=1.0, label="B")
    _style_ax(axes[0], "Distorted Grid Voltage v_g (Before Compensation)", "V")

    axes[1].plot(t[m], sim["v_lr"][m], color="#059669", lw=1.2, label="Compensated v_lr")
    axes[1].plot(t[m], sim["v_norm_r"][m], "--", color="#64748b", lw=0.9, label="Ideal v_norm")
    axes[1].legend(fontsize=8, loc="upper right")
    _style_ax(axes[1], "Compensated Load Voltage v_l (After SAPF)", "V")

    axes[2].plot(t[m], sim["i_lr"][m], color="#dc2626", lw=1.1, label="Load i_lr")
    axes[2].plot(t[m], sim["i_gr"][m], color="#2563eb", lw=1.3, label="Grid i_gr (Comp.)")
    axes[2].legend(fontsize=8, loc="upper right")
    _style_ax(axes[2], "Nonlinear Load Current vs Compensated Grid Current (Phase R)", "A")

    axes[3].plot(t[m], sim["v_dc"][m], color="#7c3aed", lw=1.3)
    axes[3].axhline(725.0, color="#64748b", ls="--", lw=0.8)
    _style_ax(axes[3], "DC Bus Voltage v_dc (Target 725 V)", "V")
    axes[3].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_harmonics_compensation.png")
    plt.close(fig)


def _plot_sag_swell(sim: dict) -> None:
    t = sim["t"] * 1000.0
    m = (t >= 80.0) & (t <= 360.0)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), dpi=140, sharex=True)
    fig.suptitle("Scenario IV-B: Asymmetrical 40% Voltage Sag & 40% Swell (MSOGI-SAPF)", fontweight="bold")
    axes[0].plot(t[m], sim["v_gr"][m], color="#dc2626", lw=1.0, label="R")
    axes[0].plot(t[m], sim["v_gy"][m], color="#d97706", lw=0.9, label="Y")
    axes[0].plot(t[m], sim["v_gb"][m], color="#2563eb", lw=0.9, label="B")
    _style_ax(axes[0], "Grid Voltage v_g (Sag 120-200 ms, Swell 250-330 ms)", "V")
    axes[1].plot(t[m], sim["v_cr"][m], color="#0891b2", lw=1.1, label="v_cr injected")
    _style_ax(axes[1], "SAPF Injected Compensating Voltage v_cr", "V")
    axes[2].plot(t[m], sim["v_lr"][m], color="#059669", lw=1.1, label="R")
    axes[2].plot(t[m], sim["v_ly"][m], color="#d97706", lw=0.9, alpha=0.8, label="Y")
    axes[2].plot(t[m], sim["v_lb"][m], color="#2563eb", lw=0.9, alpha=0.8, label="B")
    _style_ax(axes[2], "Restored Sinusoidal Load Voltage v_l", "V")
    axes[2].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_sag_swell.png")
    plt.close(fig)


def _plot_irradiance(sim: dict, pq: dict) -> None:
    t = np.array(pq["trends"]["t_ms"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), dpi=140, sharex=True)
    fig.suptitle("Scenario IV-C: Variable Solar Irradiance (1000 -> 0 -> 400 W/m²)", fontweight="bold")
    axes[0].plot(t, pq["trends"]["irradiance"], color="#f59e0b", lw=2.0)
    _style_ax(axes[0], "Solar Irradiance G", "W/m²")
    axes[1].plot(t, pq["trends"]["p_pvg_kw"], color="#10b981", lw=1.8, label="P_pvg")
    axes[1].plot(t, pq["trends"]["p_load_kw"], color="#6366f1", lw=1.8, label="P_load")
    axes[1].plot(t, pq["trends"]["p_grid_kw"], color="#ef4444", lw=1.8, label="P_grid")
    axes[1].axhline(0, color="#94a3b8", lw=0.8, ls="--")
    axes[1].legend(fontsize=8)
    _style_ax(axes[1], "Dynamic Active Power Sharing", "kW")
    axes[2].plot(t, pq["trends"]["pf_grid"], color="#2563eb", lw=1.8, label="Compensated Grid PF")
    axes[2].plot(t, pq["trends"]["pf_uncomp"], "--", color="#dc2626", lw=1.3, label="Uncompensated Load PF")
    axes[2].axhline(0.95, color="#059669", ls=":", lw=1.0, label="Target 0.95")
    axes[2].set_ylim(0.5, 1.05)
    axes[2].legend(fontsize=8)
    _style_ax(axes[2], "Grid Power Factor Monitoring", "PF")
    axes[2].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_irradiance_power_pf.png")
    plt.close(fig)


def _plot_dc_offset_comparison(s_s, s_e, s_m, p_s, p_e, p_m) -> None:
    t = s_s["t"] * 1000.0
    m = (t >= 80.0) & (t <= 360.0)
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.8), dpi=140, sharex=True)
    fig.suptitle("Scenario IV-E: Unbalanced Load + 5A DC Offset — SOGI vs ESOGI vs MSOGI", fontweight="bold")
    for ax, sim, pq, name, col in [
        (axes[0], s_s, p_s, "SOGI-FLL", "#10b981"),
        (axes[1], s_e, p_e, "ESOGI-FLL", "#f59e0b"),
        (axes[2], s_m, p_m, "MSOGI-FLL + NF (Proposed)", "#2563eb"),
    ]:
        ax.plot(t[m], sim["iqr_ref"][m], "--", color="#475569", lw=1.2, label="Reference i_qr")
        ax.plot(t[m], sim["iqr_est"][m], color=col, lw=1.6, label=f"{name} est.")
        ax.legend(fontsize=8, loc="upper right")
        _style_ax(
            ax,
            f"{name}  |  I_THD={pq['kpis']['i_thd_after_pct']}%  |  Residual={sim['dc_offset_residual_a']} A  |  Conv={sim['convergence_ms']} ms",
            "i_qr (A)",
        )
    axes[2].set_xlabel("Time (ms)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_dc_offset_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    rep = run_all_experiments(save_plots=True)
    print(f"Completed all experiments in {rep['runtime_s']} s")
    print(f"{'Scenario':16s} {'Filter':7s} {'V_THD_b':>8s} {'V_THD_a':>8s} {'I_THD_b':>8s} {'I_THD_a':>8s} {'PF_u':>6s} {'PF_c':>6s} {'Res(A)':>7s} {'Conv':>6s} {'State':12s}")
    for r in rep["summary"]:
        print(
            f"{r['scenario']:16s} {r['filter']:7s} {r['v_thd_before_pct']:7.2f}% {r['v_thd_after_pct']:7.2f}% "
            f"{r['i_thd_before_pct']:7.2f}% {r['i_thd_after_pct']:7.2f}% {r['pf_uncomp']:6.3f} {r['pf_comp']:6.3f} "
            f"{r['dc_offset_res_a']:7.2f} {r['convergence_ms']:5.1f}m {r['state']:12s}"
        )
