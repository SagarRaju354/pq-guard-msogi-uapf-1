"""Smart Power Quality Monitoring & Automatic Alert Engine.

Implements all 6 extension requirements from project.pdf:
  1. Continuous voltage and current monitoring (cycle-by-cycle RMS & waveforms)
  2. Total Harmonic Distortion (THD) via coherent FFT (before & after compensation)
  3. Voltage sag, voltage swell, interruption, and unbalance detection (IEEE 1159)
  4. Power factor monitoring (true PF, displacement PF, target line, lead/lag)
  5. Automatic warnings/alerts with severity levels, timestamps, and recommendations
  6. Normal vs abnormal operating condition classification & PME-style KPI summaries
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .parameters import DEFAULT_PARAMS, DEFAULT_THRESHOLDS, PQThresholds, SystemParameters


def compute_fft_thd(
    signal_1d: np.ndarray,
    dt: float,
    f_fund: float = 50.0,
    max_order: int = 25,
) -> dict[str, Any]:
    """Compute exact coherent-window FFT harmonic spectrum & THD% up to max_order."""
    samples_per_cycle = int(round(1.0 / (f_fund * dt)))
    n_cycles = max(1, len(signal_1d) // samples_per_cycle)
    n_fft = n_cycles * samples_per_cycle
    seg = signal_1d[:n_fft]
    if n_fft < samples_per_cycle:
        return {"thd_pct": 0.0, "fundamental_peak": 0.0, "dc_offset": 0.0, "harmonics": []}

    spec = np.fft.rfft(seg) / (n_fft / 2.0)
    dc_val = float(np.real(spec[0]) / 2.0)
    # Coherent bin for order h is h * n_cycles
    f1_bin = n_cycles
    f1_mag = float(abs(spec[f1_bin])) if f1_bin < len(spec) else 0.0
    if f1_mag < 1e-6:
        return {"thd_pct": 0.0, "fundamental_peak": 0.0, "dc_offset": round(dc_val, 3), "harmonics": []}

    harmonics = []
    sq_sum = 0.0
    for order in range(1, max_order + 1):
        idx = order * n_cycles
        mag = float(abs(spec[idx])) if idx < len(spec) else 0.0
        pct = (mag / f1_mag) * 100.0
        if order >= 2:
            sq_sum += mag * mag
        harmonics.append({
            "order": order,
            "freq_hz": order * f_fund,
            "mag_peak": round(mag, 3),
            "pct_fund": round(pct, 2),
        })

    thd_pct = (math.sqrt(sq_sum) / f1_mag) * 100.0
    return {
        "thd_pct": round(thd_pct, 2),
        "fundamental_peak": round(f1_mag, 2),
        "dc_offset": round(dc_val, 2),
        "harmonics": harmonics,
    }


def _cycle_rms_series(
    sig: np.ndarray,
    samples_per_cycle: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding 1-cycle (20 ms) RMS series sampled every `step` points."""
    sq = sig * sig
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    centers = []
    vals = []
    for end in range(samples_per_cycle, len(sig) + 1, step):
        start = end - samples_per_cycle
        mean_sq = (cs[end] - cs[start]) / samples_per_cycle
        centers.append(end - samples_per_cycle // 2)
        vals.append(math.sqrt(max(mean_sq, 0.0)))
    return np.array(centers, dtype=int), np.array(vals, dtype=float)


def _cycle_mean_series(sig: np.ndarray, samples_per_cycle: int, step: int) -> np.ndarray:
    cs = np.concatenate(([0.0], np.cumsum(sig)))
    vals = []
    for end in range(samples_per_cycle, len(sig) + 1, step):
        start = end - samples_per_cycle
        vals.append((cs[end] - cs[start]) / samples_per_cycle)
    return np.array(vals, dtype=float)


def analyze_power_quality(
    sim: dict,
    params: SystemParameters = DEFAULT_PARAMS,
    thresholds: PQThresholds = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Analyze a completed simulation dict and emit full smart PQ monitoring telemetry."""
    t = sim["t"]
    dt = sim["dt"]
    spc = int(round(1.0 / (params.freq_hz * dt)))
    # Evaluation step: quarter cycle (5 ms = 50 samples at 10 kHz)
    step = max(1, spc // 4)

    # 1. Cycle-by-cycle RMS for grid V, load V, load I, grid I
    idx_c, vgr_rms = _cycle_rms_series(sim["v_gr"], spc, step)
    _, vgy_rms = _cycle_rms_series(sim["v_gy"], spc, step)
    _, vgb_rms = _cycle_rms_series(sim["v_gb"], spc, step)

    _, vlr_rms = _cycle_rms_series(sim["v_lr"], spc, step)
    _, vly_rms = _cycle_rms_series(sim["v_ly"], spc, step)
    _, vlb_rms = _cycle_rms_series(sim["v_lb"], spc, step)

    _, ilr_rms = _cycle_rms_series(sim["i_lr"], spc, step)
    _, ily_rms = _cycle_rms_series(sim["i_ly"], spc, step)
    _, ilb_rms = _cycle_rms_series(sim["i_lb"], spc, step)

    _, igr_rms = _cycle_rms_series(sim["i_gr"], spc, step)
    _, igy_rms = _cycle_rms_series(sim["i_gy"], spc, step)
    _, igb_rms = _cycle_rms_series(sim["i_gb"], spc, step)

    t_mon = t[idx_c]
    v_nom = params.v_ph_rms

    # Per-unit voltage
    vg_pu_r, vg_pu_y, vg_pu_b = vgr_rms / v_nom, vgy_rms / v_nom, vgb_rms / v_nom
    vl_pu_r, vl_pu_y, vl_pu_b = vlr_rms / v_nom, vly_rms / v_nom, vlb_rms / v_nom
    vg_pu_avg = (vg_pu_r + vg_pu_y + vg_pu_b) / 3.0
    vl_pu_avg = (vl_pu_r + vl_pu_y + vl_pu_b) / 3.0

    # Voltage & current unbalance (% max deviation from 3-phase mean)
    def unbalance_pct(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        avg = (a + b + c) / 3.0
        max_dev = np.maximum(np.maximum(np.abs(a - avg), np.abs(b - avg)), np.abs(c - avg))
        return np.where(avg > 1.0, (max_dev / np.maximum(avg, 1.0)) * 100.0, 0.0)

    v_unb_grid = unbalance_pct(vgr_rms, vgy_rms, vgb_rms)
    v_unb_load = unbalance_pct(vlr_rms, vly_rms, vlb_rms)
    i_unb_load = unbalance_pct(ilr_rms, ily_rms, ilb_rms)
    i_unb_grid = unbalance_pct(igr_rms, igy_rms, igb_rms)

    # Active / apparent / reactive power & true Power Factor trend
    p_grid_avg = _cycle_mean_series(sim["p_grid_kw"], spc, step)
    p_load_avg = _cycle_mean_series(sim["p_load_kw"], spc, step)
    p_pvg_avg = _cycle_mean_series(sim["p_pvg_kw"], spc, step)
    vdc_avg = _cycle_mean_series(sim["v_dc"], spc, step)
    dc_ilr_avg = _cycle_mean_series(sim["i_lr"], spc, step)

    s_grid_kva = (vgr_rms * igr_rms + vgy_rms * igy_rms + vgb_rms * igb_rms) / 1000.0
    s_load_kva = (vlr_rms * ilr_rms + vly_rms * ily_rms + vlb_rms * ilb_rms) / 1000.0

    pf_grid = np.clip(np.abs(p_grid_avg) / np.maximum(s_grid_kva, 0.2), 0.0, 1.0)
    # Uncompensated grid PF (what the grid would see without PAPF)
    pf_uncomp = np.clip(np.abs(p_load_avg) / np.maximum(s_load_kva, 0.2), 0.0, 1.0)
    q_grid_kvar = np.sqrt(np.maximum(s_grid_kva**2 - p_grid_avg**2, 0.0))
    q_load_kvar = np.sqrt(np.maximum(s_load_kva**2 - p_load_avg**2, 0.0))

    # 2. Sliding-window THD trend (every 1 cycle, up to 25th harmonic)
    v_thd_before_series = []
    v_thd_after_series = []
    i_thd_before_series = []
    i_thd_after_series = []
    for c_idx in idx_c:
        start = max(0, c_idx - spc // 2)
        end = min(len(t), start + spc)
        if end - start < spc:
            start = max(0, end - spc)
        v_thd_before_series.append(compute_fft_thd(sim["v_gr"][start:end], dt, params.freq_hz)["thd_pct"])
        v_thd_after_series.append(compute_fft_thd(sim["v_lr"][start:end], dt, params.freq_hz)["thd_pct"])
        i_thd_before_series.append(compute_fft_thd(sim["i_lr"][start:end], dt, params.freq_hz)["thd_pct"])
        i_thd_after_series.append(compute_fft_thd(sim["i_gr"][start:end], dt, params.freq_hz)["thd_pct"])

    # 3. Representative FFT analysis window (inside fault window if present, else steady state)
    fw0, fw1 = sim["fault_window_s"]
    if fw1 > fw0 + 0.04:
        # Pick 2 complete steady cycles inside fault window (skipping first 20 ms filter transient)
        win_start_s = min(fw0 + 0.04, fw1 - 0.04)
        win_start_idx = max(int(win_start_s / dt), 2 * spc)
        win_end_idx = min(win_start_idx + 2 * spc, len(t))
        if win_end_idx - win_start_idx < spc:
            win_start_idx = max(0, len(t) - 2 * spc)
            win_end_idx = len(t)
    else:
        win_start_idx = max(0, len(t) - 4 * spc)
        win_end_idx = min(win_start_idx + 2 * spc, len(t))

    fft_v_before = compute_fft_thd(sim["v_gr"][win_start_idx:win_end_idx], dt, params.freq_hz)
    fft_v_after = compute_fft_thd(sim["v_lr"][win_start_idx:win_end_idx], dt, params.freq_hz)
    fft_i_before = compute_fft_thd(sim["i_lr"][win_start_idx:win_end_idx], dt, params.freq_hz)
    fft_i_after = compute_fft_thd(sim["i_gr"][win_start_idx:win_end_idx], dt, params.freq_hz)
    i_fft_phase = "R"
    # If phase 'r' load is disconnected during the analysis window (IV-D / IV-E),
    # report active loaded phase 'y' for the harmonic spectrum while flagging phase 'r' unbalance.
    if fft_i_before["fundamental_peak"] < 1.0:
        fft_i_before = compute_fft_thd(sim["i_ly"][win_start_idx:win_end_idx], dt, params.freq_hz)
        fft_i_after = compute_fft_thd(sim["i_gy"][win_start_idx:win_end_idx], dt, params.freq_hz)
        i_fft_phase = "Y (R open)"

    # Also compute clean normal reference THD for complete comparison
    fft_v_normal = compute_fft_thd(sim["v_norm_r"][win_start_idx:win_end_idx], dt, params.freq_hz)

    # Peak window THD reduction metrics
    v_thd_before_pct = fft_v_before["thd_pct"]
    v_thd_after_pct = fft_v_after["thd_pct"]
    i_thd_before_pct = fft_i_before["thd_pct"]
    i_thd_after_pct = fft_i_after["thd_pct"]

    v_reduction_pct = (
        round((1.0 - v_thd_after_pct / v_thd_before_pct) * 100.0, 1)
        if v_thd_before_pct > 0.5 else 0.0
    )
    i_reduction_pct = (
        round((1.0 - i_thd_after_pct / i_thd_before_pct) * 100.0, 1)
        if i_thd_before_pct > 0.5 else 0.0
    )

    # 4. Automatic Warning & Event Detection Engine
    alerts: list[dict[str, Any]] = []
    event_counts = {
        "Transients": 0,
        "Interruptions": 0,
        "Sags": 0,
        "Under Voltage": 0,
        "Over Voltage": 0,
        "Swells": 0,
        "Harmonics": 0,
        "Unbalance": 0,
        "DC Offset": 0,
        "Low PF": 0,
    }
    impact_matrix = {
        "impact": {"external": 0, "internal": 0, "undetermined": 0},
        "no_impact": {"external": 0, "internal": 0, "undetermined": 0},
    }
    comp_on = bool(sim["config"]["compensation_enabled"])
    next_id = 1

    def add_alert(
        category: str,
        severity: str,
        source: str,
        t_start: float,
        t_end: float,
        metric: str,
        value: str,
        threshold: str,
        message: str,
        recommendation: str,
        mitigated: bool,
    ) -> None:
        nonlocal next_id
        alerts.append({
            "id": f"PQ-{next_id:03d}",
            "category": category,
            "severity": severity,
            "source": source,
            "time_start_ms": round(t_start * 1000.0, 1),
            "time_end_ms": round(t_end * 1000.0, 1),
            "duration_ms": round(max((t_end - t_start) * 1000.0, 5.0), 1),
            "metric": metric,
            "value": value,
            "threshold": threshold,
            "message": message,
            "recommendation": recommendation,
            "mitigated": mitigated,
            "status": "Mitigated by UAPF" if mitigated else "Active Abnormal",
        })
        next_id += 1
        src_key = "external" if "Grid" in source else ("internal" if "Load" in source or "PV" in source else "undetermined")
        bucket = "no_impact" if (mitigated or severity == "INFO") else "impact"
        impact_matrix[bucket][src_key] += 1

    def contiguous_events(cond: np.ndarray) -> list[tuple[int, int]]:
        events = []
        in_evt = False
        s_idx = 0
        for k_i, flag in enumerate(cond):
            if flag and not in_evt:
                in_evt = True
                s_idx = k_i
            elif not flag and in_evt:
                in_evt = False
                events.append((s_idx, k_i - 1))
        if in_evt:
            events.append((s_idx, len(cond) - 1))
        return events

    # Detect Voltage Interruptions on grid side
    min_vg_pu = np.minimum(np.minimum(vg_pu_r, vg_pu_y), vg_pu_b)
    max_vg_pu = np.maximum(np.maximum(vg_pu_r, vg_pu_y), vg_pu_b)
    min_vl_pu = np.minimum(np.minimum(vl_pu_r, vl_pu_y), vl_pu_b)
    max_vl_pu = np.maximum(np.maximum(vl_pu_r, vl_pu_y), vl_pu_b)

    for s_i, e_i in contiguous_events(min_vg_pu < thresholds.interruption_pu_threshold):
        event_counts["Interruptions"] += 1
        add_alert(
            "Voltage Interruption", "CRITICAL", "Grid (External)",
            float(t_mon[s_i]), float(t_mon[e_i]),
            "V_grid (min pu)", f"{min_vg_pu[s_i:e_i + 1].min():.2f} pu", "< 0.10 pu",
            "Severe grid voltage interruption detected.",
            "Engage UPS/backup transfer and verify grid breaker status.",
            mitigated=bool(min_vl_pu[s_i:e_i + 1].min() >= thresholds.sag_pu_threshold),
        )

    # Detect Voltage Sags (IEEE 1159: 0.10 <= V < 0.90 pu)
    sag_mask = (min_vg_pu >= thresholds.interruption_pu_threshold) & (min_vg_pu < thresholds.sag_pu_threshold)
    for s_i, e_i in contiguous_events(sag_mask):
        if e_i - s_i < 1:
            continue
        event_counts["Sags"] += 1
        # Identify affected phases
        affected = []
        if vg_pu_r[s_i:e_i + 1].min() < thresholds.sag_pu_threshold:
            affected.append("R")
        if vg_pu_y[s_i:e_i + 1].min() < thresholds.sag_pu_threshold:
            affected.append("Y")
        if vg_pu_b[s_i:e_i + 1].min() < thresholds.sag_pu_threshold:
            affected.append("B")
        sag_min = float(min_vg_pu[s_i:e_i + 1].min())
        post_min = float(min_vl_pu[s_i:e_i + 1].min())
        mitigated = comp_on and post_min >= thresholds.sag_pu_threshold
        add_alert(
            "Voltage Sag",
            "WARNING" if mitigated else "CRITICAL",
            "Grid (External)",
            float(t_mon[s_i]), float(t_mon[e_i]),
            f"V_grid phase {'/'.join(affected)}",
            f"{sag_min:.2f} pu (load: {post_min:.2f} pu)",
            "< 0.90 pu",
            f"Asymmetrical voltage sag on phase(s) {'/'.join(affected)} ({(1 - sag_min) * 100:.0f}% dip).",
            "SAPF injects in-phase compensating voltage to protect sensitive loads." if mitigated else "Enable SAPF compensation immediately to restore rated load voltage.",
            mitigated=mitigated,
        )

    # Detect Voltage Swells (IEEE 1159: V > 1.10 pu)
    swell_mask = max_vg_pu > thresholds.swell_pu_threshold
    for s_i, e_i in contiguous_events(swell_mask):
        if e_i - s_i < 1:
            continue
        event_counts["Swells"] += 1
        affected = []
        if vg_pu_r[s_i:e_i + 1].max() > thresholds.swell_pu_threshold:
            affected.append("R")
        if vg_pu_y[s_i:e_i + 1].max() > thresholds.swell_pu_threshold:
            affected.append("Y")
        if vg_pu_b[s_i:e_i + 1].max() > thresholds.swell_pu_threshold:
            affected.append("B")
        sw_max = float(max_vg_pu[s_i:e_i + 1].max())
        post_max = float(max_vl_pu[s_i:e_i + 1].max())
        mitigated = comp_on and post_max <= thresholds.swell_pu_threshold
        add_alert(
            "Voltage Swell",
            "WARNING" if mitigated else "CRITICAL",
            "Grid (External)",
            float(t_mon[s_i]), float(t_mon[e_i]),
            f"V_grid phase {'/'.join(affected)}",
            f"{sw_max:.2f} pu (load: {post_max:.2f} pu)",
            "> 1.10 pu",
            f"Asymmetrical voltage swell on phase(s) {'/'.join(affected)} (+{(sw_max - 1) * 100:.0f}%).",
            "SAPF injects out-of-phase voltage to clamp load terminal voltage." if mitigated else "Enable SAPF compensation to prevent load over-voltage damage.",
            mitigated=mitigated,
        )

    # Mild under/over voltage tracking (0.90-0.94 or 1.06-1.10)
    uv_mask = (min_vg_pu >= 0.90) & (min_vg_pu < 0.95)
    ov_mask = (max_vg_pu > 1.05) & (max_vg_pu <= 1.10)
    event_counts["Under Voltage"] = len(contiguous_events(uv_mask))
    event_counts["Over Voltage"] = len(contiguous_events(ov_mask))

    # Voltage Harmonic Distortion Alert (IEEE 519)
    vt_arr = np.array(v_thd_before_series)
    vt_after_arr = np.array(v_thd_after_series)
    for s_i, e_i in contiguous_events(vt_arr > thresholds.thd_voltage_limit_pct):
        event_counts["Harmonics"] += 1
        pk_before = float(vt_arr[s_i:e_i + 1].max())
        pk_after = float(vt_after_arr[s_i:e_i + 1].mean())
        mitigated = comp_on and pk_after <= thresholds.thd_voltage_limit_pct
        sev = "WARNING" if mitigated else "CRITICAL"
        add_alert(
            "Voltage Harmonics", sev, "Grid (External)",
            float(t_mon[s_i]), float(t_mon[e_i]),
            "V_THD (IEEE-519)",
            f"{pk_before:.2f}% -> {pk_after:.2f}%",
            f"> {thresholds.thd_voltage_limit_pct:.1f}%",
            f"Grid voltage THD exceeded IEEE-519 limit ({pk_before:.1f}%).",
            "MSOGI-SAPF actively cancelled 3rd/5th/7th/11th harmonics." if mitigated else "Switch controller to MSOGI-FLL + Notch Filter and enable UAPF.",
            mitigated=mitigated,
        )

    # Current Harmonic Distortion Alert (Nonlinear load)
    it_arr = np.array(i_thd_before_series)
    it_after_arr = np.array(i_thd_after_series)
    if float(np.median(it_arr)) > thresholds.thd_current_limit_pct:
        event_counts["Harmonics"] += 1
        before_val = float(np.median(it_arr))
        after_val = float(np.median(it_after_arr[max(1, len(it_after_arr) // 3):]))
        mitigated = comp_on and after_val <= thresholds.thd_current_limit_pct
        add_alert(
            "Current Harmonics",
            "INFO" if mitigated else "CRITICAL",
            "Load (Internal)",
            float(t_mon[0]), float(t_mon[-1]),
            "I_THD (IEEE-519)",
            f"{before_val:.2f}% -> {after_val:.2f}%",
            f"> {thresholds.thd_current_limit_pct:.1f}%",
            f"Nonlinear rectifier load introduces {before_val:.1f}% current THD.",
            "PAPF injects counter-phase harmonics to keep grid current compliant." if mitigated else "Enable PAPF shunt harmonic filtering to meet IEEE-519.",
            mitigated=mitigated,
        )

    # Phase Unbalance Alerts
    for s_i, e_i in contiguous_events(i_unb_load > thresholds.current_unbalance_warn_pct):
        if e_i - s_i < 1:
            continue
        event_counts["Unbalance"] += 1
        u_pk = float(i_unb_load[s_i:e_i + 1].max())
        u_after = float(i_unb_grid[s_i:e_i + 1].mean())
        mitigated = comp_on and u_after < 8.0
        add_alert(
            "Load Current Unbalance",
            "WARNING" if mitigated else "CRITICAL",
            "Load (Internal)",
            float(t_mon[s_i]), float(t_mon[e_i]),
            "I_unbalance",
            f"{u_pk:.1f}% (grid: {u_after:.1f}%)",
            f"> {thresholds.current_unbalance_warn_pct:.1f}%",
            "Severe phase load unbalance (phase R disconnected or asymmetric).",
            "PAPF balances 3-phase grid currents automatically." if mitigated else "Rebalance feeder loads or activate PAPF compensation.",
            mitigated=mitigated,
        )

    # DC Offset Alert on sensed load current
    if np.max(np.abs(dc_ilr_avg)) > thresholds.dc_offset_warn_a:
        event_counts["DC Offset"] += 1
        dc_val = float(np.max(np.abs(dc_ilr_avg)))
        f_type = sim["config"]["filter_type"]
        mitigated = f_type in ("MSOGI", "ESOGI") and comp_on
        add_alert(
            "Sensor DC Offset",
            "WARNING" if mitigated else "CRITICAL",
            "Load (Internal)",
            float(t_mon[0]), float(t_mon[-1]),
            "I_lr DC component",
            f"{dc_val:.2f} A (res: {sim['dc_offset_residual_a']:.2f} A)",
            f"> {thresholds.dc_offset_warn_a:.1f} A",
            f"DC offset detected on phase R current sensor; filter={f_type}.",
            "MSOGI Notch+LPF suppresses DC offset with fast convergence." if f_type == "MSOGI" else "Switch from SOGI to MSOGI-FLL to eliminate DC offset oscillation.",
            mitigated=mitigated,
        )

    # Low Power Factor Warning (uncompensated vs compensated)
    pf_check = pf_grid if comp_on else pf_uncomp
    steady_pf = float(np.median(pf_check[max(1, len(pf_check) // 3):]))
    uncomp_pf = float(np.median(pf_uncomp[max(1, len(pf_uncomp) // 3):]))
    if steady_pf < thresholds.pf_target:
        event_counts["Low PF"] += 1
        sev = "CRITICAL" if steady_pf < thresholds.pf_critical else "WARNING"
        add_alert(
            "Low Power Factor", sev, "Load (Internal)",
            float(t_mon[0]), float(t_mon[-1]),
            "Grid Power Factor",
            f"{steady_pf:.3f} lagging",
            f"< {thresholds.pf_target:.2f}",
            f"Grid power factor ({steady_pf:.3f}) fell below target ({thresholds.pf_target:.2f}).",
            "Enable PAPF reactive power compensation to restore near-unity power factor.",
            mitigated=False,
        )

    # PV Irradiance / DSTATCOM Night Mode Transition
    irr_series = np.interp(t_mon, t, sim["irradiance"])
    zero_irr = irr_series < 50.0
    for s_i, e_i in contiguous_events(zero_irr):
        event_counts["Transients"] += 1
        add_alert(
            "PV Mode Transition", "INFO", "PV Array (Internal)",
            float(t_mon[s_i]), float(t_mon[e_i]),
            "Solar Irradiance G",
            "0 W/m^2 (DSTATCOM mode)",
            "< 50 W/m^2",
            "Zero solar irradiance: grid reverses power flow while PAPF acts as DSTATCOM.",
            "Normal nocturnal operation; verify DC bus stays locked near 725 V.",
            mitigated=True,
        )

    # DC bus deviation check
    vdc_dev = np.abs(vdc_avg - params.v_dc_ref) / params.v_dc_ref * 100.0
    max_vdc_dev = float(vdc_dev.max())
    if max_vdc_dev > thresholds.dc_bus_warn_pct:
        event_counts["Transients"] += 1
        add_alert(
            "DC Bus Transient",
            "CRITICAL" if max_vdc_dev > thresholds.dc_bus_crit_pct else "WARNING",
            "PV Array (Internal)",
            float(t_mon[0]), float(t_mon[-1]),
            "V_dc deviation",
            f"{max_vdc_dev:.2f}% ({vdc_avg.min():.1f}-{vdc_avg.max():.1f} V)",
            f"> +/-{thresholds.dc_bus_warn_pct:.1f}%",
            "Transient deviation on 725 V DC link during disturbance step.",
            "PI regulator + PVG feedforward restores DC bus voltage to 725 V.",
            mitigated=True,
        )

    # 5. Overall operating state classification (requirement #6)
    crit_count = sum(1 for a in alerts if a["severity"] == "CRITICAL")
    warn_count = sum(1 for a in alerts if a["severity"] == "WARNING")
    info_count = sum(1 for a in alerts if a["severity"] == "INFO")

    unmitigated_crit = sum(1 for a in alerts if a["severity"] == "CRITICAL" and not a["mitigated"])
    unmitigated_warn = sum(1 for a in alerts if a["severity"] == "WARNING" and not a["mitigated"])

    if unmitigated_crit > 0:
        op_state = "CRITICAL"
        op_label = "Abnormal — Action Required"
    elif unmitigated_warn > 0:
        op_state = "WARNING"
        op_label = "Degraded — Poor Power Quality"
    elif warn_count > 0 or crit_count > 0:
        op_state = "COMPENSATED"
        op_label = "Disturbance Detected & Compensated"
    else:
        op_state = "NORMAL"
        op_label = "Normal Operating Condition"

    # Compute compliance flags
    v_ieee519 = v_thd_after_pct <= thresholds.thd_voltage_limit_pct
    i_ieee519 = i_thd_after_pct <= thresholds.thd_current_limit_pct
    pf_ok = steady_pf >= thresholds.pf_target

    # Build operating mode summary
    mean_irr = float(np.mean(sim["irradiance"]))
    if mean_irr < 50.0:
        mode_text = "DSTATCOM Night Mode (0 W/m^2)"
    elif float(np.median(p_grid_avg[max(1, len(p_grid_avg) // 3):])) < -0.5:
        mode_text = "PV Exporting to Grid + Active Filtering"
    else:
        mode_text = "PV + Grid Sharing Load + Active Filtering"

    # Also compute Displacement Power Factor (DPF = cos(phi_1)) using fundamental FFT bins
    v_seg_f = sim["v_gr"][win_start_idx:win_end_idx]
    i_seg_f = sim["i_gr"][win_start_idx:win_end_idx]
    n_f = len(v_seg_f)
    spc_f = max(1, int(round(1.0 / (params.freq_hz * dt))))
    n_cyc_f = max(1, n_f // spc_f)
    vf_spec = np.fft.rfft(v_seg_f)
    if_spec = np.fft.rfft(i_seg_f)
    if n_cyc_f < len(vf_spec) and abs(vf_spec[n_cyc_f]) > 1e-6 and abs(if_spec[n_cyc_f]) > 1e-6:
        dphi = float(np.angle(vf_spec[n_cyc_f]) - np.angle(if_spec[n_cyc_f]))
        dpf_comp = abs(math.cos(dphi))
    else:
        dpf_comp = 1.0

    return {
        "operating_status": {
            "state": op_state,
            "label": op_label,
            "mode": mode_text,
            "compensation_enabled": comp_on,
            "filter_type": sim["config"]["filter_type"],
            "ieee519_voltage_pass": bool(v_ieee519),
            "ieee519_current_pass": bool(i_ieee519),
            "pf_target_pass": bool(pf_ok),
            "health_score": _compute_health_score(v_thd_after_pct, i_thd_after_pct, steady_pf, float(np.max(v_unb_load)), unmitigated_crit, unmitigated_warn),
        },
        "kpis": {
            "v_thd_before_pct": v_thd_before_pct,
            "v_thd_after_pct": v_thd_after_pct,
            "v_thd_reduction_pct": v_reduction_pct,
            "i_thd_before_pct": i_thd_before_pct,
            "i_thd_after_pct": i_thd_after_pct,
            "i_thd_reduction_pct": i_reduction_pct,
            "pf_uncompensated": round(uncomp_pf, 3),
            "pf_compensated": round(steady_pf, 3),
            "dpf_compensated": round(dpf_comp, 3),
            "i_fft_phase": i_fft_phase,
            "v_grid_rms_avg": round(float(np.mean((vgr_rms + vgy_rms + vgb_rms) / 3.0)), 1),
            "v_load_rms_avg": round(float(np.mean((vlr_rms + vly_rms + vlb_rms) / 3.0)), 1),
            "v_grid_min_pu": round(float(min_vg_pu.min()), 2),
            "v_grid_max_pu": round(float(max_vg_pu.max()), 2),
            "v_load_min_pu": round(float(min_vl_pu.min()), 2),
            "v_load_max_pu": round(float(max_vl_pu.max()), 2),
            "i_load_rms_avg": round(float(np.mean((ilr_rms + ily_rms + ilb_rms) / 3.0)), 1),
            "i_grid_rms_avg": round(float(np.mean((igr_rms + igy_rms + igb_rms) / 3.0)), 1),
            "v_unbalance_grid_max_pct": round(float(v_unb_grid.max()), 2),
            "v_unbalance_load_max_pct": round(float(v_unb_load.max()), 2),
            "i_unbalance_load_max_pct": round(float(i_unb_load.max()), 2),
            "i_unbalance_grid_max_pct": round(float(i_unb_grid.max()), 2),
            "v_dc_avg": round(float(np.mean(vdc_avg)), 1),
            "v_dc_min": round(float(vdc_avg.min()), 1),
            "v_dc_max": round(float(vdc_avg.max()), 1),
            "p_load_avg_kw": round(float(np.mean(p_load_avg)), 2),
            "p_grid_avg_kw": round(float(np.mean(p_grid_avg)), 2),
            "p_pvg_avg_kw": round(float(np.mean(p_pvg_avg)), 2),
            "q_load_avg_kvar": round(float(np.mean(q_load_kvar)), 2),
            "q_grid_avg_kvar": round(float(np.mean(q_grid_kvar)), 2),
            "dc_offset_residual_a": sim["dc_offset_residual_a"],
            "convergence_ms": sim["convergence_ms"],
            "critical_count": crit_count,
            "warning_count": warn_count,
            "info_count": info_count,
            "total_events": len(alerts),
        },
        "fft": {
            "window_ms": [round(win_start_idx * dt * 1000.0, 1), round(win_end_idx * dt * 1000.0, 1)],
            "v_normal": fft_v_normal,
            "v_before": fft_v_before,
            "v_after": fft_v_after,
            "i_before": fft_i_before,
            "i_after": fft_i_after,
        },
        "trends": {
            "t_ms": np.round(t_mon * 1000.0, 1).tolist(),
            "vg_pu_r": np.round(vg_pu_r, 3).tolist(),
            "vg_pu_y": np.round(vg_pu_y, 3).tolist(),
            "vg_pu_b": np.round(vg_pu_b, 3).tolist(),
            "vg_pu_avg": np.round(vg_pu_avg, 3).tolist(),
            "vl_pu_avg": np.round(vl_pu_avg, 3).tolist(),
            "pf_grid": np.round(pf_grid, 3).tolist(),
            "pf_uncomp": np.round(pf_uncomp, 3).tolist(),
            "v_thd_before": [round(x, 2) for x in v_thd_before_series],
            "v_thd_after": [round(x, 2) for x in v_thd_after_series],
            "i_thd_before": [round(x, 2) for x in i_thd_before_series],
            "i_thd_after": [round(x, 2) for x in i_thd_after_series],
            "v_unb_grid": np.round(v_unb_grid, 2).tolist(),
            "v_unb_load": np.round(v_unb_load, 2).tolist(),
            "i_unb_load": np.round(i_unb_load, 2).tolist(),
            "i_unb_grid": np.round(i_unb_grid, 2).tolist(),
            "p_load_kw": np.round(p_load_avg, 2).tolist(),
            "p_grid_kw": np.round(p_grid_avg, 2).tolist(),
            "p_pvg_kw": np.round(p_pvg_avg, 2).tolist(),
            "v_dc": np.round(vdc_avg, 1).tolist(),
            "irradiance": np.round(irr_series, 0).tolist(),
        },
        "alerts": alerts,
        "event_counts": event_counts,
        "impact_matrix": impact_matrix,
        "thresholds": {
            "thd_voltage_limit_pct": thresholds.thd_voltage_limit_pct,
            "thd_current_limit_pct": thresholds.thd_current_limit_pct,
            "sag_pu": thresholds.sag_pu_threshold,
            "swell_pu": thresholds.swell_pu_threshold,
            "pf_target": thresholds.pf_target,
        },
    }


def _compute_health_score(
    v_thd: float,
    i_thd: float,
    pf: float,
    v_unb: float,
    crit: int,
    warn: int,
) -> int:
    score = 100.0
    score -= max(0.0, v_thd - 1.5) * 3.0
    score -= max(0.0, i_thd - 1.5) * 2.5
    score -= max(0.0, 0.98 - pf) * 140.0
    score -= max(0.0, v_unb - 1.0) * 4.0
    score -= crit * 14.0 + warn * 5.0
    return int(max(12, min(100, round(score))))
