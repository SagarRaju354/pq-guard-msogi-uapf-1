"""Design parameters (Table 1), IEEE thresholds, and paper reference benchmarks.

Source paper:
    K. M. Sanjeeva Kumar and S. Das, "Enhanced Power Quality Control in Grid Tied
    PVG-UAPF Systems Using a Modified Second Order Generalized Integrator and
    Notch Filter," IEEE Access, vol. 13, pp. 79430-79443, 2025.
    DOI: 10.1109/ACCESS.2025.3565152
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SystemParameters:
    # Grid & nominal quantities (Table 1)
    v_ll_rms: float = 415.0          # Line-to-line RMS voltage (V)
    freq_hz: float = 50.0            # Nominal grid frequency (Hz)
    omega_n: float = 314.1592653589793  # 100*pi rad/s (paper notes 314 rad/s)
    v_dc_ref: float = 725.0          # DC bus reference voltage (V)
    c_dc_uf: float = 9400.0          # DC bus capacitance (uF)
    kp_dc: float = 0.314             # DC bus PI proportional gain
    ki_dc: float = 0.11              # DC bus PI integral gain

    # SAPF / PAPF passive elements (Table 1)
    l_p_mh: float = 1.0              # PAPF coupling inductance (mH)
    l_s_mh: float = 4.0              # SAPF coupling inductance (mH)
    r_s_ohm: float = 5.0             # SAPF RC filter resistance (Ohm)
    r_p_ohm: float = 10.0            # PAPF RC filter resistance (Ohm)
    c_s_uf: float = 25.0             # SAPF RC filter capacitance (uF)
    c_p_uf: float = 10.0             # PAPF RC filter capacitance (uF)
    transformer_kva: float = 20.0    # Series injection transformer rating (kVA)

    # Nonlinear load parameters (Table 1)
    load_r_ohm: float = 15.0
    load_l_mh: float = 80.0
    load_c_uf: float = 10.0
    load_nominal_kw: float = 21.0    # Table 5 active load power (kW)

    # PV array parameters (Table 1)
    pv_ns: int = 24
    pv_np: int = 8
    pv_voc: float = 36.3
    pv_isc: float = 7.84
    pv_vmp: float = 29.0
    pv_imp: float = 7.35
    pv_nominal_kw: float = 41.0      # ~24*8*29*7.35 = 40.92 kW

    # Default MSOGI-FLL filter parameters (Section III-A & Table 8)
    m_damping: float = 1.414         # SOGI damping factor
    k_notch: float = 0.707           # Notch filter damping factor

    @property
    def v_ph_rms(self) -> float:
        return self.v_ll_rms / math.sqrt(3.0)

    @property
    def v_ph_peak(self) -> float:
        return self.v_ph_rms * math.sqrt(2.0)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["v_ph_rms"] = round(self.v_ph_rms, 2)
        data["v_ph_peak"] = round(self.v_ph_peak, 2)
        return data


@dataclass(frozen=True)
class PQThresholds:
    """IEEE 519 & IEEE 1159 power quality monitoring thresholds."""
    thd_voltage_limit_pct: float = 5.0    # IEEE 519 LV bus (<1 kV) individual/total limit (5% / 8% - conservative 5%)
    thd_voltage_warn_pct: float = 3.5
    thd_current_limit_pct: float = 5.0    # IEEE 519 strict TDD/THD limit
    thd_current_warn_pct: float = 3.5
    sag_pu_threshold: float = 0.90        # IEEE 1159 voltage sag (< 0.90 pu)
    swell_pu_threshold: float = 1.10      # IEEE 1159 voltage swell (> 1.10 pu)
    interruption_pu_threshold: float = 0.10
    pf_target: float = 0.95
    pf_critical: float = 0.85
    voltage_unbalance_warn_pct: float = 2.0
    current_unbalance_warn_pct: float = 5.0
    dc_offset_warn_a: float = 1.0
    dc_bus_warn_pct: float = 3.0          # +/- 3% around 725 V -> +/- 21.75 V
    dc_bus_crit_pct: float = 6.0


DEFAULT_PARAMS = SystemParameters()
DEFAULT_THRESHOLDS = PQThresholds()

# Published IEEE Access 2025 reference tables (verbatim from paper for side-by-side validation)
PAPER_BENCHMARKS = {
    "citation": (
        "K. M. Sanjeeva Kumar and S. Das, 'Enhanced Power Quality Control in Grid Tied "
        "PVG-UAPF Systems Using a Modified Second Order Generalized Integrator and Notch "
        "Filter,' IEEE Access, vol. 13, pp. 79430-79443, 2025."
    ),
    "doi": "10.1109/ACCESS.2025.3565152",
    "table2_harmonic_rejection_db": {
        "labels": ["DC (1 rad/s)", "3rd", "5th", "7th", "9th", "11th", "13th", "17th", "19th"],
        "g_ip": {
            "SOGI": [-47, -6, -11, -14, -16, -18, -19, -21, -22],
            "ESOGI": [-47, -6, -11, -14, -16, -18, -19, -21, -22],
            "MSOGI": [-116, -35, -44, -50, -55, -58, -61, -66, -68],
        },
        "g_qp": {
            "SOGI": [3, -16, -24, -31, -35, -38, -41, -46, -48],
            "ESOGI": [-54, -7, -11, -14, -16, -18, -19, -22, -23],
            "MSOGI": [-107, -19, -28, -33, -38, -42, -44, -49, -51],
        },
    },
    "table3_stability": [
        {"controller": "SOGI", "g_ip_gm": "inf", "g_ip_pm": "-180°", "g_ip_status": "Unstable", "g_qp_gm": "inf", "g_qp_pm": "90°", "g_qp_status": "Stable"},
        {"controller": "ESOGI", "g_ip_gm": "inf", "g_ip_pm": "-180°", "g_ip_status": "Unstable", "g_qp_gm": "2.15 dB", "g_qp_pm": "inf", "g_qp_status": "Stable"},
        {"controller": "PROPOSED (MSOGI)", "g_ip_gm": "inf", "g_ip_pm": "inf", "g_ip_status": "Fully stable", "g_qp_gm": "2.4 dB", "g_qp_pm": "inf", "g_qp_status": "Fully stable"},
    ],
    "table4_complexity": [
        {"controller": "SOGI-FLL", "add_sub": 5, "mul": 7, "div": 1, "integrators": 3, "cpu_us": 47.63},
        {"controller": "ESOGI-FLL", "add_sub": 6, "mul": 7, "div": 2, "integrators": 3, "cpu_us": 58.80},
        {"controller": "PROPOSED (MSOGI)", "add_sub": 9, "mul": 11, "div": 2, "integrators": 5, "cpu_us": 81.73},
    ],
    "table5_power_sharing": [
        {"time_s": "0.4 - 0.5", "irradiance_wm2": 1000, "p_load_kw": 21.0, "p_grid_kw": -19.5, "p_pvg_kw": 41.0},
        {"time_s": "0.5 - 0.7", "irradiance_wm2": 0, "p_load_kw": 21.0, "p_grid_kw": 21.5, "p_pvg_kw": 0.0},
        {"time_s": "0.7 - 0.8", "irradiance_wm2": 400, "p_load_kw": 21.0, "p_grid_kw": 5.0, "p_pvg_kw": 16.5},
    ],
    "table6_thd_comparison": [
        {"scenario": "IV-A Grid harmonic distortions", "metric": "Load voltage THD", "sogi": 5.10, "esogi": 3.73, "proposed": 2.04, "uncompensated": 41.95},
        {"scenario": "IV-A Grid harmonic distortions", "metric": "Grid current THD", "sogi": 6.05, "esogi": 4.73, "proposed": 1.85, "uncompensated": 32.13},
        {"scenario": "IV-B Asymmetrical sag", "metric": "Load voltage THD", "sogi": 2.44, "esogi": 2.29, "proposed": 1.63, "uncompensated": None},
        {"scenario": "IV-B Asymmetrical sag", "metric": "Grid current THD", "sogi": 3.67, "esogi": 3.56, "proposed": 2.34, "uncompensated": None},
        {"scenario": "IV-B Asymmetrical swell", "metric": "Load voltage THD", "sogi": 2.12, "esogi": 2.09, "proposed": 1.47, "uncompensated": None},
        {"scenario": "IV-B Asymmetrical swell", "metric": "Grid current THD", "sogi": 5.27, "esogi": 4.14, "proposed": 2.40, "uncompensated": None},
        {"scenario": "IV-C Variable irradiance", "metric": "Load voltage THD", "sogi": 2.94, "esogi": 2.51, "proposed": 1.58, "uncompensated": None},
        {"scenario": "IV-C Variable irradiance", "metric": "Grid current THD", "sogi": 3.88, "esogi": 3.48, "proposed": 1.72, "uncompensated": None},
        {"scenario": "IV-D Unbalanced load", "metric": "Load voltage THD", "sogi": 1.52, "esogi": 1.50, "proposed": 1.42, "uncompensated": None},
        {"scenario": "IV-D Unbalanced load", "metric": "Grid current THD", "sogi": 4.25, "esogi": 3.29, "proposed": 1.83, "uncompensated": None},
    ],
    "table7_dc_offset": [
        {"parameter": "DC offset amplitude", "sogi": "7.3 A", "esogi": "0.6 A", "proposed": "0.2 A"},
        {"parameter": "Convergence speed", "sogi": "30 ms", "esogi": "50 ms", "proposed": "20 ms"},
        {"parameter": "THD of i_gr", "sogi": "4.25%", "esogi": "3.29%", "proposed": "1.83%"},
    ],
    "table8_sensitivity": [
        {"m": 0.707, "k": 0.3535, "omega_n": 314, "thd_igr_pct": 1.94, "convergence_ms": 60},
        {"m": 1.414, "k": 0.3535, "omega_n": 314, "thd_igr_pct": 1.85, "convergence_ms": 55},
        {"m": 2.121, "k": 0.3535, "omega_n": 314, "thd_igr_pct": 1.84, "convergence_ms": 51},
        {"m": 1.414, "k": 0.707, "omega_n": 314, "thd_igr_pct": 1.83, "convergence_ms": 20},
        {"m": 1.414, "k": 1.414, "omega_n": 314, "thd_igr_pct": 1.82, "convergence_ms": 30},
        {"m": 1.414, "k": 0.707, "omega_n": 301, "thd_igr_pct": 2.02, "convergence_ms": 20},
    ],
    "method_notes": [
        "Eq. (5) in the published PDF contains a denominator typesetting typo (m*omega_n^2*s instead of m*omega_n*s). "
        "This engine uses the physically consistent denominator (s^2 + m*omega_n*s + omega_n^2)*(1 + tau*s), which "
        "preserves exact unity gain (0 dB) and -90 deg quadrature phase shift at omega_n.",
        "Eq. (10) in the published PDF writes v_gpb in the alpha positive-sequence term; this engine uses the exact "
        "Clarke symmetrical-component identity v_ga+ = 0.5*(v_gpa - v_gqb), v_gb+ = 0.5*(v_gqa + v_gpb).",
        "Table 2 in the paper reports MSOGI G_IP attenuation ~22 dB deeper than exact analytical Eq. (7) at k=0.707 "
        "(identical -40 dB/dec slope). Our Bode Analyzer displays the exact analytical transfer-function curves alongside "
        "the published Table 2 reference values for full transparency.",
    ],
}

SCENARIO_CATALOG = [
    {
        "id": "harmonics",
        "code": "IV-A",
        "title": "Grid Voltage Harmonics",
        "short": "Harmonics",
        "description": "Superimposes 3rd, 5th, 7th, and 11th harmonic distortion onto the 415 V grid voltage during the fault window while supplying a nonlinear diode-rectifier load at 1000 W/m^2.",
        "duration_s": 0.36,
        "fault_window_s": [0.14, 0.26],
        "default_irradiance": 1000.0,
    },
    {
        "id": "sag_swell",
        "code": "IV-B",
        "title": "Asymmetrical Voltage Sag & Swell",
        "short": "Sag / Swell",
        "description": "Applies a 40% asymmetrical voltage sag followed by a 40% asymmetrical voltage swell with phase unbalance across phases r, y, and b.",
        "duration_s": 0.42,
        "fault_window_s": [0.12, 0.34],
        "default_irradiance": 1000.0,
    },
    {
        "id": "irradiance",
        "code": "IV-C",
        "title": "Variable Solar Irradiance",
        "short": "Irradiance",
        "description": "Simulates cloudy sky transients: 1000 W/m^2 -> 0 W/m^2 (DSTATCOM night mode) -> 400 W/m^2, demonstrating bidirectional grid power flow and constant 725 V DC bus.",
        "duration_s": 0.44,
        "fault_window_s": [0.14, 0.32],
        "default_irradiance": 1000.0,
    },
    {
        "id": "unbalanced_load",
        "code": "IV-D",
        "title": "Unbalanced Load Condition",
        "short": "Unbalanced",
        "description": "Disconnects phase 'r' nonlinear load during the disturbance window; PAPF balances grid currents and holds unity power factor.",
        "duration_s": 0.40,
        "fault_window_s": [0.14, 0.28],
        "default_irradiance": 1000.0,
    },
    {
        "id": "dc_offset",
        "code": "IV-E",
        "title": "Unbalanced Load + 5A DC Offset",
        "short": "DC Offset",
        "description": "Adds a 5 A sensor DC offset on phase 'r' alongside unbalanced load switching to directly compare SOGI, ESOGI, and MSOGI offset rejection and convergence speed.",
        "duration_s": 0.40,
        "fault_window_s": [0.14, 0.28],
        "default_irradiance": 1000.0,
    },
    {
        "id": "normal",
        "code": "BASE",
        "title": "Normal Steady-State Grid",
        "short": "Normal",
        "description": "Clean sinusoidal 415 V, 50 Hz balanced grid supplying the nonlinear load at steady 1000 W/m^2 PV irradiance (healthy baseline operating condition).",
        "duration_s": 0.28,
        "fault_window_s": [0.0, 0.0],
        "default_irradiance": 1000.0,
    },
    {
        "id": "custom",
        "code": "LAB",
        "title": "Custom Disturbance Lab",
        "short": "Custom Lab",
        "description": "Combine arbitrary 3rd/5th/7th/11th voltage harmonics, sag/swell depth, phase unbalance, load disconnect, DC offset, irradiance, and filter tuning (m, k, omega_n).",
        "duration_s": 0.36,
        "fault_window_s": [0.12, 0.26],
        "default_irradiance": 1000.0,
    },
]
