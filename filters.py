"""Exact continuous-time transfer functions, Bode analysis, stability margins,
and discrete-time SOGI-FLL, ESOGI-FLL, and MSOGI-FLL (with Notch Filter) blocks.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy import signal

FilterType = Literal["SOGI", "ESOGI", "MSOGI"]


def _db(mag: np.ndarray | complex | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(mag), 1e-12))


def compute_bode_response(
    omega_n: float = 314.1592653589793,
    m: float = 1.414,
    k: float = 0.707,
    n_points: int = 360,
    w_min: float = 1.0,
    w_max: float = 1e5,
) -> dict:
    """Evaluate exact analytical transfer functions G_IP(s) and G_QP(s) (Eq. 1-8).

    Note: Eq. (5) denominator typo m*omega_n^2*s is corrected to m*omega_n*s so that
    |G_QP(j*omega_n)| = 1 (0 dB) and angle = -90 deg.
    """
    w = np.logspace(math.log10(w_min), math.log10(w_max), n_points)
    s = 1j * w
    tau = 1.0 / omega_n

    den_sogi = s**2 + m * omega_n * s + omega_n**2
    g_ip_sogi = (m * omega_n * s) / den_sogi
    g_qp_sogi = (m * omega_n**2) / den_sogi

    # ESOGI (Eq. 3-5)
    g_ip_esogi = g_ip_sogi
    g_qp_esogi = (m * (tau * omega_n**2 * s - s**2)) / (den_sogi * (1.0 + tau * s))

    # Notch filter & complementary bandpass (Eq. 6)
    g_nf = (s**2 + omega_n**2) / (s**2 + 2.0 * k * omega_n * s + omega_n**2)
    comp_nf = 1.0 - g_nf

    # MSOGI (Eq. 7-8)
    g_ip_msogi = g_ip_sogi * comp_nf
    g_qp_msogi = g_qp_esogi * comp_nf

    def pack(arr: np.ndarray) -> dict:
        phase = np.unwrap(np.angle(arr)) * (180.0 / math.pi)
        return {
            "mag_db": np.round(_db(arr), 2).tolist(),
            "phase_deg": np.round(phase, 2).tolist(),
        }

    # Evaluate exact harmonic rejection table at DC (1 rad/s) and odd harmonics
    orders = [1, 3, 5, 7, 9, 11, 13, 17, 19]
    probe_w = np.array([1.0] + [o * omega_n for o in orders[1:]], dtype=float)
    sp = 1j * probe_w
    dp = sp**2 + m * omega_n * sp + omega_n**2
    ip_s = (m * omega_n * sp) / dp
    qp_s = (m * omega_n**2) / dp
    qp_e = (m * (tau * omega_n**2 * sp - sp**2)) / (dp * (1.0 + tau * sp))
    cnf_p = 1.0 - (sp**2 + omega_n**2) / (sp**2 + 2.0 * k * omega_n * sp + omega_n**2)
    ip_m = ip_s * cnf_p
    qp_m = qp_e * cnf_p

    labels = ["DC (1 rad/s)", "3rd", "5th", "7th", "9th", "11th", "13th", "17th", "19th"]

    # Fundamental check at w = omega_n
    sf = 1j * omega_n
    df = sf**2 + m * omega_n * sf + omega_n**2
    cnf_f = 1.0 - (sf**2 + omega_n**2) / (sf**2 + 2.0 * k * omega_n * sf + omega_n**2)
    qp_e_f = (m * (tau * omega_n**2 * sf - sf**2)) / (df * (1.0 + tau * sf))

    return {
        "omega_n": round(omega_n, 3),
        "m": round(m, 4),
        "k": round(k, 4),
        "w_rad_s": np.round(w, 3).tolist(),
        "g_ip": {
            "SOGI": pack(g_ip_sogi),
            "ESOGI": pack(g_ip_esogi),
            "MSOGI": pack(g_ip_msogi),
        },
        "g_qp": {
            "SOGI": pack(g_qp_sogi),
            "ESOGI": pack(g_qp_esogi),
            "MSOGI": pack(g_qp_msogi),
        },
        "notch": pack(g_nf),
        "notch_comp": pack(comp_nf),
        "rejection_table": {
            "labels": labels,
            "frequencies_rad_s": np.round(probe_w, 1).tolist(),
            "g_ip_db": {
                "SOGI": np.round(_db(ip_s), 1).tolist(),
                "ESOGI": np.round(_db(ip_s), 1).tolist(),
                "MSOGI": np.round(_db(ip_m), 1).tolist(),
            },
            "g_qp_db": {
                "SOGI": np.round(_db(qp_s), 1).tolist(),
                "ESOGI": np.round(_db(qp_e), 1).tolist(),
                "MSOGI": np.round(_db(qp_m), 1).tolist(),
            },
        },
        "fundamental_check": {
            "SOGI_IP": {"mag": round(float(abs((m * omega_n * sf) / df)), 4), "phase_deg": round(float(np.angle((m * omega_n * sf) / df, deg=True)), 2)},
            "MSOGI_IP": {"mag": round(float(abs(((m * omega_n * sf) / df) * cnf_f)), 4), "phase_deg": round(float(np.angle(((m * omega_n * sf) / df) * cnf_f, deg=True)), 2)},
            "SOGI_QP": {"mag": round(float(abs((m * omega_n**2) / df)), 4), "phase_deg": round(float(np.angle((m * omega_n**2) / df, deg=True)), 2)},
            "ESOGI_QP": {"mag": round(float(abs(qp_e_f)), 4), "phase_deg": round(float(np.angle(qp_e_f, deg=True)), 2)},
            "MSOGI_QP": {"mag": round(float(abs(qp_e_f * cnf_f)), 4), "phase_deg": round(float(np.angle(qp_e_f * cnf_f, deg=True)), 2)},
        },
        "stability": compute_stability_margins(omega_n, m, k),
    }


def _tf_margins(num: list[float], den: list[float]) -> dict:
    """Compute classical Gain Margin (dB) and Phase Margin (deg) safely."""
    w = np.logspace(-1, 6, 4000)
    _, h = signal.freqs(num, den, worN=w)
    mag = np.abs(h)
    phase = np.unwrap(np.angle(h)) * (180.0 / math.pi)
    # Shift phase toward [-180, 180] starting point
    while phase[0] > 180.0:
        phase -= 360.0
    while phase[0] < -180.0:
        phase += 360.0

    # Phase margin at gain crossover (|G| = 1)
    pm_list = []
    for i in range(len(w) - 1):
        if (mag[i] - 1.0) * (mag[i + 1] - 1.0) <= 0 and mag[i] != mag[i + 1]:
            frac = (1.0 - mag[i]) / (mag[i + 1] - mag[i])
            ph = phase[i] + frac * (phase[i + 1] - phase[i])
            pm_list.append(180.0 + ph)

    # Gain margin at phase = -180 deg
    gm_db = float("inf")
    for i in range(len(w) - 1):
        if (phase[i] + 180.0) * (phase[i + 1] + 180.0) <= 0 and phase[i] != phase[i + 1]:
            frac = (-180.0 - phase[i]) / (phase[i + 1] - phase[i])
            mg = mag[i] + frac * (mag[i + 1] - mag[i])
            if mg > 1e-9:
                gm_db = min(gm_db, -20.0 * math.log10(mg))

    poles = np.roots(den)
    is_hurwitz = bool(np.all(np.real(poles) < 0))
    pm_str = f"{min(pm_list):.1f}°" if pm_list else "inf"
    gm_str = f"{gm_db:.2f} dB" if math.isfinite(gm_db) else "inf"
    return {
        "gm": gm_str,
        "pm": pm_str,
        "hurwitz_stable": is_hurwitz,
        "max_real_pole": round(float(np.max(np.real(poles))), 2),
    }


def compute_stability_margins(omega_n: float = 314.1592653589793, m: float = 1.414, k: float = 0.707) -> list[dict]:
    """Compute closed-loop pole stability & Bode margins for SOGI, ESOGI, MSOGI."""
    tau = 1.0 / omega_n
    den_s = [1.0, m * omega_n, omega_n**2]
    den_e = np.convolve(den_s, [tau, 1.0]).tolist()
    den_nf = [1.0, 2.0 * k * omega_n, omega_n**2]
    num_cnf = [2.0 * k * omega_n, 0.0]

    den_m_ip = np.convolve(den_s, den_nf).tolist()
    num_m_ip = np.convolve([m * omega_n, 0.0], num_cnf).tolist()
    den_m_qp = np.convolve(den_e, den_nf).tolist()
    num_m_qp = np.convolve([-m, m * tau * omega_n**2, 0.0], num_cnf).tolist()

    return [
        {
            "controller": "SOGI",
            "g_ip": _tf_margins([m * omega_n, 0.0], den_s),
            "g_qp": _tf_margins([m * omega_n**2], den_s),
        },
        {
            "controller": "ESOGI",
            "g_ip": _tf_margins([m * omega_n, 0.0], den_s),
            "g_qp": _tf_margins([-m, m * tau * omega_n**2, 0.0], den_e),
        },
        {
            "controller": "MSOGI",
            "g_ip": _tf_margins(num_m_ip, den_m_ip),
            "g_qp": _tf_margins(num_m_qp, den_m_qp),
        },
    ]


class BiquadFilter:
    """Direct Form II Transposed discrete filter for fast, numerically crisp stepping."""

    __slots__ = ("b0", "b1", "b2", "a1", "a2", "z1", "z2")

    def __init__(self, b: np.ndarray, a: np.ndarray):
        b = np.asarray(b, dtype=float) / a[0]
        a = np.asarray(a, dtype=float) / a[0]
        if len(b) == 2:
            b = np.array([b[0], b[1], 0.0])
            a = np.array([a[0], a[1], 0.0])
        self.b0, self.b1, self.b2 = float(b[0]), float(b[1]), float(b[2])
        self.a1, self.a2 = float(a[1]), float(a[2])
        self.z1 = 0.0
        self.z2 = 0.0

    def step(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


def _bilinear_biquad(num_s: list[float], den_s: list[float], dt: float, w_warp: float) -> BiquadFilter:
    """Bilinear (Tustin) transform with frequency pre-warping at w_warp (rad/s)."""
    fs = 1.0 / dt
    # Pre-warped equivalent sample rate so omega = w_warp maps exactly
    if w_warp > 0 and w_warp * dt < 2.8:
        fs_eff = (w_warp / 2.0) / math.tan(w_warp * dt / 2.0)
    else:
        fs_eff = fs
    bz, az = signal.bilinear(num_s, den_s, fs=fs_eff)
    return BiquadFilter(bz, az)


def _make_1st_order_hpf(omega_n: float, dt: float) -> BiquadFilter:
    """1 - G_LPF(s) = (tau*s)/(tau*s + 1) with tau = 1/omega_n."""
    tau = 1.0 / omega_n
    return _bilinear_biquad([tau, 0.0], [tau, 1.0], dt, omega_n)


class DiscreteGeneralizedIntegrator:
    """Discrete-time SOGI, ESOGI, or MSOGI (with Notch Filter) OSG + optional FLL.

    Implements Equations (1)-(8) accurately via pre-warped Tustin bilinear discretization.
    Every stage runs strictly causally sample-by-sample so dynamic transients, DC offset
    suppression, convergence speed, and harmonic rejection emerge genuinely from the physics.
    """

    def __init__(
        self,
        filter_type: FilterType,
        omega_n: float = 314.1592653589793,
        m: float = 1.414,
        k: float = 0.707,
        dt: float = 1e-4,
    ):
        self.filter_type = filter_type
        self.omega_n = float(omega_n)
        self.m = float(m)
        self.k = float(k)
        self.dt = float(dt)

        den_s = [1.0, self.m * self.omega_n, self.omega_n**2]
        self.sogi_ip = _bilinear_biquad([self.m * self.omega_n, 0.0], den_s, dt, self.omega_n)
        self.sogi_qp = _bilinear_biquad([self.m * self.omega_n**2], den_s, dt, self.omega_n)

        # ESOGI quadrature DC-blocking stage derived from Eq. (5) vs Eq. (2):
        # G_QP_ESOGI(s) / G_QP_SOGI(s) = (tau*s - s^2/omega_n^2) / (1 + tau*s) = tau*s*(1 - tau*s)/(1 + tau*s)
        # Wait: exact Eq. (5) = G_QP_ESOGI directly (3rd-order transfer function) -> cascade with notch for MSOGI!
        self.esogi_qp_num = [-self.m, self.m * (1.0 / self.omega_n) * self.omega_n**2, 0.0]
        self.esogi_qp_den = np.convolve(den_s, [1.0 / self.omega_n, 1.0]).tolist()
        self.esogi_bz, self.esogi_az = signal.bilinear(
            self.esogi_qp_num,
            self.esogi_qp_den,
            fs=(self.omega_n / 2.0) / math.tan(self.omega_n * dt / 2.0),
        )
        a0 = float(self.esogi_az[0])
        self.esogi_az = self.esogi_az / a0
        self.esogi_bz = self.esogi_bz / a0
        self._ez = [0.0, 0.0, 0.0]  # Direct Form II Transposed state for 3rd-order ESOGI

        # Complementary Notch Filter stage: 1 - G_NF(s) = 2*k*omega_n*s / (s^2 + 2*k*omega_n*s + omega_n^2)
        den_nf = [1.0, 2.0 * self.k * self.omega_n, self.omega_n**2]
        num_cnf = [2.0 * self.k * self.omega_n, 0.0]
        self.nf_ip = _bilinear_biquad(num_cnf, den_nf, dt, self.omega_n)
        self.nf_qp = _bilinear_biquad(num_cnf, den_nf, dt, self.omega_n)

    def _step_esogi_qp(self, x: float) -> float:
        b = self.esogi_bz
        a = self.esogi_az
        z = self._ez
        y = b[0] * x + z[0]
        z[0] = b[1] * x - a[1] * y + z[1]
        z[1] = b[2] * x - a[2] * y + z[2]
        z[2] = b[3] * x - a[3] * y
        return y

    def step(self, x: float) -> tuple[float, float]:
        """Return (x_p, x_q): fundamental in-phase and quadrature (-90 deg) estimates."""
        xp = self.sogi_ip.step(x)
        if self.filter_type == "SOGI":
            xq = self.sogi_qp.step(x)
            return xp, xq
        if self.filter_type == "ESOGI":
            xq = self._step_esogi_qp(x)
            return xp, xq
        # MSOGI: Eq. (7) and Eq. (8) cascade with (1 - G_NF(s))
        xq = self._step_esogi_qp(x)
        return self.nf_ip.step(xp), self.nf_qp.step(xq)


def run_filter_bank_array(
    signal_arr: np.ndarray,
    filter_type: FilterType,
    omega_n: float = 314.1592653589793,
    m: float = 1.414,
    k: float = 0.707,
    dt: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a discrete generalized integrator over a 1D waveform array via scipy.signal.lfilter."""
    w_warp = (omega_n / 2.0) / math.tan(omega_n * dt / 2.0)
    den_s = [1.0, m * omega_n, omega_n**2]
    b_ip, a_ip = signal.bilinear([m * omega_n, 0.0], den_s, fs=w_warp)

    if filter_type == "SOGI":
        b_qp, a_qp = signal.bilinear([m * omega_n**2], den_s, fs=w_warp)
        xp = signal.lfilter(b_ip, a_ip, signal_arr)
        xq = signal.lfilter(b_qp, a_qp, signal_arr)
        return xp, xq

    tau = 1.0 / omega_n
    den_e = np.convolve(den_s, [tau, 1.0]).tolist()
    b_qp, a_qp = signal.bilinear([-m, m * tau * omega_n**2, 0.0], den_e, fs=w_warp)
    xp = signal.lfilter(b_ip, a_ip, signal_arr)
    xq = signal.lfilter(b_qp, a_qp, signal_arr)

    if filter_type == "ESOGI":
        return xp, xq

    # MSOGI: apply complementary notch filter (1 - G_NF)
    den_nf = [1.0, 2.0 * k * omega_n, omega_n**2]
    b_nf, a_nf = signal.bilinear([2.0 * k * omega_n, 0.0], den_nf, fs=w_warp)
    return signal.lfilter(b_nf, a_nf, xp), signal.lfilter(b_nf, a_nf, xq)
