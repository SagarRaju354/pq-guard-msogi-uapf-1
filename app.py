"""FastAPI server for the Enhanced Power Quality Control (MSOGI-FLL + Notch Filter)
& Smart Monitoring Interactive Web Application.

Run locally with:
    python app.py
or:
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.filters import compute_bode_response
from simulation.parameters import (
    DEFAULT_PARAMS,
    DEFAULT_THRESHOLDS,
    PAPER_BENCHMARKS,
    SCENARIO_CATALOG,
)
from simulation.pq_monitor import analyze_power_quality
from simulation.uapf_engine import SimulationConfig, run_simulation

WEB_DIR = ROOT / "web"
RESULTS_DIR = ROOT / "results"

app = FastAPI(
    title="PVG-UAPF MSOGI-FLL Smart Power Quality Studio",
    version="1.0.0",
    description="Interactive free/open-source simulation & smart monitoring system implementing MSOGI-FLL + Notch Filter for PVG-UAPF.",
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


class SimulateRequest(BaseModel):
    scenario: Literal[
        "harmonics", "sag_swell", "irradiance", "unbalanced_load", "dc_offset", "normal", "custom"
    ] = "harmonics"
    filter_type: Literal["SOGI", "ESOGI", "MSOGI"] = "MSOGI"
    compensation_enabled: bool = True
    m: float = Field(default=1.414, ge=0.2, le=4.0)
    k: float = Field(default=0.707, ge=0.05, le=3.0)
    omega_n: float = Field(default=314.159, ge=250.0, le=380.0)
    irradiance_wm2: float = Field(default=1000.0, ge=0.0, le=1200.0)
    h3_pct: float = Field(default=22.0, ge=0.0, le=50.0)
    h5_pct: float = Field(default=26.0, ge=0.0, le=50.0)
    h7_pct: float = Field(default=18.0, ge=0.0, le=40.0)
    h11_pct: float = Field(default=12.0, ge=0.0, le=30.0)
    sag_depth_pct: float = Field(default=40.0, ge=0.0, le=85.0)
    swell_height_pct: float = Field(default=40.0, ge=0.0, le=70.0)
    dc_offset_a: float = Field(default=0.0, ge=-20.0, le=20.0)
    unbalanced_load: bool = False
    load_pf_lag_deg: float = Field(default=26.0, ge=0.0, le=55.0)
    include_switching_ripple: bool = True


def _to_cfg(req: SimulateRequest) -> SimulationConfig:
    return SimulationConfig(
        scenario=req.scenario,
        filter_type=req.filter_type,
        compensation_enabled=req.compensation_enabled,
        m=req.m,
        k=req.k,
        omega_n=req.omega_n,
        irradiance_wm2=req.irradiance_wm2,
        h3_pct=req.h3_pct,
        h5_pct=req.h5_pct,
        h7_pct=req.h7_pct,
        h11_pct=req.h11_pct,
        sag_depth_pct=req.sag_depth_pct,
        swell_height_pct=req.swell_height_pct,
        dc_offset_a=req.dc_offset_a,
        unbalanced_load=req.unbalanced_load,
        load_pf_lag_deg=req.load_pf_lag_deg,
        include_switching_ripple=req.include_switching_ripple,
    )


def _pack_waveforms(sim: dict, max_points: int = 1050) -> dict:
    n = len(sim["t"])
    stride = max(1, n // max_points)
    sl = slice(None, None, stride)

    def r1(key: str) -> list[float]:
        return np.round(sim[key][sl], 2).tolist()

    return {
        "t_ms": np.round(sim["t"][sl] * 1000.0, 2).tolist(),
        "duration_ms": round(sim["duration_s"] * 1000.0, 1),
        "fault_window_ms": [round(sim["fault_window_s"][0] * 1000.0, 1), round(sim["fault_window_s"][1] * 1000.0, 1)],
        "secondary_window_ms": [round(sim["secondary_window_s"][0] * 1000.0, 1), round(sim["secondary_window_s"][1] * 1000.0, 1)],
        "v_gr": r1("v_gr"), "v_gy": r1("v_gy"), "v_gb": r1("v_gb"),
        "v_norm_r": r1("v_norm_r"),
        "v_cr": r1("v_cr"), "v_cy": r1("v_cy"), "v_cb": r1("v_cb"),
        "v_lr": r1("v_lr"), "v_ly": r1("v_ly"), "v_lb": r1("v_lb"),
        "i_lr": r1("i_lr"), "i_ly": r1("i_ly"), "i_lb": r1("i_lb"),
        "i_cr": r1("i_cr"), "i_cy": r1("i_cy"), "i_cb": r1("i_cb"),
        "i_gr": r1("i_gr"), "i_gy": r1("i_gy"), "i_gb": r1("i_gb"),
        "u_pr": np.round(sim["u_pr"][sl], 3).tolist(),
        "v_dc": r1("v_dc"),
        "i_pvg": r1("i_pvg"),
        "irradiance": np.round(sim["irradiance"][sl], 0).tolist(),
        "p_load_kw": r1("p_load_true_kw"),
        "p_grid_kw": r1("p_grid_kw"),
        "p_pvg_kw": r1("p_pvg_kw"),
        "i_fpr": r1("i_fpr"),
        "i_fqr": r1("i_fqr"),
        "iqr_est": r1("iqr_est"),
        "iqr_ref": r1("iqr_ref"),
    }


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "engine": "NumPy/SciPy PVG-UAPF MSOGI-FLL", "version": "1.0.0"}


@app.get("/api/meta")
def get_meta() -> dict:
    return {
        "system_parameters": DEFAULT_PARAMS.to_dict(),
        "thresholds": {
            "thd_voltage_limit_pct": DEFAULT_THRESHOLDS.thd_voltage_limit_pct,
            "thd_voltage_warn_pct": DEFAULT_THRESHOLDS.thd_voltage_warn_pct,
            "thd_current_limit_pct": DEFAULT_THRESHOLDS.thd_current_limit_pct,
            "sag_pu_threshold": DEFAULT_THRESHOLDS.sag_pu_threshold,
            "swell_pu_threshold": DEFAULT_THRESHOLDS.swell_pu_threshold,
            "pf_target": DEFAULT_THRESHOLDS.pf_target,
            "voltage_unbalance_warn_pct": DEFAULT_THRESHOLDS.voltage_unbalance_warn_pct,
            "current_unbalance_warn_pct": DEFAULT_THRESHOLDS.current_unbalance_warn_pct,
            "dc_offset_warn_a": DEFAULT_THRESHOLDS.dc_offset_warn_a,
        },
        "scenarios": SCENARIO_CATALOG,
        "paper_benchmarks": PAPER_BENCHMARKS,
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> JSONResponse:
    sim = run_simulation(_to_cfg(req))
    pq = analyze_power_quality(sim)
    return JSONResponse({
        "config": sim["config"],
        "waveforms": _pack_waveforms(sim),
        "monitoring": pq,
    })


@app.post("/api/compare-filters")
def compare_filters(req: SimulateRequest) -> JSONResponse:
    base_cfg = _to_cfg(req)
    results = []
    iqr_curves = {}
    t_ms: list[float] = []
    iqr_ref: list[float] = []

    for flt in ("SOGI", "ESOGI", "MSOGI"):
        cfg = SimulationConfig(**{**base_cfg.__dict__, "filter_type": flt, "compensation_enabled": True})
        sim = run_simulation(cfg)
        pq = analyze_power_quality(sim)
        stride = max(1, len(sim["t"]) // 600)
        if not t_ms:
            t_ms = np.round(sim["t"][::stride] * 1000.0, 2).tolist()
            iqr_ref = np.round(sim["iqr_ref"][::stride], 2).tolist()
        iqr_curves[flt] = np.round(sim["iqr_est"][::stride], 2).tolist()
        k = pq["kpis"]
        results.append({
            "filter": flt,
            "v_thd_before_pct": k["v_thd_before_pct"],
            "v_thd_after_pct": k["v_thd_after_pct"],
            "i_thd_before_pct": k["i_thd_before_pct"],
            "i_thd_after_pct": k["i_thd_after_pct"],
            "pf_compensated": k["pf_compensated"],
            "dpf_compensated": k["dpf_compensated"],
            "v_dc_min": k["v_dc_min"],
            "v_dc_max": k["v_dc_max"],
            "dc_offset_residual_a": k["dc_offset_residual_a"],
            "convergence_ms": k["convergence_ms"],
            "health_score": pq["operating_status"]["health_score"],
            "state": pq["operating_status"]["state"],
            "ieee519_pass": pq["operating_status"]["ieee519_voltage_pass"] and pq["operating_status"]["ieee519_current_pass"],
        })

    # Also include uncompensated bypass baseline
    cfg_b = SimulationConfig(**{**base_cfg.__dict__, "filter_type": "MSOGI", "compensation_enabled": False})
    sim_b = run_simulation(cfg_b)
    pq_b = analyze_power_quality(sim_b)
    kb = pq_b["kpis"]
    results.append({
        "filter": "BYPASS",
        "v_thd_before_pct": kb["v_thd_before_pct"],
        "v_thd_after_pct": kb["v_thd_after_pct"],
        "i_thd_before_pct": kb["i_thd_before_pct"],
        "i_thd_after_pct": kb["i_thd_after_pct"],
        "pf_compensated": kb["pf_compensated"],
        "dpf_compensated": kb["dpf_compensated"],
        "v_dc_min": kb["v_dc_min"],
        "v_dc_max": kb["v_dc_max"],
        "dc_offset_residual_a": kb["dc_offset_residual_a"],
        "convergence_ms": kb["convergence_ms"],
        "health_score": pq_b["operating_status"]["health_score"],
        "state": pq_b["operating_status"]["state"],
        "ieee519_pass": False,
    })

    return JSONResponse({
        "scenario": req.scenario,
        "comparison": results,
        "iqr_overlay": {
            "t_ms": t_ms,
            "ref": iqr_ref,
            "curves": iqr_curves,
        },
        "paper_table6": PAPER_BENCHMARKS["table6_thd_comparison"],
        "paper_table7": PAPER_BENCHMARKS["table7_dc_offset"],
    })


@app.get("/api/bode")
def get_bode(
    omega_n: float = Query(default=314.159, ge=250.0, le=380.0),
    m: float = Query(default=1.414, ge=0.2, le=4.0),
    k: float = Query(default=0.707, ge=0.05, le=3.0),
) -> JSONResponse:
    data = compute_bode_response(omega_n=omega_n, m=m, k=k)
    data["paper_table2"] = PAPER_BENCHMARKS["table2_harmonic_rejection_db"]
    data["paper_table3"] = PAPER_BENCHMARKS["table3_stability"]
    data["paper_table4"] = PAPER_BENCHMARKS["table4_complexity"]
    data["method_notes"] = PAPER_BENCHMARKS["method_notes"]
    return JSONResponse(data)


@app.post("/api/sensitivity")
def sensitivity_sweep() -> JSONResponse:
    cases = [
        (0.707, 0.3535, 314.0),
        (1.414, 0.3535, 314.0),
        (2.121, 0.3535, 314.0),
        (1.414, 0.707, 314.0),
        (1.414, 1.414, 314.0),
        (1.414, 0.707, 301.0),
    ]
    rows = []
    for m_v, k_v, w_v in cases:
        sim = run_simulation(SimulationConfig(scenario="dc_offset", filter_type="MSOGI", m=m_v, k=k_v, omega_n=w_v))
        pq = analyze_power_quality(sim)
        rows.append({
            "m": m_v,
            "k": k_v,
            "omega_n": w_v,
            "i_thd_after_pct": pq["kpis"]["i_thd_after_pct"],
            "v_thd_after_pct": pq["kpis"]["v_thd_after_pct"],
            "dc_offset_residual_a": pq["kpis"]["dc_offset_residual_a"],
            "convergence_ms": pq["kpis"]["convergence_ms"],
        })
    return JSONResponse({
        "computed": rows,
        "paper_table8": PAPER_BENCHMARKS["table8_sensitivity"],
    })


@app.post("/api/export/csv")
def export_csv(req: SimulateRequest) -> StreamingResponse:
    sim = run_simulation(_to_cfg(req))
    pq = analyze_power_quality(sim)
    tr = pq["trends"]
    buf = io.StringIO()
    cols = [
        "t_ms", "vg_pu_r", "vg_pu_y", "vg_pu_b", "vl_pu_avg",
        "v_thd_before", "v_thd_after", "i_thd_before", "i_thd_after",
        "pf_uncomp", "pf_grid", "v_unb_grid", "v_unb_load",
        "i_unb_load", "i_unb_grid", "v_dc", "irradiance",
        "p_pvg_kw", "p_load_kw", "p_grid_kw",
    ]
    writer = csv.writer(buf)
    writer.writerow(cols)
    for i in range(len(tr["t_ms"])):
        writer.writerow([tr[c][i] for c in cols])
    buf.seek(0)
    fname = f"pq_monitor_{req.scenario}_{req.filter_type}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/export/json")
def export_json(req: SimulateRequest) -> Response:
    sim = run_simulation(_to_cfg(req))
    pq = analyze_power_quality(sim)
    payload = {
        "config": sim["config"],
        "monitoring": pq,
    }
    fname = f"pq_report_{req.scenario}_{req.filter_type}.json"
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting Smart Power Quality Control Studio at http://{host}:{port} ...")
    uvicorn.run("app:app", host=host, port=port, reload=False)
