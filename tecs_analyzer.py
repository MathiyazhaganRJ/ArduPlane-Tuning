"""TECS Log Analyzer & Parameter Tuner for ArduPlane DataFlash (.bin) logs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FlightLogData:
    tecs_t: np.ndarray
    h: np.ndarray
    hdem: np.ndarray
    dh: np.ndarray
    dhdem: np.ndarray
    sp: np.ndarray
    spdem: np.ndarray
    th: np.ndarray
    ph: np.ndarray
    att_t: np.ndarray
    pitch: np.ndarray
    des_pitch: np.ndarray
    roll: np.ndarray
    arsp_t: np.ndarray
    airspeed: np.ndarray
    arsp_healthy: np.ndarray
    mode_t: np.ndarray = field(default_factory=lambda: np.empty(0))
    mode_nums: np.ndarray = field(default_factory=lambda: np.empty(0))
    params: Dict[str, float] = field(default_factory=dict)
    flight_id: Optional[np.ndarray] = None
    flight_boundaries: List[Tuple[float, str]] = field(default_factory=list)
    merge_warnings: List[str] = field(default_factory=list)
    per_log_params: List[Tuple[str, Dict[str, float]]] = field(default_factory=list)


@dataclass
class ParamRecommendation:
    name: str
    status: str  # "OK", "Adjust", "Check", "No Data"
    current: Optional[float]
    recommended: Optional[float]
    confidence: str
    reason: str
    apply: bool = True
    log_diff: str = "-"


@dataclass
class AnalysisReport:
    log_path: str
    duration_s: float
    tecs_samples: int
    quality_warnings: List[str]
    metrics: Dict[str, float]
    recommendations: List[ParamRecommendation]
    data: FlightLogData


def load_bin_log(path: str) -> FlightLogData:
    """Parse PARM, TECS, ATT, ARSP, and MODE messages from an ArduPilot .bin log."""
    from pymavlink import mavutil

    mlog = mavutil.mavlink_connection(path)

    params: Dict[str, float] = {}
    tecs_rows: List[Tuple[float, float, float, float, float, float, float, float, float]] = []
    att_rows: List[Tuple[float, float, float, float]] = []
    arsp_rows: List[Tuple[float, float, float]] = []
    mode_rows: List[Tuple[float, float]] = []

    while True:
        msg = mlog.recv_match(type=["PARM", "TECS", "ATT", "ARSP", "MODE"], blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "PARM":
            params[str(msg.Name)] = float(msg.Value)
        elif mtype == "TECS":
            tecs_rows.append((
                float(msg.TimeUS),
                float(msg.h),
                float(msg.hdem),
                float(msg.dh),
                float(msg.dhdem),
                float(msg.sp),
                float(msg.spdem),
                float(msg.th),
                float(msg.ph),
            ))
        elif mtype == "ATT":
            att_rows.append((
                float(msg.TimeUS),
                float(msg.Pitch),
                float(msg.DesPitch),
                float(msg.Roll),
            ))
        elif mtype == "ARSP":
            healthy = float(getattr(msg, "Healthy", 1.0))
            arsp_rows.append((
                float(msg.TimeUS),
                float(msg.Airspeed),
                healthy,
            ))
        elif mtype == "MODE":
            mode_num = float(getattr(msg, "ModeNum", getattr(msg, "Mode", -1)))
            mode_rows.append((float(msg.TimeUS), mode_num))

    if not tecs_rows:
        raise ValueError("No TECS messages found in this log. Ensure LOG_BITMASK includes TECS.")

    t_arr = np.asarray(tecs_rows, dtype=np.float64)
    a_arr = np.asarray(att_rows, dtype=np.float64) if att_rows else np.empty((0, 4))
    s_arr = np.asarray(arsp_rows, dtype=np.float64) if arsp_rows else np.empty((0, 3))
    m_arr = np.asarray(mode_rows, dtype=np.float64) if mode_rows else np.empty((0, 2))

    t0 = t_arr[0, 0]
    for arr in (a_arr, s_arr, m_arr):
        if arr.size > 0:
            t0 = min(t0, arr[0, 0])

    return FlightLogData(
        tecs_t=(t_arr[:, 0] - t0) * 1e-6,
        h=t_arr[:, 1],
        hdem=t_arr[:, 2],
        dh=t_arr[:, 3],
        dhdem=t_arr[:, 4],
        sp=t_arr[:, 5],
        spdem=t_arr[:, 6],
        th=t_arr[:, 7],
        ph=t_arr[:, 8],
        att_t=(a_arr[:, 0] - t0) * 1e-6 if a_arr.size > 0 else np.empty(0),
        pitch=a_arr[:, 1] if a_arr.size > 0 else np.empty(0),
        des_pitch=a_arr[:, 2] if a_arr.size > 0 else np.empty(0),
        roll=a_arr[:, 3] if a_arr.size > 0 else np.empty(0),
        arsp_t=(s_arr[:, 0] - t0) * 1e-6 if s_arr.size > 0 else np.empty(0),
        airspeed=s_arr[:, 1] if s_arr.size > 0 else np.empty(0),
        arsp_healthy=s_arr[:, 2] if s_arr.size > 0 else np.empty(0),
        mode_t=(m_arr[:, 0] - t0) * 1e-6 if m_arr.size > 0 else np.empty(0),
        mode_nums=m_arr[:, 1] if m_arr.size > 0 else np.empty(0),
        params=params,
    )


def _zero_crossing_hz(t: np.ndarray, signal: np.ndarray) -> float:
    if t.size < 10 or (t[-1] - t[0]) <= 0:
        return 0.0
    centered = signal - np.mean(signal)
    crossings = np.sum(np.diff(np.signbit(centered)))
    return float(crossings) / (2.0 * float(t[-1] - t[0]))


def _normalize_throttle(th: np.ndarray) -> np.ndarray:
    """TECS.th may be logged as 0..1 or 0..100 depending on firmware version."""
    if th.size == 0:
        return th
    if np.nanmax(th) <= 1.5:
        return th * 100.0
    return th


def _land_mask(data: FlightLogData) -> np.ndarray:
    """Identify LAND mode samples (ArduPlane ModeNum 14 = LAND)."""
    if data.mode_t.size > 0 and data.mode_nums.size > 0:
        idx = np.searchsorted(data.mode_t, data.tecs_t, side="right") - 1
        idx = np.clip(idx, 0, data.mode_nums.size - 1)
        return data.mode_nums[idx] == 14.0
    return np.zeros_like(data.tecs_t, dtype=bool)


def merge_flight_logs(logs: List[Tuple[str, FlightLogData]]) -> FlightLogData:
    """Safely merge multiple FlightLogData objects with sequential time offsets and boundary tracking."""
    if not logs:
        raise ValueError("No logs provided.")
    if len(logs) == 1:
        name, d = logs[0]
        flight_id=np.zeros_like(d.tecs_t, dtype=np.int32)
        d.flight_boundaries = [(0.0, Path(name).name)]
        d.per_log_params = [(Path(name).name, dict(d.params))]
        return d

    checked_keys = (
        "THR_CRUISE", "AIRSPEED_CRUISE", "TECS_CLMB_MAX", "TECS_SINK_MAX",
        "TECS_TIME_CONST", "TECS_PTCH_DAMP", "TECS_THR_DAMP", "TECS_SPDWEIGHT",
    )
    drift_keys: List[str] = []
    base_params = logs[0][1].params
    for _, d in logs[1:]:
        for k in checked_keys:
            if k in base_params and k in d.params and abs(base_params[k] - d.params[k]) > 1e-4:
                if k not in drift_keys:
                    drift_keys.append(k)

    merge_warnings: List[str] = []
    if drift_keys:
        merge_warnings.append(
            "Parameters changed between logs (" + ", ".join(drift_keys) + "); using latest log as Current."
        )

    t_offset = 0.0
    boundaries: List[Tuple[float, str]] = []

    tecs_t_l, h_l, hdem_l, dh_l, dhdem_l, sp_l, spdem_l, th_l, ph_l, fid_l = ([] for _ in range(10))
    att_t_l, pitch_l, des_pitch_l, roll_l = ([] for _ in range(4))
    arsp_t_l, airspeed_l, arsp_h_l = ([] for _ in range(3))
    mode_t_l, mode_n_l = [], []

    for idx, (name, d) in enumerate(logs):
        boundaries.append((t_offset, Path(name).name))
        dur = float(d.tecs_t[-1] - d.tecs_t[0]) if d.tecs_t.size > 1 else 0.0

        tecs_t_l.append(d.tecs_t + t_offset)
        h_l.append(d.h)
        hdem_l.append(d.hdem)
        dh_l.append(d.dh)
        dhdem_l.append(d.dhdem)
        sp_l.append(d.sp)
        spdem_l.append(d.spdem)
        th_l.append(d.th)
        ph_l.append(d.ph)
        fid_l.append(np.full(d.tecs_t.shape, idx, dtype=np.int32))

        if d.att_t.size > 0:
            att_t_l.append(d.att_t + t_offset)
            pitch_l.append(d.pitch)
            des_pitch_l.append(d.des_pitch)
            roll_l.append(d.roll)

        if d.arsp_t.size > 0:
            arsp_t_l.append(d.arsp_t + t_offset)
            airspeed_l.append(d.airspeed)
            arsp_h_l.append(d.arsp_healthy)

        if d.mode_t.size > 0:
            mode_t_l.append(d.mode_t + t_offset)
            mode_n_l.append(d.mode_nums)

        t_offset += dur + 2.0  # 2s gap between flights

    return FlightLogData(
        tecs_t=np.concatenate(tecs_t_l),
        h=np.concatenate(h_l),
        hdem=np.concatenate(hdem_l),
        dh=np.concatenate(dh_l),
        dhdem=np.concatenate(dhdem_l),
        sp=np.concatenate(sp_l),
        spdem=np.concatenate(spdem_l),
        th=np.concatenate(th_l),
        ph=np.concatenate(ph_l),
        att_t=np.concatenate(att_t_l) if att_t_l else np.empty(0),
        pitch=np.concatenate(pitch_l) if pitch_l else np.empty(0),
        des_pitch=np.concatenate(des_pitch_l) if des_pitch_l else np.empty(0),
        roll=np.concatenate(roll_l) if roll_l else np.empty(0),
        arsp_t=np.concatenate(arsp_t_l) if arsp_t_l else np.empty(0),
        airspeed=np.concatenate(airspeed_l) if airspeed_l else np.empty(0),
        arsp_healthy=np.concatenate(arsp_h_l) if arsp_h_l else np.empty(0),
        mode_t=np.concatenate(mode_t_l) if mode_t_l else np.empty(0),
        mode_nums=np.concatenate(mode_n_l) if mode_n_l else np.empty(0),
        params=dict(logs[-1][1].params),
        flight_id=np.concatenate(fid_l),
        flight_boundaries=boundaries,
        merge_warnings=merge_warnings,
        per_log_params=[(Path(name).name, dict(d.params)) for name, d in logs],
    )


def _ranges_mask(t: np.ndarray, ranges: List[Tuple[float, float]]) -> np.ndarray:
    m = np.zeros(t.shape, dtype=bool)
    for t0, t1 in ranges:
        m |= (t >= t0) & (t <= t1)
    return m


def analyze_tecs(
    data: FlightLogData,
    log_path: str = "",
    segment_overrides: Optional[Dict[str, List[Tuple[float, float]]]] = None,
) -> AnalysisReport:
    """Verify all 22 TECS_* parameters and 6 companion AIRSPEED_*/THR_* parameters."""
    if data.tecs_t.size < 10:
        raise ValueError("Insufficient TECS samples (< 10) for analysis.")

    seg_ov = segment_overrides or {}

    warnings: List[str] = list(data.merge_warnings)
    recs: List[ParamRecommendation] = []
    p = data.params

    th_pct = _normalize_throttle(data.th)
    if data.flight_id is not None and len(data.flight_boundaries) > 1:
        duration_s = float(sum(
            data.tecs_t[data.flight_id == fid][-1] - data.tecs_t[data.flight_id == fid][0]
            for fid in np.unique(data.flight_id)
            if np.sum(data.flight_id == fid) > 1
        ))
    else:
        duration_s = float(data.tecs_t[-1] - data.tecs_t[0])

    # Align ATT and ARSP onto TECS timestamps
    if data.att_t.size > 2:
        roll_i = np.interp(data.tecs_t, data.att_t, data.roll)
        pitch_i = np.interp(data.tecs_t, data.att_t, data.pitch)
        des_pitch_i = np.interp(data.tecs_t, data.att_t, data.des_pitch)
        pitch_rms = float(np.sqrt(np.mean((des_pitch_i - pitch_i) ** 2)))
        if pitch_rms > 4.0:
            warnings.append(
                f"Inner pitch tracking RMS is high ({pitch_rms:.1f} deg). Tune pitch PIDs / Autotune before TECS."
            )
    else:
        roll_i = np.zeros_like(data.tecs_t)
        pitch_i = data.ph.copy()
        pitch_rms = float("nan")
        warnings.append("ATT messages missing; roll/pitch gating disabled.")

    if data.arsp_t.size > 2:
        arsp_h_i = np.interp(data.tecs_t, data.arsp_t, data.arsp_healthy)
        healthy_frac = float(np.mean(arsp_h_i > 0.5))
        if healthy_frac < 0.9:
            warnings.append(
                f"Airspeed sensor reported unhealthy for {(1.0 - healthy_frac) * 100:.0f}% of the flight."
            )
    else:
        healthy_frac = 0.0
        warnings.append("ARSP messages missing; verify airspeed sensor is enabled.")

    # Core tracking errors
    h_err = data.h - data.hdem
    dh_err = data.dh - data.dhdem
    sp_err = data.sp - data.spdem

    h_rms = float(np.sqrt(np.mean(h_err ** 2)))
    dh_rms = float(np.sqrt(np.mean(dh_err ** 2)))
    sp_rms = float(np.sqrt(np.mean(sp_err ** 2)))
    h_bias = float(np.mean(h_err))
    sp_bias = float(np.mean(sp_err))

    # Read current parameters
    air_cruise = p.get("AIRSPEED_CRUISE", p.get("TRIM_ARSPD_CM", 1500.0) / 100.0 if "TRIM_ARSPD_CM" in p else 15.0)
    air_min = p.get("AIRSPEED_MIN", p.get("ARSPD_FBW_MIN", 10.0))
    air_max = p.get("AIRSPEED_MAX", p.get("ARSPD_FBW_MAX", 25.0))
    thr_max = p.get("THR_MAX", 100.0)
    thr_min = p.get("THR_MIN", 0.0)
    cur_thr_cruise = p.get("THR_CRUISE", p.get("TRIM_THROTTLE"))

    cur_clmb_max = p.get("TECS_CLMB_MAX")
    cur_sink_min = p.get("TECS_SINK_MIN")
    cur_sink_max = p.get("TECS_SINK_MAX")
    cur_pitch_max = p.get("TECS_PITCH_MAX", 0.0)
    cur_pitch_min = p.get("TECS_PITCH_MIN", 0.0)
    cur_vert_acc = p.get("TECS_VERT_ACC", 7.0)

    cur_time_const = p.get("TECS_TIME_CONST", 5.0)
    cur_thr_damp = p.get("TECS_THR_DAMP", 0.5)
    cur_ptch_damp = p.get("TECS_PTCH_DAMP", 0.0)
    cur_integ = p.get("TECS_INTEG_GAIN", 0.1)
    cur_spdwgt = p.get("TECS_SPDWEIGHT", 1.0)
    cur_rll2thr = p.get("TECS_RLL2THR", 10.0)

    cur_hgt_omega = p.get("TECS_HGT_OMEGA", 3.0)
    cur_spd_omega = p.get("TECS_SPD_OMEGA", 2.0)
    cur_hdem_tc = p.get("TECS_HDEM_TCONST", 3.0)
    cur_options = p.get("TECS_OPTIONS", 0.0)

    cur_land_arspd = p.get("TECS_LAND_ARSPD", -1.0)
    cur_land_thr = p.get("TECS_LAND_THR", -1.0)
    cur_land_spdwgt = p.get("TECS_LAND_SPDWGT", -1.0)
    cur_land_sink = p.get("TECS_LAND_SINK", 0.25)
    cur_land_tconst = p.get("TECS_LAND_TCONST", 2.0)
    cur_land_damp = p.get("TECS_LAND_DAMP", 0.5)

    # =========================================================================
    # 1. COMPANION PARAMETERS (THR_*, AIRSPEED_*)
    # =========================================================================
    if seg_ov.get("cruise"):
        cruise_mask = _ranges_mask(data.tecs_t, seg_ov["cruise"])
        cruise_src = f"manual ({len(seg_ov['cruise'])} seg)"
    else:
        cruise_mask = (
            (np.abs(roll_i) < 10.0)
            & (np.abs(data.dh) < 0.5)
            & (np.abs(data.sp - air_cruise) < 2.5)
            & (th_pct > thr_min + 2.0)
        )
        cruise_src = "auto"
    if np.sum(cruise_mask) >= 5:
        meas_thr = round(float(np.median(th_pct[cruise_mask])), 1)
        diff = abs(meas_thr - cur_thr_cruise) if cur_thr_cruise is not None else 99.0
        status = "Adjust" if diff >= 2.0 else "OK"
        recs.append(ParamRecommendation(
            name="THR_CRUISE",
            status=status,
            current=cur_thr_cruise,
            recommended=meas_thr,
            confidence="High",
            reason=f"Median throttle ({cruise_src}, {int(np.sum(cruise_mask))} samples) = {meas_thr:.1f}%.",
            apply=(status == "Adjust"),
        ))
    else:
        recs.append(ParamRecommendation(
            name="THR_CRUISE", status="No Data", current=cur_thr_cruise, recommended=cur_thr_cruise,
            confidence="Low", reason="Not enough steady level-cruise samples.", apply=False,
        ))

    obs_thr_min = float(np.min(th_pct))
    obs_thr_max = float(np.max(th_pct))
    sat_frac = float(np.mean(th_pct >= thr_max - 1.0)) * 100.0
    recs.append(ParamRecommendation(
        name="THR_MAX",
        status="Check" if sat_frac > 25.0 else "OK",
        current=p.get("THR_MAX"),
        recommended=p.get("THR_MAX"),
        confidence="High",
        reason=f"Observed max={obs_thr_max:.0f}%, saturated at THR_MAX for {sat_frac:.1f}% of flight.",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="THR_MIN",
        status="OK",
        current=p.get("THR_MIN"),
        recommended=p.get("THR_MIN"),
        confidence="High",
        reason=f"Observed min throttle={obs_thr_min:.0f}%.",
        apply=False,
    ))

    obs_sp_min = float(np.min(data.sp))
    obs_sp_max = float(np.max(data.sp))
    recs.append(ParamRecommendation(
        name="AIRSPEED_CRUISE",
        status="OK",
        current=p.get("AIRSPEED_CRUISE", air_cruise),
        recommended=round(float(np.median(data.sp[cruise_mask])), 1) if np.sum(cruise_mask) >= 15 else air_cruise,
        confidence="High",
        reason=f"Median cruise airspeed={float(np.median(data.sp[cruise_mask])):.1f} m/s." if np.sum(cruise_mask) >= 15 else "No steady cruise segment.",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="AIRSPEED_MIN",
        status="Check" if obs_sp_min < air_min else "OK",
        current=p.get("AIRSPEED_MIN", air_min),
        recommended=p.get("AIRSPEED_MIN", air_min),
        confidence="High",
        reason=f"Min observed airspeed={obs_sp_min:.1f} m/s (limit {air_min:.1f} m/s).",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="AIRSPEED_MAX",
        status="Check" if obs_sp_max > air_max else "OK",
        current=p.get("AIRSPEED_MAX", air_max),
        recommended=p.get("AIRSPEED_MAX", air_max),
        confidence="High",
        reason=f"Max observed airspeed={obs_sp_max:.1f} m/s (limit {air_max:.1f} m/s).",
        apply=False,
    ))

    # =========================================================================
    # 2. AIRFRAME PERFORMANCE LIMITS
    # =========================================================================
    if seg_ov.get("climb"):
        climb_mask = _ranges_mask(data.tecs_t, seg_ov["climb"]) & (data.dh > 0.1)
        climb_src = f"manual ({len(seg_ov['climb'])} seg)"
    else:
        climb_mask = (th_pct >= thr_max - 5.0) & (data.sp >= air_min) & (data.dh > 0.5)
        climb_src = "auto"
    if np.sum(climb_mask) >= 5:
        raw_climb = float(np.percentile(data.dh[climb_mask], 90))
        safe_climb = round(max(1.0, min(15.0, raw_climb * 0.85)), 2)
        status = "Adjust" if cur_clmb_max is None or abs(safe_climb - cur_clmb_max) >= 0.4 else "OK"
        recs.append(ParamRecommendation(
            name="TECS_CLMB_MAX", status=status, current=cur_clmb_max, recommended=safe_climb,
            confidence="High", reason=f"85% of 90th-pct climb ({raw_climb:.2f} m/s, {climb_src}).",
            apply=(status == "Adjust"),
        ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_CLMB_MAX", status="No Data", current=cur_clmb_max, recommended=cur_clmb_max,
            confidence="Low", reason="No sustained full-throttle climb in log.", apply=False,
        ))

    if seg_ov.get("sink"):
        idle_mask = _ranges_mask(data.tecs_t, seg_ov["sink"]) & (data.dh < -0.1)
        sink_src = f"manual ({len(seg_ov['sink'])} seg)"
    else:
        idle_mask = (th_pct <= thr_min + 5.0) & (data.dh < -0.3)
        sink_src = "auto"
    if np.sum(idle_mask) >= 5:
        sink_rates = -data.dh[idle_mask]
        sink_max = round(max(1.0, min(12.0, float(np.percentile(sink_rates, 90)))), 2)
        status_max = "Adjust" if cur_sink_max is None or abs(sink_max - cur_sink_max) >= 0.4 else "OK"
        recs.append(ParamRecommendation(
            name="TECS_SINK_MAX", status=status_max, current=cur_sink_max, recommended=sink_max,
            confidence="High", reason=f"90th-pct sink rate ({sink_src}, {int(np.sum(idle_mask))} samples).",
            apply=(status_max == "Adjust"),
        ))

        smooth_idle = idle_mask & (np.abs(roll_i) < 10.0)
        if np.sum(smooth_idle) >= 10:
            sink_min = round(max(0.5, min(sink_max * 0.8, float(np.percentile(-data.dh[smooth_idle], 15)))), 2)
            status_min = "Adjust" if cur_sink_min is None or abs(sink_min - cur_sink_min) >= 0.3 else "OK"
            recs.append(ParamRecommendation(
                name="TECS_SINK_MIN", status=status_min, current=cur_sink_min, recommended=sink_min,
                confidence="Medium", reason="15th-pct sink rate during level-wing idle glides.",
                apply=(status_min == "Adjust"),
            ))
        else:
            recs.append(ParamRecommendation(
                name="TECS_SINK_MIN", status="No Data", current=cur_sink_min, recommended=cur_sink_min,
                confidence="Low", reason="No level-wing idle glide segment.", apply=False,
            ))
    else:
        for nm in ("TECS_SINK_MAX", "TECS_SINK_MIN"):
            recs.append(ParamRecommendation(
                name=nm, status="No Data", current=p.get(nm), recommended=p.get(nm),
                confidence="Low", reason="No idle-throttle descent in log.", apply=False,
            ))

    eff_pmax = cur_pitch_max if cur_pitch_max > 0 else p.get("PTCH_LIM_MAX_DEG", 20.0)
    eff_pmin = cur_pitch_min if cur_pitch_min < 0 else p.get("PTCH_LIM_MIN_DEG", -20.0)
    obs_ph_max = float(np.max(data.ph))
    obs_ph_min = float(np.min(data.ph))
    recs.append(ParamRecommendation(
        name="TECS_PITCH_MAX",
        status="Check" if obs_ph_max >= eff_pmax - 1.0 else "OK",
        current=cur_pitch_max, recommended=cur_pitch_max, confidence="High",
        reason=f"Max demanded pitch={obs_ph_max:.1f} deg (effective limit {eff_pmax:.1f} deg).",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="TECS_PITCH_MIN",
        status="Check" if obs_ph_min <= eff_pmin + 1.0 else "OK",
        current=cur_pitch_min, recommended=cur_pitch_min, confidence="High",
        reason=f"Min demanded pitch={obs_ph_min:.1f} deg (effective limit {eff_pmin:.1f} deg).",
        apply=False,
    ))

    dt = np.diff(data.tecs_t)
    same_flight = (
        (data.flight_id[1:] == data.flight_id[:-1])
        if data.flight_id is not None
        else np.ones_like(dt, dtype=bool)
    )
    valid_dt = (dt > 0.01) & same_flight
    if np.any(valid_dt):
        ddh = np.abs(np.diff(data.dh)[valid_dt] / dt[valid_dt])
        obs_vacc = float(np.percentile(ddh, 98))
        vacc_status = "Check" if obs_vacc > cur_vert_acc else "OK"
    else:
        obs_vacc = 0.0
        vacc_status = "No Data"
    recs.append(ParamRecommendation(
        name="TECS_VERT_ACC", status=vacc_status, current=cur_vert_acc, recommended=cur_vert_acc,
        confidence="Medium", reason=f"98th-pct vertical accel={obs_vacc:.2f} m/s^2 (limit {cur_vert_acc:.1f}).",
        apply=False,
    ))

    # =========================================================================
    # 3. CORE LOOP TIMING, GAINS & DAMPING
    # =========================================================================
    steady_dem = (np.abs(roll_i) < 12.0) & (np.abs(data.dhdem) < 0.8)
    ph_std = float(np.std(data.ph[steady_dem])) if np.sum(steady_dem) >= 20 else float(np.std(data.ph))
    ph_hz = _zero_crossing_hz(data.tecs_t[steady_dem], data.ph[steady_dem]) if np.sum(steady_dem) >= 20 else 0.0
    th_std = float(np.std(th_pct[steady_dem])) if np.sum(steady_dem) >= 20 else float(np.std(th_pct))

    # TECS_TIME_CONST
    if h_rms > 6.0 and sp_rms > 2.5 and ph_std <= 3.0:
        new_tc = round(max(3.0, cur_time_const - 0.5), 1)
        recs.append(ParamRecommendation(
            name="TECS_TIME_CONST", status="Adjust", current=cur_time_const, recommended=new_tc,
            confidence="Medium", reason=f"Sluggish tracking (alt_RMS={h_rms:.1f}m, spd_RMS={sp_rms:.1f}m/s); speed up TECS.",
            apply=True,
        ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_TIME_CONST", status="OK", current=cur_time_const, recommended=cur_time_const,
            confidence="Medium", reason=f"Tracking alt_RMS={h_rms:.2f}m, spd_RMS={sp_rms:.2f}m/s.",
            apply=False,
        ))

    # TECS_THR_DAMP
    if th_std > 8.0:
        new_td = round(min(0.8, cur_thr_damp + 0.1), 2)
        recs.append(ParamRecommendation(
            name="TECS_THR_DAMP", status="Adjust", current=cur_thr_damp, recommended=new_td,
            confidence="Medium", reason=f"Throttle hunting in steady flight (std={th_std:.1f}%); add damping.",
            apply=True,
        ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_THR_DAMP", status="OK", current=cur_thr_damp, recommended=cur_thr_damp,
            confidence="Medium", reason=f"Steady-flight throttle std={th_std:.1f}% (stable).",
            apply=False,
        ))

    # TECS_PTCH_DAMP
    if ph_std > 3.0 and 0.15 <= ph_hz <= 1.2:
        new_pd = round(min(0.8, cur_ptch_damp + 0.15), 2)
        recs.append(ParamRecommendation(
            name="TECS_PTCH_DAMP", status="Adjust", current=cur_ptch_damp, recommended=new_pd,
            confidence="Medium", reason=f"Pitch oscillation detected (std={ph_std:.1f} deg @ {ph_hz:.2f} Hz).",
            apply=True,
        ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_PTCH_DAMP", status="OK", current=cur_ptch_damp, recommended=cur_ptch_damp,
            confidence="Medium", reason=f"Steady-flight pitch demand std={ph_std:.1f} deg (stable).",
            apply=False,
        ))

    # TECS_INTEG_GAIN
    if (abs(h_bias) > 3.0 or abs(sp_bias) > 1.5) and ph_std <= 3.0:
        new_ig = round(min(0.5, cur_integ + 0.05), 2)
        recs.append(ParamRecommendation(
            name="TECS_INTEG_GAIN", status="Adjust", current=cur_integ, recommended=new_ig,
            confidence="Low", reason=f"Steady-state bias (alt={h_bias:+.1f}m, spd={sp_bias:+.1f}m/s).",
            apply=True,
        ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_INTEG_GAIN", status="OK", current=cur_integ, recommended=cur_integ,
            confidence="Medium", reason=f"Mean bias alt={h_bias:+.2f}m, spd={sp_bias:+.2f}m/s (within tolerance).",
            apply=False,
        ))

    # TECS_SPDWEIGHT
    climb_dem = data.dhdem > 1.0
    if np.sum(climb_dem) >= 15:
        climb_sp_err = float(np.mean(sp_err[climb_dem]))
        if climb_sp_err < -1.5:
            new_sw = round(min(2.0, cur_spdwgt + 0.3), 2)
            recs.append(ParamRecommendation(
                name="TECS_SPDWEIGHT", status="Adjust", current=cur_spdwgt, recommended=new_sw,
                confidence="Medium", reason=f"Airspeed sags {-climb_sp_err:.1f} m/s in climbs; bias pitch to speed.",
                apply=True,
            ))
        else:
            recs.append(ParamRecommendation(
                name="TECS_SPDWEIGHT", status="OK", current=cur_spdwgt, recommended=cur_spdwgt,
                confidence="Medium", reason=f"Climb airspeed error={climb_sp_err:+.2f} m/s (healthy).",
                apply=False,
            ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_SPDWEIGHT", status="No Data", current=cur_spdwgt, recommended=cur_spdwgt,
            confidence="Low", reason="No sustained climb demand in log.", apply=False,
        ))

    # TECS_RLL2THR
    if seg_ov.get("turn"):
        turn_mask = _ranges_mask(data.tecs_t, seg_ov["turn"])
    else:
        turn_mask = np.abs(roll_i) > 20.0
    if np.sum(turn_mask) >= 5:
        turn_sp_err = float(np.mean(sp_err[turn_mask]))
        if turn_sp_err < -1.5:
            new_r2t = round(min(30.0, cur_rll2thr + 3.0), 1)
            recs.append(ParamRecommendation(
                name="TECS_RLL2THR", status="Adjust", current=cur_rll2thr, recommended=new_r2t,
                confidence="Medium", reason=f"Airspeed drops {-turn_sp_err:.1f} m/s in turns (>20 deg bank).",
                apply=True,
            ))
        else:
            recs.append(ParamRecommendation(
                name="TECS_RLL2THR", status="OK", current=cur_rll2thr, recommended=cur_rll2thr,
                confidence="Medium", reason=f"Turn airspeed error={turn_sp_err:+.2f} m/s across {int(np.sum(turn_mask))} samples.",
                apply=False,
            ))
    else:
        recs.append(ParamRecommendation(
            name="TECS_RLL2THR", status="No Data", current=cur_rll2thr, recommended=cur_rll2thr,
            confidence="Low", reason="No banked turns (>20 deg) in log.", apply=False,
        ))

    # =========================================================================
    # 4. FILTERS & OPTIONS
    # =========================================================================
    recs.append(ParamRecommendation(
        name="TECS_HGT_OMEGA",
        status="OK" if 1.0 <= cur_hgt_omega <= 5.0 else "Check",
        current=cur_hgt_omega, recommended=cur_hgt_omega, confidence="Medium",
        reason=f"Height filter omega={cur_hgt_omega:.2f} rad/s (typical 2.0-4.0).",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="TECS_SPD_OMEGA",
        status="OK" if 0.5 <= cur_spd_omega <= 4.0 else "Check",
        current=cur_spd_omega, recommended=cur_spd_omega, confidence="Medium",
        reason=f"Airspeed filter omega={cur_spd_omega:.2f} rad/s (typical 1.0-3.0).",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="TECS_HDEM_TCONST",
        status="OK" if 1.0 <= cur_hdem_tc <= 6.0 else "Check",
        current=cur_hdem_tc, recommended=cur_hdem_tc, confidence="Medium",
        reason=f"Height demand smoothing={cur_hdem_tc:.2f} s.",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="TECS_OPTIONS",
        status="OK",
        current=cur_options, recommended=cur_options, confidence="High",
        reason=f"Bitmask={int(cur_options)} (Bit 1 = descent speedup {'ON' if int(cur_options) & 1 else 'OFF'}).",
        apply=False,
    ))

    # =========================================================================
    # 5. LANDING-SPECIFIC PARAMETERS
    # =========================================================================
    if seg_ov.get("land"):
        lmask = _ranges_mask(data.tecs_t, seg_ov["land"])
    else:
        lmask = _land_mask(data)
    if np.sum(lmask) >= 5:
        land_sp_err = float(np.mean(sp_err[lmask]))
        land_dh_med = float(np.median(-data.dh[lmask]))
        land_thr_med = float(np.median(th_pct[lmask]))
        land_dh_std = float(np.std(data.dh[lmask]))

        recs.append(ParamRecommendation(
            name="TECS_LAND_ARSPD",
            status="Check" if abs(land_sp_err) > 2.0 else "OK",
            current=cur_land_arspd, recommended=cur_land_arspd, confidence="Medium",
            reason=f"LAND airspeed error={land_sp_err:+.2f} m/s across {int(np.sum(lmask))} samples.",
            apply=False,
        ))
        recs.append(ParamRecommendation(
            name="TECS_LAND_THR",
            status="OK",
            current=cur_land_thr, recommended=cur_land_thr, confidence="Medium",
            reason=f"Observed median throttle in LAND={land_thr_med:.1f}%.",
            apply=False,
        ))
        recs.append(ParamRecommendation(
            name="TECS_LAND_SPDWGT",
            status="OK",
            current=cur_land_spdwgt, recommended=cur_land_spdwgt, confidence="Medium",
            reason=f"LAND speed tracking error={land_sp_err:+.2f} m/s.",
            apply=False,
        ))
        recs.append(ParamRecommendation(
            name="TECS_LAND_SINK",
            status="OK",
            current=cur_land_sink, recommended=cur_land_sink, confidence="Medium",
            reason=f"Median sink in LAND={land_dh_med:.2f} m/s.",
            apply=False,
        ))
        recs.append(ParamRecommendation(
            name="TECS_LAND_TCONST",
            status="OK",
            current=cur_land_tconst, recommended=cur_land_tconst, confidence="Medium",
            reason=f"Landing sink-rate std={land_dh_std:.2f} m/s.",
            apply=False,
        ))
        recs.append(ParamRecommendation(
            name="TECS_LAND_DAMP",
            status="Check" if land_dh_std > 1.0 else "OK",
            current=cur_land_damp, recommended=cur_land_damp, confidence="Medium",
            reason=f"Landing sink-rate std={land_dh_std:.2f} m/s.",
            apply=False,
        ))
    else:
        for nm in (
            "TECS_LAND_ARSPD",
            "TECS_LAND_THR",
            "TECS_LAND_SPDWGT",
            "TECS_LAND_SINK",
            "TECS_LAND_TCONST",
            "TECS_LAND_DAMP",
        ):
            recs.append(ParamRecommendation(
                name=nm, status="No Data", current=p.get(nm), recommended=p.get(nm),
                confidence="Low", reason="No LAND mode segment found in log.", apply=False,
            ))

    metrics = {
        "duration_s": duration_s,
        "pitch_rms_deg": pitch_rms,
        "h_rms_m": h_rms,
        "dh_rms_ms": dh_rms,
        "sp_rms_ms": sp_rms,
        "h_bias_m": h_bias,
        "sp_bias_ms": sp_bias,
        "ph_std_deg": ph_std,
        "th_std_pct": th_std,
    }

    # Populate per-log PARM value differences when multiple logs are loaded
    if len(data.per_log_params) > 1:
        for r in recs:
            vals = [lp.get(r.name) for _, lp in data.per_log_params]
            present = [v for v in vals if v is not None]
            if not present:
                r.log_diff = "Not in logs"
            elif max(present) - min(present) < 1e-4 and len(present) == len(vals):
                r.log_diff = f"Same ({present[0]:.2f})"
            else:
                parts = [
                    f"F{i + 1}:{v:.2f}" if v is not None else f"F{i + 1}:N/A"
                    for i, v in enumerate(vals)
                ]
                delta = f" (d={max(present) - min(present):.2f})" if len(present) >= 2 else ""
                r.log_diff = " | ".join(parts) + delta

    return AnalysisReport(
        log_path=log_path,
        duration_s=duration_s,
        tecs_samples=int(data.tecs_t.size),
        quality_warnings=warnings,
        metrics=metrics,
        recommendations=recs,
        data=data,
    )


def export_param_file(recommendations: List[ParamRecommendation], output_path: str) -> int:
    """Write selected recommendations to a Mission Planner .param file."""
    lines = ["# Generated by TECS Log Tuner"]
    count = 0
    for rec in recommendations:
        if rec.apply and rec.recommended is not None:
            lines.append(f"{rec.name},{rec.recommended}")
            count += 1
    Path(output_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count


def format_report(report: AnalysisReport) -> str:
    """Format a human-readable CLI summary."""
    out = [
        f"Log: {report.log_path or '<in-memory>'}",
        f"Duration: {report.duration_s:.1f}s | TECS samples: {report.tecs_samples}",
        (
            f"Metrics: alt_RMS={report.metrics['h_rms_m']:.2f}m, "
            f"spd_RMS={report.metrics['sp_rms_ms']:.2f}m/s, "
            f"pitch_RMS={report.metrics['pitch_rms_deg']:.2f}deg"
        ),
    ]
    if report.quality_warnings:
        out.append("\nWarnings:")
        for w in report.quality_warnings:
            out.append(f"  - {w}")

    out.append("\nParameter Audit:")
    for r in report.recommendations:
        cur = f"{r.current:.2f}" if r.current is not None else "N/A"
        rec = f"{r.recommended:.2f}" if r.recommended is not None else "N/A"
        out.append(f"  {r.name:<18} [{r.status:<7}] {cur:>7} -> {rec:<7} ({r.confidence}) {r.reason}")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all TECS parameters from an ArduPlane .bin log.")
    parser.add_argument("logfile", help="Path to ArduPilot .bin DataFlash log")
    parser.add_argument("--out", help="Optional output .param file path")
    args = parser.parse_args()

    data = load_bin_log(args.logfile)
    report = analyze_tecs(data, args.logfile)
    print(format_report(report))

    if args.out:
        n = export_param_file(report.recommendations, args.out)
        print(f"\nExported {n} parameters to {args.out}")


if __name__ == "__main__":
    main()
