"""Shared data structures, .bin log loader, and stage-gate models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from tecs_analyzer import ParamRecommendation


@dataclass
class FullLogBundle:
    """All telemetry streams needed across Stages 1-4, aligned to seconds from log start."""

    log_names: List[str]
    params: Dict[str, float]
    per_log_params: List[Tuple[str, Dict[str, float]]]
    merge_warnings: List[str]

    # Full-flight timeline (BARO)
    baro_t: np.ndarray
    baro_alt: np.ndarray
    baro_crt: np.ndarray
    # Mode timeline
    mode_t: np.ndarray
    mode_nums: np.ndarray

    # Stage 1: Vibration
    vibe_t: np.ndarray
    vibe_x: np.ndarray
    vibe_y: np.ndarray
    vibe_z: np.ndarray
    vibe_clip: np.ndarray

    # Stage 2: Attitude & Rate PIDs
    att_t: np.ndarray
    roll: np.ndarray
    des_roll: np.ndarray
    pitch: np.ndarray
    des_pitch: np.ndarray
    pidr_t: np.ndarray
    pidr_tar: np.ndarray
    pidr_act: np.ndarray
    pidr_p: np.ndarray
    pidr_d: np.ndarray
    pidr_ff: np.ndarray
    pidr_dmod: np.ndarray
    pidp_t: np.ndarray
    pidp_tar: np.ndarray
    pidp_act: np.ndarray
    pidp_p: np.ndarray
    pidp_i: np.ndarray
    pidp_d: np.ndarray
    pidp_ff: np.ndarray
    pidp_dmod: np.ndarray
    rcou_t: np.ndarray
    rcou_c: np.ndarray  # shape (N, 4): C1..C4

    # Stage 3: L1 Nav & TECS
    ntun_t: np.ndarray
    xtrack: np.ndarray
    tecs_t: np.ndarray
    h: np.ndarray
    hdem: np.ndarray
    dh: np.ndarray
    dhdem: np.ndarray
    sp: np.ndarray
    spdem: np.ndarray
    th: np.ndarray
    ph: np.ndarray
    arsp_t: np.ndarray
    airspeed: np.ndarray
    arsp_healthy: np.ndarray
    tecs_fid: np.ndarray
    tecs_boundaries: List[Tuple[float, str]]

    # Stage 4: VTOL Hover & Transition
    ctun_t: np.ndarray
    ctun_tho: np.ndarray
    rate_t: np.ndarray
    rate_r: np.ndarray
    rate_rdes: np.ndarray
    rate_p: np.ndarray
    rate_pdes: np.ndarray
    log_ranges: List[Tuple[float, float, str]] = field(default_factory=list)


def airborne_mask(bundle: FullLogBundle, ts: np.ndarray) -> np.ndarray:
    """Return boolean mask for samples where the aircraft is airborne (airspeed >= 0.7 * AIRSPEED_MIN)."""
    if ts.size == 0 or bundle.arsp_t.size < 2:
        return np.ones(ts.shape, dtype=bool)
    air_min = bundle.params.get("AIRSPEED_MIN", 10.0)
    sp_i = np.interp(ts, bundle.arsp_t, bundle.airspeed)
    return sp_i >= (0.7 * air_min)


def mode_mask(bundle: FullLogBundle, ts: np.ndarray, allowed_modes: set[int]) -> np.ndarray:
    """Return boolean mask for samples matching any ArduPlane ModeNum in allowed_modes."""
    if ts.size == 0 or bundle.mode_t.size == 0 or bundle.mode_nums.size == 0:
        return np.ones(ts.shape, dtype=bool)
    idx = np.clip(np.searchsorted(bundle.mode_t, ts, side="right") - 1, 0, bundle.mode_nums.size - 1)
    return np.isin(bundle.mode_nums[idx].astype(int), list(allowed_modes))


def populate_log_diffs(
    recs: List[ParamRecommendation],
    per_log_params: List[Tuple[str, Dict[str, float]]],
) -> None:
    """Populate log_diff across all loaded logs for any list of ParamRecommendation."""
    if len(per_log_params) <= 1:
        return
    for r in recs:
        vals = [lp.get(r.name) for _, lp in per_log_params]
        present = [v for v in vals if v is not None]
        if not present:
            r.log_diff = "Not in logs"
        elif max(present) - min(present) < 1e-4 and len(present) == len(vals):
            r.log_diff = f"Same ({present[0]:.3g})"
        else:
            parts = [
                f"F{i + 1}:{v:.3g}" if v is not None else f"F{i + 1}:N/A"
                for i, v in enumerate(vals)
            ]
            delta = f" (d={max(present) - min(present):.3g})" if len(present) >= 2 else ""
            r.log_diff = " | ".join(parts) + delta


@dataclass
class StageResult:
    stage_id: str
    title: str
    gate_status: str  # "PASS", "WARN", "FAIL", "NO_DATA"
    headline: str
    next_action: str
    recommendations: List[ParamRecommendation] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


def _arr(rows: List[Tuple[float, ...]], cols: int) -> np.ndarray:
    if not rows:
        return np.empty((0, cols), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def load_full_bundle(paths: List[str]) -> FullLogBundle:
    """Single-pass parse of one or more .bin DataFlash logs for all tuning stages."""
    from pymavlink import mavutil

    if not paths:
        raise ValueError("No log files provided.")

    per_log_params: List[Tuple[str, Dict[str, float]]] = []
    log_names: List[str] = []

    # Accumulators
    baro_l, mode_l, vibe_l, att_l, pidr_l, pidp_l, rcou_l = [], [], [], [], [], [], []
    ntun_l, tecs_l, arsp_l, ctun_l, rate_l = [], [], [], [], []
    tecs_fid_l: List[np.ndarray] = []
    boundaries: List[Tuple[float, str]] = []
    log_ranges: List[Tuple[float, float, str]] = []

    t_offset = 0.0
    wanted = ["PARM", "BARO", "MODE", "VIBE", "ATT", "PIDR", "PIDP", "RCOU", "NTUN", "TECS", "ARSP", "CTUN", "RATE"]

    for f_idx, path in enumerate(paths):
        mlog = mavutil.mavlink_connection(path)
        fname = Path(path).name
        log_names.append(fname)

        params: Dict[str, float] = {}
        r_baro, r_mode, r_vibe, r_att, r_pidr, r_pidp, r_rcou = [], [], [], [], [], [], []
        r_ntun, r_tecs, r_arsp, r_ctun, r_rate = [], [], [], [], []

        while True:
            msg = mlog.recv_match(type=wanted, blocking=False)
            if msg is None:
                break
            mt = msg.get_type()
            if mt == "PARM":
                params[str(msg.Name)] = float(msg.Value)
            elif mt == "BARO":
                if int(getattr(msg, "I", 0)) == 0:
                    r_baro.append((float(msg.TimeUS), float(msg.Alt), float(getattr(msg, "CRt", 0.0))))
            elif mt == "MODE":
                r_mode.append((float(msg.TimeUS), float(getattr(msg, "ModeNum", getattr(msg, "Mode", -1)))))
            elif mt == "VIBE":
                if int(getattr(msg, "IMU", 0)) == 0:
                    r_vibe.append((
                        float(msg.TimeUS),
                        float(msg.VibeX),
                        float(msg.VibeY),
                        float(msg.VibeZ),
                        float(getattr(msg, "Clip", 0.0)),
                    ))
            elif mt == "ATT":
                r_att.append((
                    float(msg.TimeUS),
                    float(msg.Roll),
                    float(msg.DesRoll),
                    float(msg.Pitch),
                    float(msg.DesPitch),
                ))
            elif mt == "PIDR":
                r_pidr.append((
                    float(msg.TimeUS),
                    float(msg.Tar),
                    float(msg.Act),
                    float(msg.P),
                    float(msg.D),
                    float(getattr(msg, "FF", 0.0)),
                    float(getattr(msg, "Dmod", 1.0)),
                ))
            elif mt == "PIDP":
                r_pidp.append((
                    float(msg.TimeUS),
                    float(msg.Tar),
                    float(msg.Act),
                    float(msg.P),
                    float(getattr(msg, "I", 0.0)),
                    float(msg.D),
                    float(getattr(msg, "FF", 0.0)),
                    float(getattr(msg, "Dmod", 1.0)),
                ))
            elif mt == "RCOU":
                r_rcou.append((
                    float(msg.TimeUS),
                    float(getattr(msg, "C1", 1500.0)),
                    float(getattr(msg, "C2", 1500.0)),
                    float(getattr(msg, "C3", 1500.0)),
                    float(getattr(msg, "C4", 1500.0)),
                ))
            elif mt == "NTUN":
                r_ntun.append((float(msg.TimeUS), float(getattr(msg, "XT", getattr(msg, "Xtrack", 0.0)))))
            elif mt == "TECS":
                r_tecs.append((
                    float(msg.TimeUS), float(msg.h), float(msg.hdem),
                    float(msg.dh), float(msg.dhdem), float(msg.sp),
                    float(msg.spdem), float(msg.th), float(np.degrees(msg.ph)),
                ))
            elif mt == "ARSP":
                r_arsp.append((
                    float(msg.TimeUS), float(msg.Airspeed), float(getattr(msg, "H", getattr(msg, "Healthy", 1.0)))
                ))
            elif mt == "CTUN":
                r_ctun.append((float(msg.TimeUS), float(getattr(msg, "ThO", 0.0))))
            elif mt == "RATE":
                r_rate.append((
                    float(msg.TimeUS),
                    float(getattr(msg, "R", 0.0)),
                    float(getattr(msg, "RDes", 0.0)),
                    float(getattr(msg, "P", 0.0)),
                    float(getattr(msg, "PDes", 0.0)),
                ))

        per_log_params.append((fname, params))
        all_nonempty = [x[0][0] for x in (r_baro, r_mode, r_vibe, r_att, r_pidr, r_pidp, r_rcou, r_ntun, r_tecs, r_arsp, r_ctun, r_rate) if x]
        if not all_nonempty:
            raise ValueError(f"Log '{fname}' contains no flight telemetry messages.")
        t0 = min(all_nonempty)
        max_dur = 0.0

        def shift(rows: List[Tuple[float, ...]], cols: int) -> np.ndarray:
            nonlocal max_dur
            a = _arr(rows, cols)
            if a.size > 0:
                a[:, 0] = (a[:, 0] - t0) * 1e-6 + t_offset
                max_dur = max(max_dur, float(a[-1, 0] - t_offset))
            return a

        boundaries.append((t_offset, fname))
        baro_l.append(shift(r_baro, 3))
        mode_l.append(shift(r_mode, 2))
        vibe_l.append(shift(r_vibe, 5))
        att_l.append(shift(r_att, 5))
        pidr_l.append(shift(r_pidr, 7))
        pidp_l.append(shift(r_pidp, 8))
        rcou_l.append(shift(r_rcou, 5))
        ntun_l.append(shift(r_ntun, 2))
        tecs_a = shift(r_tecs, 9)
        tecs_l.append(tecs_a)
        tecs_fid_l.append(np.full(tecs_a.shape[0], f_idx, dtype=np.int32))
        arsp_l.append(shift(r_arsp, 3))
        ctun_l.append(shift(r_ctun, 2))
        rate_l.append(shift(r_rate, 5))

        log_ranges.append((t_offset, t_offset + max_dur, fname))
        t_offset += max_dur + 2.0

    # Parameter drift warning
    merge_warnings: List[str] = []
    if len(per_log_params) > 1:
        base_p = per_log_params[0][1]
        drift = []
        for k in ("THR_CRUISE", "TECS_CLMB_MAX", "TECS_SINK_MAX", "Q_M_THST_HOVER", "RLL_RATE_P", "PTCH_RATE_P"):
            vals = [lp.get(k) for _, lp in per_log_params if k in lp]
            if len(vals) > 1 and max(vals) - min(vals) > 1e-4:
                drift.append(k)
        if drift:
            merge_warnings.append("Parameters changed between logs: " + ", ".join(drift))

    def cat(lst: List[np.ndarray], cols: int) -> np.ndarray:
        non_empty = [a for a in lst if a.size > 0]
        return np.vstack(non_empty) if non_empty else np.empty((0, cols), dtype=np.float64)

    baro_a = cat(baro_l, 3)
    mode_a = cat(mode_l, 2)
    vibe_a = cat(vibe_l, 5)
    att_a = cat(att_l, 5)
    pidr_a = cat(pidr_l, 7)
    pidp_a = cat(pidp_l, 8)
    rcou_a = cat(rcou_l, 5)
    ntun_a = cat(ntun_l, 2)
    tecs_a = cat(tecs_l, 9)
    arsp_a = cat(arsp_l, 3)
    ctun_a = cat(ctun_l, 2)
    rate_a = cat(rate_l, 5)

    return FullLogBundle(
        log_names=log_names,
        params=dict(per_log_params[-1][1]),
        per_log_params=per_log_params,
        merge_warnings=merge_warnings,
        baro_t=baro_a[:, 0], baro_alt=baro_a[:, 1], baro_crt=baro_a[:, 2],
        log_ranges=log_ranges,
        mode_t=mode_a[:, 0], mode_nums=mode_a[:, 1],
        vibe_t=vibe_a[:, 0], vibe_x=vibe_a[:, 1], vibe_y=vibe_a[:, 2], vibe_z=vibe_a[:, 3], vibe_clip=vibe_a[:, 4],
        att_t=att_a[:, 0], roll=att_a[:, 1], des_roll=att_a[:, 2], pitch=att_a[:, 3], des_pitch=att_a[:, 4],
        pidr_t=pidr_a[:, 0], pidr_tar=pidr_a[:, 1], pidr_act=pidr_a[:, 2], pidr_p=pidr_a[:, 3], pidr_d=pidr_a[:, 4], pidr_ff=pidr_a[:, 5], pidr_dmod=pidr_a[:, 6],
        pidp_t=pidp_a[:, 0], pidp_tar=pidp_a[:, 1], pidp_act=pidp_a[:, 2], pidp_p=pidp_a[:, 3], pidp_i=pidp_a[:, 4], pidp_d=pidp_a[:, 5], pidp_ff=pidp_a[:, 6], pidp_dmod=pidp_a[:, 7],
        rcou_t=rcou_a[:, 0], rcou_c=rcou_a[:, 1:5],
        ntun_t=ntun_a[:, 0], xtrack=ntun_a[:, 1],
        tecs_t=tecs_a[:, 0], h=tecs_a[:, 1], hdem=tecs_a[:, 2], dh=tecs_a[:, 3], dhdem=tecs_a[:, 4],
        sp=tecs_a[:, 5], spdem=tecs_a[:, 6], th=tecs_a[:, 7], ph=tecs_a[:, 8],
        arsp_t=arsp_a[:, 0], airspeed=arsp_a[:, 1], arsp_healthy=arsp_a[:, 2],
        tecs_fid=np.concatenate(tecs_fid_l) if tecs_fid_l else np.empty(0, dtype=np.int32),
        tecs_boundaries=boundaries,
        ctun_t=ctun_a[:, 0], ctun_tho=ctun_a[:, 1],
        rate_t=rate_a[:, 0], rate_r=rate_a[:, 1], rate_rdes=rate_a[:, 2], rate_p=rate_a[:, 3], rate_pdes=rate_a[:, 4],
    )

