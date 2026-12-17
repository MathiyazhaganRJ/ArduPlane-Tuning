"""Stage 3: L1 Navigation + Full 28-Parameter TECS Audit."""

from __future__ import annotations

import numpy as np

from tecs_analyzer import AnalysisReport, FlightLogData, ParamRecommendation, analyze_tecs
from .common import FullLogBundle, StageResult, airborne_mask, mode_mask


def analyze_tecs_and_l1(
    bundle: FullLogBundle,
    segment_overrides: dict[str, list[tuple[float, float]]] | None = None,
) -> tuple[StageResult, AnalysisReport | None]:
    p = bundle.params
    l1_recs: list[ParamRecommendation] = []
    xtrack_rms = float("nan")
    seg_ov = segment_overrides or {}

    if bundle.ntun_t.size >= 15:
        if seg_ov.get("l1"):
            lm = np.zeros_like(bundle.ntun_t, dtype=bool)
            for t0_l, t1_l in seg_ov["l1"]:
                lm |= (bundle.ntun_t >= t0_l) & (bundle.ntun_t <= t1_l)
            l1_src = f"manual ({len(seg_ov['l1'])} seg)"
        else:
            # Evaluate L1 only when airborne in AUTO (10), RTL (11), LOITER (12), GUIDED (15)
            lm = airborne_mask(bundle, bundle.ntun_t) & mode_mask(bundle, bundle.ntun_t, {10, 11, 12, 15})
            l1_src = "auto/nav airborne"
        xt = bundle.xtrack[lm] if np.sum(lm) >= 5 else bundle.xtrack
        xtrack_rms = float(np.sqrt(np.mean(xt ** 2)))
        l1_period = p.get("NAVL1_PERIOD", 20.0)
        l1_damp = p.get("NAVL1_DAMPING", 0.75)
        if xtrack_rms > 12.0:
            new_l1 = round(max(12.0, l1_period - 2.0), 1)
            l1_recs.append(ParamRecommendation(
                name="NAVL1_PERIOD", status="Adjust", current=l1_period, recommended=new_l1,
                confidence="Medium", reason=f"Cross-track RMS={xtrack_rms:.1f}m ({l1_src}); tighten L1 period.", apply=True,
            ))
        else:
            l1_recs.append(ParamRecommendation(
                name="NAVL1_PERIOD", status="OK", current=l1_period, recommended=l1_period,
                confidence="High", reason=f"Cross-track RMS={xtrack_rms:.1f}m ({l1_src}).", apply=False,
            ))
        l1_recs.append(ParamRecommendation(
            name="NAVL1_DAMPING", status="OK", current=l1_damp, recommended=l1_damp,
            confidence="Medium", reason=f"L1 damping={l1_damp:.2f} (typical 0.75-0.85).", apply=False,
        ))

    if bundle.tecs_t.size < 10:
        return (
            StageResult(
                stage_id="tecs",
                title="Stage 3: L1 Nav & TECS",
                gate_status="NO_DATA",
                headline="No TECS messages in log.",
                next_action="Fly in FBWB, CRUISE, or AUTO with TECS logging enabled.",
                recommendations=l1_recs,
            ),
            None,
        )

    tecs_data = FlightLogData(
        tecs_t=bundle.tecs_t,
        h=bundle.h,
        hdem=bundle.hdem,
        dh=bundle.dh,
        dhdem=bundle.dhdem,
        sp=bundle.sp,
        spdem=bundle.spdem,
        th=bundle.th,
        ph=bundle.ph,
        att_t=bundle.att_t,
        pitch=bundle.pitch,
        des_pitch=bundle.des_pitch,
        roll=bundle.roll,
        arsp_t=bundle.arsp_t,
        airspeed=bundle.airspeed,
        arsp_healthy=bundle.arsp_healthy,
        mode_t=bundle.mode_t,
        mode_nums=bundle.mode_nums,
        params=bundle.params,
        flight_id=bundle.tecs_fid,
        flight_boundaries=bundle.tecs_boundaries,
        merge_warnings=bundle.merge_warnings,
        per_log_params=bundle.per_log_params,
    )
    report = analyze_tecs(tecs_data, ", ".join(bundle.log_names), segment_overrides=segment_overrides)
    all_recs = l1_recs + report.recommendations

    h_rms = report.metrics["h_rms_m"]
    sp_rms = report.metrics["sp_rms_ms"]
    adjust_count = sum(1 for r in all_recs if r.status == "Adjust")

    if h_rms > 8.0 or sp_rms > 3.5:
        gate = "WARN"
        headline = f"TECS tracking needs tuning: Alt RMS={h_rms:.1f}m, Spd RMS={sp_rms:.1f}m/s ({adjust_count} adjustments)."
        next_action = "Apply recommended TECS / L1 adjustments and fly a verification flight."
    elif adjust_count > 0:
        gate = "WARN"
        headline = f"TECS good (Alt RMS={h_rms:.1f}m, Spd RMS={sp_rms:.1f}m/s) with {adjust_count} refinement(s)."
        next_action = "Review & export recommended .param values."
    else:
        gate = "PASS"
        headline = f"TECS & L1 dialed in: Alt RMS={h_rms:.1f}m, Spd RMS={sp_rms:.1f}m/s."
        next_action = "Fixed-wing energy & navigation loops are ready."

    return (
        StageResult(
            stage_id="tecs",
            title="Stage 3: L1 Nav & TECS",
            gate_status=gate,
            headline=headline,
            next_action=next_action,
            recommendations=all_recs,
            metrics={**report.metrics, "xtrack_rms_m": xtrack_rms},
        ),
        report,
    )

