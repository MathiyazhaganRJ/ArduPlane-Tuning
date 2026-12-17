"""Stage 4: VTOL / QuadPlane Hover Thrust, Rate & Transition Audit."""

from __future__ import annotations

import numpy as np

from tecs_analyzer import ParamRecommendation
from .common import FullLogBundle, StageResult

# ArduPlane QuadPlane hover mode numbers: 17=QSTABILIZE, 18=QHOVER, 19=QLOITER, 20=QLAND, 21=QRTL, 22=QAUTOTUNE
VTOL_HOVER_MODES = {17.0, 18.0, 19.0, 20.0, 21.0, 22.0}


def analyze_vtol(bundle: FullLogBundle) -> StageResult:
    p = bundle.params
    is_quadplane = p.get("Q_ENABLE", 0.0) >= 0.5
    if not is_quadplane and bundle.ctun_t.size == 0 and bundle.rate_t.size == 0:
        return StageResult(
            stage_id="vtol",
            title="Stage 4: VTOL Hover & Transition",
            gate_status="NO_DATA",
            headline="No QuadPlane / VTOL data (Q_ENABLE=0).",
            next_action="Switch Vehicle Mode to Fixed-Wing if this aircraft has no VTOL motors.",
        )

    recs = []
    hover_th = None
    r_rms = float("nan")
    p_rms = float("nan")

    # 1. Hover Throttle (Q_M_THST_HOVER)
    cur_hover = p.get("Q_M_THST_HOVER", 0.5)
    if bundle.ctun_t.size >= 15 and bundle.mode_t.size > 0:
        idx = np.clip(np.searchsorted(bundle.mode_t, bundle.ctun_t, side="right") - 1, 0, bundle.mode_nums.size - 1)
        in_hover = np.isin(bundle.mode_nums[idx], list(VTOL_HOVER_MODES)) & (bundle.ctun_tho > 0.15)
        if np.sum(in_hover) >= 15:
            hover_th = round(float(np.median(bundle.ctun_tho[in_hover])), 3)
            diff = abs(hover_th - cur_hover)
            status = "Adjust" if diff >= 0.04 else "OK"
            recs.append(ParamRecommendation(
                name="Q_M_THST_HOVER",
                status=status,
                current=cur_hover,
                recommended=hover_th,
                confidence="High",
                reason=f"Median hover throttle={hover_th:.3f} across {int(np.sum(in_hover))} VTOL hover samples.",
                apply=(status == "Adjust"),
            ))
        else:
            recs.append(ParamRecommendation(
                name="Q_M_THST_HOVER", status="No Data", current=cur_hover, recommended=cur_hover,
                confidence="Low", reason="No sustained VTOL hover segment in log.", apply=False,
            ))

    # 2. Hover Rate Tracking (RATE)
    if bundle.rate_t.size >= 20:
        r_rms = float(np.sqrt(np.mean((bundle.rate_rdes - bundle.rate_r) ** 2)))
        p_rms = float(np.sqrt(np.mean((bundle.rate_pdes - bundle.rate_p) ** 2)))
        q_r_p = p.get("Q_A_RAT_RLL_P", 0.25)
        q_p_p = p.get("Q_A_RAT_PIT_P", 0.25)
        recs.append(ParamRecommendation(
            name="Q_A_RAT_RLL_P",
            status="Check" if r_rms > 15.0 else "OK",
            current=q_r_p, recommended=q_r_p, confidence="Medium",
            reason=f"VTOL roll-rate RMS={r_rms:.1f} deg/s.", apply=False,
        ))
        recs.append(ParamRecommendation(
            name="Q_A_RAT_PIT_P",
            status="Check" if p_rms > 15.0 else "OK",
            current=q_p_p, recommended=q_p_p, confidence="Medium",
            reason=f"VTOL pitch-rate RMS={p_rms:.1f} deg/s.", apply=False,
        ))

    # 3. Transition & Assist settings
    q_trans = p.get("Q_TRANSITION_MS", 5000.0)
    q_assist = p.get("Q_ASSIST_SPEED", 0.0)
    recs.append(ParamRecommendation(
        name="Q_TRANSITION_MS", status="OK", current=q_trans, recommended=q_trans,
        confidence="High", reason=f"Transition window={q_trans:.0f} ms.", apply=False,
    ))
    recs.append(ParamRecommendation(
        name="Q_ASSIST_SPEED",
        status="Check" if q_assist <= 0 else "OK",
        current=q_assist, recommended=q_assist, confidence="High",
        reason=f"Q_ASSIST_SPEED={q_assist:.1f} m/s (recommend > AIRSPEED_MIN for safety)." if q_assist <= 0 else f"Active below {q_assist:.1f} m/s.",
        apply=False,
    ))

    if hover_th is not None and hover_th > 0.75:
        gate = "FAIL"
        headline = f"VTOL hover throttle too high ({hover_th:.2f}) — underpowered / heavy."
        next_action = "Check prop/motor thrust margin before forward transitions."
    elif any(r.status == "Adjust" for r in recs) or (not np.isnan(r_rms) and max(r_rms, p_rms) > 15.0):
        gate = "WARN"
        headline = "VTOL hover analyzed — adjustments/checks recommended."
        next_action = "Apply Q_M_THST_HOVER and run Q_AUTOTUNE if rate RMS > 15 deg/s."
    elif recs:
        gate = "PASS"
        headline = f"VTOL hover healthy (hover thr={hover_th:.2f})." if hover_th else "VTOL parameters verified."
        next_action = "Ready for transition & full AUTO VTOL mission."
    else:
        gate = "NO_DATA"
        headline = "No VTOL hover telemetry found."
        next_action = "Fly a 60s QHOVER / QLOITER test."

    return StageResult(
        stage_id="vtol",
        title="Stage 4: VTOL Hover & Transition",
        gate_status=gate,
        headline=headline,
        next_action=next_action,
        recommendations=recs,
        metrics={"hover_thr": hover_th or float("nan"), "vtol_roll_rate_rms": r_rms, "vtol_pitch_rate_rms": p_rms},
    )

