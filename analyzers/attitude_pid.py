"""Stage 2: Fixed-Wing Attitude & Rate PID Audit (post-Autotune verification)."""

from __future__ import annotations

import numpy as np

from tecs_analyzer import ParamRecommendation
from .common import FullLogBundle, StageResult, airborne_mask, mode_mask


def _ff_ratio_check(tar: np.ndarray, act: np.ndarray, ff_cur: float, name: str) -> ParamRecommendation:
    active = (np.abs(tar) > 15.0) & ((tar * act) > 0.0)
    if np.sum(active) < 20:
        return ParamRecommendation(
            name=name, status="No Data", current=ff_cur, recommended=ff_cur,
            confidence="Low", reason="Not enough active rate maneuvers (>15 deg/s) in log.", apply=False,
        )
    ratio = float(np.median(act[active] / tar[active]))
    if ratio < 0.85:
        scale = min(1.25, 1.0 / max(0.5, ratio))
        rec = round(min(2.0, ff_cur * scale), 3)
        return ParamRecommendation(
            name=name, status="Adjust", current=ff_cur, recommended=rec,
            confidence="Medium", reason=f"Rate response under-tracks target (Act/Tar={ratio:.2f}); nudge FF up.", apply=True,
        )
    if ratio > 1.15:
        scale = max(0.80, 1.0 / min(1.5, ratio))
        rec = round(max(0.05, ff_cur * scale), 3)
        return ParamRecommendation(
            name=name, status="Adjust", current=ff_cur, recommended=rec,
            confidence="Medium", reason=f"Rate response overshoots target (Act/Tar={ratio:.2f}); nudge FF down.", apply=True,
        )
    return ParamRecommendation(
        name=name, status="OK", current=ff_cur, recommended=ff_cur,
        confidence="High", reason=f"Rate tracking well-matched (Act/Tar={ratio:.2f}).", apply=False,
    )


def analyze_attitude_pid(
    bundle: FullLogBundle,
    time_ranges: list[tuple[float, float]] | None = None,
) -> StageResult:
    p = bundle.params
    if bundle.att_t.size < 10:
        return StageResult(
            stage_id="pid",
            title="Stage 2: Attitude & PIDs",
            gate_status="NO_DATA",
            headline="No ATT messages in log.",
            next_action="Ensure ATT logging is enabled.",
        )

    if time_ranges:
        att_m = np.zeros_like(bundle.att_t, dtype=bool)
        pidr_m = np.zeros_like(bundle.pidr_t, dtype=bool)
        pidp_m = np.zeros_like(bundle.pidp_t, dtype=bool)
        for t0, t1 in time_ranges:
            att_m |= (bundle.att_t >= t0) & (bundle.att_t <= t1)
            pidr_m |= (bundle.pidr_t >= t0) & (bundle.pidr_t <= t1)
            pidp_m |= (bundle.pidp_t >= t0) & (bundle.pidp_t <= t1)
        pid_src = f"manual ({len(time_ranges)} seg)"
    else:
        att_m = np.ones_like(bundle.att_t, dtype=bool)
        pidr_m = np.ones_like(bundle.pidr_t, dtype=bool)
        pidp_m = np.ones_like(bundle.pidp_t, dtype=bool)
        pid_src = "auto"

    if np.sum(att_m) < 10:
        att_m = np.ones_like(bundle.att_t, dtype=bool)

    # Exclude MANUAL mode (0) and ground samples when checking FBW/AUTO attitude & rate PIDs
    def _eval_mask(ts: np.ndarray) -> np.ndarray:
        non_man = ~mode_mask(bundle, ts, {0})
        return non_man & airborne_mask(bundle, ts)

    att_eval = att_m & _eval_mask(bundle.att_t)
    if np.sum(att_eval) < 10:
        att_eval = att_m
    pidr_eval = pidr_m & _eval_mask(bundle.pidr_t)
    pidp_eval = pidp_m & _eval_mask(bundle.pidp_t)

    roll_rms = float(np.sqrt(np.mean((bundle.des_roll[att_eval] - bundle.roll[att_eval]) ** 2)))
    pitch_rms = float(np.sqrt(np.mean((bundle.des_pitch[att_eval] - bundle.pitch[att_eval]) ** 2)))

    recs = []
    if np.sum(pidr_eval) >= 20:
        r_ff = p.get("RLL_RATE_FF", 0.345)
        recs.append(_ff_ratio_check(bundle.pidr_tar[pidr_eval], bundle.pidr_act[pidr_eval], r_ff, "RLL_RATE_FF"))
        d_std_r = float(np.std(bundle.pidr_d[pidr_eval]))
        r_d = p.get("RLL_RATE_D", 0.01)
        recs.append(ParamRecommendation(
            name="RLL_RATE_D",
            status="Check" if d_std_r > 15.0 else "OK",
            current=r_d, recommended=r_d, confidence="Medium",
            reason=f"Roll D-term std={d_std_r:.2f} (high noise if >15).", apply=False,
        ))
        r_p = p.get("RLL_RATE_P", 0.1)
        r_dmod_min = float(np.min(bundle.pidr_dmod[pidr_eval])) if bundle.pidr_dmod.size == bundle.pidr_t.size else 1.0
        recs.append(ParamRecommendation(
            name="RLL_RATE_P",
            status="Adjust" if r_dmod_min < 0.95 else "OK",
            current=r_p,
            recommended=round(r_p * 0.85, 4) if r_dmod_min < 0.95 else r_p,
            confidence="High" if r_dmod_min < 0.95 else "Medium",
            reason=f"Roll Dmod min={r_dmod_min:.2f} (oscillation detected -> reduce P/D)." if r_dmod_min < 0.95 else f"Roll Dmod min={r_dmod_min:.2f} (no oscillation).",
            apply=(r_dmod_min < 0.95),
        ))
    if np.sum(pidp_eval) >= 20:
        p_ff = p.get("PTCH_RATE_FF", 0.345)
        recs.append(_ff_ratio_check(bundle.pidp_tar[pidp_eval], bundle.pidp_act[pidp_eval], p_ff, "PTCH_RATE_FF"))
        d_std_p = float(np.std(bundle.pidp_d[pidp_eval]))
        p_d = p.get("PTCH_RATE_D", 0.01)
        recs.append(ParamRecommendation(
            name="PTCH_RATE_D",
            status="Check" if d_std_p > 15.0 else "OK",
            current=p_d, recommended=p_d, confidence="Medium",
            reason=f"Pitch D-term std={d_std_p:.2f} (high noise if >15).", apply=False,
        ))
        p_p = p.get("PTCH_RATE_P", 0.4)
        p_dmod_min = float(np.min(bundle.pidp_dmod[pidp_eval])) if bundle.pidp_dmod.size == bundle.pidp_t.size else 1.0
        recs.append(ParamRecommendation(
            name="PTCH_RATE_P",
            status="Adjust" if p_dmod_min < 0.95 else "OK",
            current=p_p,
            recommended=round(p_p * 0.85, 4) if p_dmod_min < 0.95 else p_p,
            confidence="High" if p_dmod_min < 0.95 else "Medium",
            reason=f"Pitch Dmod min={p_dmod_min:.2f} (oscillation detected -> reduce P/D)." if p_dmod_min < 0.95 else f"Pitch Dmod min={p_dmod_min:.2f} (no oscillation).",
            apply=(p_dmod_min < 0.95),
        ))

        # CG Effect Check via steady-flight Pitch Integrator (PIDP.I), excluding MANUAL mode
        roll_on_p = np.interp(bundle.pidp_t[pidp_eval], bundle.att_t, bundle.roll)
        steady_p = (np.abs(roll_on_p) < 10.0) & (np.abs(bundle.pidp_tar[pidp_eval]) < 5.0)
        if np.sum(steady_p) >= 20 and bundle.pidp_i.size == bundle.pidp_t.size:
            i_med = float(np.median(bundle.pidp_i[pidp_eval][steady_p]))
            i_std = float(np.std(bundle.pidp_i[pidp_eval][steady_p]))
            if i_med > 0.08:
                cg_status = "Check"
                cg_reason = f"Sustained up-elevator trim (PIDP.I={i_med:+.3f}) -> Possible NOSE-HEAVY CG or trim."
            elif i_med < -0.08:
                cg_status = "Check"
                cg_reason = f"Sustained down-elevator trim (PIDP.I={i_med:+.3f}) -> Possible TAIL-HEAVY CG (verify stability!)."
            else:
                cg_status = "OK"
                cg_reason = f"Pitch trim neutral in level flight (PIDP.I={i_med:+.3f}); CG balanced."
            recs.append(ParamRecommendation(
                name="CG_TRIM_CHECK",
                status=cg_status,
                current=round(i_med, 3),
                recommended=0.0,
                confidence="Medium",
                reason=cg_reason,
                apply=False,
            ))

    # Physical Elevator / V-Tail RCOU Trim Check (in straight airborne flight)
    if bundle.rcou_t.size >= 20 and bundle.rcou_c.shape[0] == bundle.rcou_t.size:
        elev_chs = []
        for ch_idx in range(4):
            fn = int(p.get(f"SERVO{ch_idx + 1}_FUNCTION", 0))
            if fn in (19, 77, 78, 79, 80):  # Elevator, Elevon, V-Tail
                elev_chs.append(ch_idx)
        if elev_chs:
            roll_rc = np.interp(bundle.rcou_t, bundle.att_t, bundle.roll)
            rc_rng = np.zeros(bundle.rcou_t.shape, dtype=bool)
            if time_ranges:
                for t0, t1 in time_ranges:
                    rc_rng |= (bundle.rcou_t >= t0) & (bundle.rcou_t <= t1)
            else:
                rc_rng = np.ones(bundle.rcou_t.shape, dtype=bool)
            rc_straight = rc_rng & airborne_mask(bundle, bundle.rcou_t) & (np.abs(roll_rc) < 10.0)
            if np.sum(rc_straight) >= 20:
                offsets = []
                for ch_idx in elev_chs:
                    trim = p.get(f"SERVO{ch_idx + 1}_TRIM", 1500.0)
                    rev = p.get(f"SERVO{ch_idx + 1}_REVERSED", 0.0)
                    med_pwm = float(np.median(bundle.rcou_c[rc_straight, ch_idx]))
                    delta = med_pwm - trim
                    if rev >= 0.5:
                        delta = -delta
                    offsets.append(delta)
                avg_off = float(np.mean(offsets))
                if abs(avg_off) > 40.0:
                    rc_status = "Check"
                    rc_note = f"Physical elevator offset {avg_off:+.0f} us from trim (large CG/trim offset)."
                else:
                    rc_status = "OK"
                    rc_note = f"Physical elevator offset {avg_off:+.0f} us from trim (clean)."
                recs.append(ParamRecommendation(
                    name="CG_RCOU_CHECK",
                    status=rc_status,
                    current=round(avg_off, 1),
                    recommended=0.0,
                    confidence="High",
                    reason=f"[{pid_src}] {rc_note}",
                    apply=False,
                ))

    # PTCH_TRIM_DEG check: compare actual Pitch vs DesPitch in steady level non-MANUAL flight
    steady_att = att_eval & (np.abs(bundle.roll) < 10.0)
    if np.sum(steady_att) >= 20:
        cur_ptch_trim = p.get("PTCH_TRIM_DEG", 0.0)
        pitch_med = float(np.median(bundle.pitch[steady_att]))
        des_med = float(np.median(bundle.des_pitch[steady_att]))
        gap = pitch_med - des_med
        if abs(gap) >= 1.0:
            rec_trim = round(pitch_med, 1)
            recs.append(ParamRecommendation(
                name="PTCH_TRIM_DEG",
                status="Adjust",
                current=cur_ptch_trim,
                recommended=rec_trim,
                confidence="High",
                reason=f"Level Pitch={pitch_med:+.1f} deg vs DesPitch={des_med:+.1f} deg (gap {gap:+.1f} deg); match PTCH_TRIM_DEG to cruise pitch.",
                apply=True,
            ))
        else:
            recs.append(ParamRecommendation(
                name="PTCH_TRIM_DEG",
                status="OK",
                current=cur_ptch_trim,
                recommended=cur_ptch_trim,
                confidence="High",
                reason=f"Level Pitch={pitch_med:+.1f} deg matches DesPitch={des_med:+.1f} deg.",
                apply=False,
            ))

    # Airspeed sensor usage / calibration status
    arspd_use = p.get("ARSPD_USE", 0.0)
    arspd_ratio = p.get("ARSPD_RATIO", 2.0)
    arspd_autocal = p.get("ARSPD_AUTOCAL", 0.0)
    if arspd_use < 0.5:
        recs.append(ParamRecommendation(
            name="ARSPD_USE",
            status="Check",
            current=arspd_use,
            recommended=1.0,
            confidence="High",
            reason="Airspeed disabled (OK for AUTOTUNE; enable ARSPD_USE=1 & run ARSPD_AUTOCAL before TECS).",
            apply=False,
        ))
    else:
        recs.append(ParamRecommendation(
            name="ARSPD_RATIO",
            status="Check" if arspd_autocal >= 0.5 else "OK",
            current=arspd_ratio,
            recommended=arspd_ratio,
            confidence="High",
            reason=f"ARSPD_USE=1, ratio={arspd_ratio:.3f}" + (" (AUTOCAL active)." if arspd_autocal >= 0.5 else " (calibrated)."),
            apply=False,
        ))

    if roll_rms > 6.0 or pitch_rms > 4.5:
        gate = "FAIL"
        headline = f"Attitude tracking poor: Roll RMS={roll_rms:.1f} deg, Pitch RMS={pitch_rms:.1f} deg."
        next_action = "Run AUTOTUNE or fix Roll/Pitch PIDs before trusting TECS recommendations."
    elif roll_rms > 3.5 or pitch_rms > 2.8:
        gate = "WARN"
        headline = f"Attitude tracking fair: Roll RMS={roll_rms:.1f} deg, Pitch RMS={pitch_rms:.1f} deg."
        next_action = "Consider tuning FF / rate PIDs; TECS results are usable with caution."
    else:
        gate = "PASS"
        headline = f"Attitude tracking crisp: Roll RMS={roll_rms:.1f} deg, Pitch RMS={pitch_rms:.1f} deg."
        next_action = "Stage 2 passed — inner loops are ready for Stage 3 (L1 Nav & TECS)."

    return StageResult(
        stage_id="pid",
        title="Stage 2: Attitude & PIDs",
        gate_status=gate,
        headline=headline,
        next_action=next_action,
        recommendations=recs,
        metrics={"roll_rms_deg": roll_rms, "pitch_rms_deg": pitch_rms},
    )

