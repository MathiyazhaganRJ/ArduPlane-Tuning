"""Stage 1: Vibration & Harmonic Notch Filter audit."""

from __future__ import annotations

import numpy as np

from tecs_analyzer import ParamRecommendation
from .common import FullLogBundle, StageResult, airborne_mask


def analyze_vibe_notch(
    bundle: FullLogBundle,
    time_ranges: list[tuple[float, float]] | None = None,
) -> StageResult:
    p = bundle.params
    if bundle.vibe_t.size < 5:
        return StageResult(
            stage_id="vibe",
            title="Stage 1: Vibration & Notch",
            gate_status="NO_DATA",
            headline="No VIBE messages in log.",
            next_action="Enable VIBE logging in LOG_BITMASK before next flight.",
        )

    if time_ranges:
        mask = np.zeros_like(bundle.vibe_t, dtype=bool)
        for t0, t1 in time_ranges:
            mask |= (bundle.vibe_t >= t0) & (bundle.vibe_t <= t1)
        src = f"manual ({len(time_ranges)} seg)"
    else:
        mask = airborne_mask(bundle, bundle.vibe_t)
        src = "airborne auto"

    if np.sum(mask) < 5:
        mask = np.ones_like(bundle.vibe_t, dtype=bool)
        src = "full log"

    vx_p95 = float(np.percentile(bundle.vibe_x[mask], 95))
    vy_p95 = float(np.percentile(bundle.vibe_y[mask], 95))
    vz_p95 = float(np.percentile(bundle.vibe_z[mask], 95))
    vibe_max = max(vx_p95, vy_p95, vz_p95)
    clip_arr = bundle.vibe_clip[mask]
    clips = int(clip_arr[-1] - clip_arr[0]) if clip_arr.size > 1 else 0

    hntch_en = p.get("INS_HNTCH_ENABLE", 0.0)
    hntch_freq = p.get("INS_HNTCH_FREQ", 80.0)
    hntch_bw = p.get("INS_HNTCH_BW", 40.0)
    gyro_filt = p.get("INS_GYRO_FILTER", 20.0)

    recs = []
    if vibe_max > 60.0:
        gate = "FAIL"
        headline = f"HIGH VIBRATION ({src}): max 95th-pct={vibe_max:.1f} m/s^2, clips={clips}."
        next_action = "STOP: Balance props/motors or improve soft-mounting & enable Harmonic Notch before tuning PIDs."
    elif vibe_max > 30.0 or clips > 0:
        gate = "WARN" if vibe_max > 30.0 else "PASS"
        headline = (
            f"Elevated vibration ({src}): max 95th-pct={vibe_max:.1f} m/s^2, clips={clips}."
            if vibe_max > 30.0
            else f"Vibration clean ({src}): X={vx_p95:.1f}, Y={vy_p95:.1f}, Z={vz_p95:.1f} m/s^2 ({clips} clip(s))."
        )
        next_action = (
            "Review motor/prop balance and Harmonic Notch settings."
            if vibe_max > 30.0
            else "Stage 1 passed — safe to evaluate Stage 2."
        )
    else:
        gate = "PASS"
        headline = f"Vibration clean ({src}): X={vx_p95:.1f}, Y={vy_p95:.1f}, Z={vz_p95:.1f} m/s^2, clips=0."
        next_action = "Stage 1 passed — safe to evaluate Stage 2 (Attitude & PIDs)."

    recs.append(ParamRecommendation(
        name="INS_HNTCH_ENABLE",
        status="Check" if (vibe_max > 25.0 and hntch_en < 0.5) else "OK",
        current=hntch_en,
        recommended=1.0 if (vibe_max > 25.0 and hntch_en < 0.5) else hntch_en,
        confidence="High",
        reason=f"[{src}] p95 max={vibe_max:.1f} m/s^2, clips={clips}. " + ("Notch enabled." if hntch_en >= 0.5 else "Notch disabled (OK if <25)."),
        apply=(vibe_max > 25.0 and hntch_en < 0.5),
    ))
    recs.append(ParamRecommendation(
        name="INS_HNTCH_FREQ",
        status="OK" if hntch_en >= 0.5 else "Check",
        current=hntch_freq,
        recommended=hntch_freq,
        confidence="Medium",
        reason=f"[{src}] Notch center={hntch_freq:.0f} Hz (BW={hntch_bw:.0f} Hz).",
        apply=False,
    ))
    recs.append(ParamRecommendation(
        name="INS_GYRO_FILTER",
        status="OK" if 10.0 <= gyro_filt <= 50.0 else "Check",
        current=gyro_filt,
        recommended=gyro_filt,
        confidence="Medium",
        reason=f"[{src}] X/Y/Z p95={vx_p95:.1f}/{vy_p95:.1f}/{vz_p95:.1f} m/s^2; cutoff={gyro_filt:.0f} Hz.",
        apply=False,
    ))

    return StageResult(
        stage_id="vibe",
        title="Stage 1: Vibration & Notch",
        gate_status=gate,
        headline=headline,
        next_action=next_action,
        recommendations=recs,
        metrics={"vibe_x_p95": vx_p95, "vibe_y_p95": vy_p95, "vibe_z_p95": vz_p95, "clips": float(clips)},
    )

