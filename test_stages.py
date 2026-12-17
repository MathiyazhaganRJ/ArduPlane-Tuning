"""Unit tests for multi-stage flight-test analyzers (Vibe, PID, L1/TECS, VTOL)."""

import unittest
import numpy as np

from analyzers.attitude_pid import analyze_attitude_pid
from analyzers.common import FullLogBundle
from analyzers.tecs_nav import analyze_tecs_and_l1
from analyzers.vibe_notch import analyze_vibe_notch
from analyzers.vtol import analyze_vtol


def _make_bundle() -> FullLogBundle:
    n = 120
    t = np.linspace(0.0, 24.0, n)
    return FullLogBundle(
        log_names=["test.bin"],
        params={
            "Q_ENABLE": 1.0,
            "Q_M_THST_HOVER": 0.45,
            "AIRSPEED_CRUISE": 16.0,
            "AIRSPEED_MIN": 10.0,
            "THR_MAX": 100.0,
            "THR_MIN": 0.0,
            "THR_CRUISE": 50.0,
            "RLL_RATE_FF": 0.3,
            "PTCH_RATE_FF": 0.3,
            "NAVL1_PERIOD": 20.0,
        },
        per_log_params=[("test.bin", {"THR_CRUISE": 50.0})],
        merge_warnings=[],
        baro_t=t, baro_alt=np.full(n, 50.0), baro_crt=np.zeros(n),
        log_ranges=[(0.0, 24.0, "test.bin")],
        mode_t=np.array([0.0, 12.0]),
        mode_nums=np.array([18.0, 11.0]),  # QHOVER then FBWB
        vibe_t=t, vibe_x=np.full(n, 12.0), vibe_y=np.full(n, 10.0), vibe_z=np.full(n, 15.0), vibe_clip=np.zeros(n),
        att_t=t, roll=np.zeros(n), des_roll=np.zeros(n), pitch=np.zeros(n), des_pitch=np.zeros(n),
        pidr_t=t, pidr_tar=np.full(n, 20.0), pidr_act=np.full(n, 20.0), pidr_p=np.ones(n), pidr_d=np.ones(n), pidr_ff=np.full(n, 6.0), pidr_dmod=np.ones(n),
        pidp_t=t, pidp_tar=np.full(n, 15.0), pidp_act=np.full(n, 15.0), pidp_p=np.ones(n), pidp_i=np.full(n, 0.12), pidp_d=np.ones(n), pidp_ff=np.full(n, 4.5), pidp_dmod=np.ones(n),
        rcou_t=t, rcou_c=np.full((n, 4), 1500.0),
        ntun_t=t, xtrack=np.full(n, 4.0),
        tecs_t=t, h=np.full(n, 50.0), hdem=np.full(n, 50.0), dh=np.zeros(n), dhdem=np.zeros(n),
        sp=np.full(n, 16.0), spdem=np.full(n, 16.0), th=np.full(n, 45.0), ph=np.zeros(n),
        arsp_t=t, airspeed=np.full(n, 16.0), arsp_healthy=np.ones(n),
        tecs_fid=np.zeros(n, dtype=np.int32), tecs_boundaries=[(0.0, "test.bin")],
        ctun_t=t, ctun_tho=np.full(n, 0.55),
        rate_t=t, rate_r=np.zeros(n), rate_rdes=np.zeros(n), rate_p=np.zeros(n), rate_pdes=np.zeros(n),
    )


class TestAllStages(unittest.TestCase):
    def test_all_four_stages(self) -> None:
        b = _make_bundle()
        s1 = analyze_vibe_notch(b)
        s2 = analyze_attitude_pid(b)
        s3, rep = analyze_tecs_and_l1(b, segment_overrides={"cruise": [(2.0, 10.0)]})
        s4 = analyze_vtol(b)

        self.assertEqual(s1.gate_status, "PASS")
        self.assertEqual(s2.gate_status, "PASS")
        s2_names = {r.name: r for r in s2.recommendations}
        self.assertIn("ARSPD_USE", s2_names)
        self.assertIsNotNone(rep)
        self.assertIn(s3.gate_status, ("PASS", "WARN"))
        thr_rec = next(r for r in s3.recommendations if r.name == "THR_CRUISE")
        self.assertIn("manual (1 seg)", thr_rec.reason)
        hover_rec = next(r for r in s4.recommendations if r.name == "Q_M_THST_HOVER")
        self.assertAlmostEqual(hover_rec.recommended, 0.55, places=2)


if __name__ == "__main__":
    unittest.main()

