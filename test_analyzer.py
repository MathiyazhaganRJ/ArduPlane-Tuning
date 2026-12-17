"""Unit tests for tecs_analyzer using synthetic flight telemetry."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from tecs_analyzer import (
    FlightLogData,
    analyze_tecs,
    export_param_file,
    format_report,
    merge_flight_logs,
)


class TestTecsAnalyzer(unittest.TestCase):
    def test_synthetic_flight_extracts_cruise_climb_sink(self) -> None:
        n = 300
        t = np.linspace(0.0, 60.0, n)

        # Segments: 0-100 cruise (45% thr), 100-200 climb (98% thr, +4 m/s), 200-300 glide (0% thr, -2.5 m/s)
        dh = np.concatenate([np.zeros(100), np.full(100, 4.0), np.full(100, -2.5)])
        th = np.concatenate([np.full(100, 45.0), np.full(100, 98.0), np.zeros(100)])
        sp = np.full(n, 16.0)
        h = np.cumsum(dh) * (60.0 / n)

        data = FlightLogData(
            tecs_t=t,
            h=h,
            hdem=h,
            dh=dh,
            dhdem=dh,
            sp=sp,
            spdem=sp,
            th=th,
            ph=np.zeros(n),
            att_t=t,
            pitch=np.zeros(n),
            des_pitch=np.zeros(n),
            roll=np.zeros(n),
            arsp_t=t,
            airspeed=sp,
            arsp_healthy=np.ones(n),
            params={
                "AIRSPEED_CRUISE": 16.0,
                "AIRSPEED_MIN": 10.0,
                "THR_MAX": 100.0,
                "THR_MIN": 0.0,
                "THR_CRUISE": 55.0,
            },
        )

        report = analyze_tecs(data, "synthetic.bin")
        rec_map = {r.name: r.recommended for r in report.recommendations}

        self.assertEqual(len(report.recommendations), 28)
        self.assertAlmostEqual(rec_map["THR_CRUISE"], 45.0, places=1)
        self.assertAlmostEqual(rec_map["TECS_CLMB_MAX"], 3.4, places=1)
        self.assertAlmostEqual(rec_map["TECS_SINK_MAX"], 2.5, places=1)
        self.assertIn("TECS_LAND_ARSPD", rec_map)
        self.assertIn("TECS_RLL2THR", rec_map)
        self.assertIn("THR_CRUISE", format_report(report))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "out.param")
            count = export_param_file(report.recommendations, out_path)
            self.assertGreaterEqual(count, 3)
            self.assertIn("THR_CRUISE,45.0", Path(out_path).read_text(encoding="utf-8"))

    def test_multi_log_merge_combines_maneuvers(self) -> None:
        n = 120
        t = np.linspace(0.0, 24.0, n)
        base_params = {
            "AIRSPEED_CRUISE": 16.0,
            "AIRSPEED_MIN": 10.0,
            "THR_MAX": 100.0,
            "THR_MIN": 0.0,
            "THR_CRUISE": 50.0,
        }

        # Flight 1: cruise + full-throttle climb
        dh1 = np.concatenate([np.zeros(60), np.full(60, 4.0)])
        th1 = np.concatenate([np.full(60, 46.0), np.full(60, 99.0)])
        f1 = FlightLogData(
            tecs_t=t, h=np.cumsum(dh1) * 0.2, hdem=np.cumsum(dh1) * 0.2,
            dh=dh1, dhdem=dh1, sp=np.full(n, 16.0), spdem=np.full(n, 16.0),
            th=th1, ph=np.zeros(n), att_t=t, pitch=np.zeros(n),
            des_pitch=np.zeros(n), roll=np.zeros(n), arsp_t=t,
            airspeed=np.full(n, 16.0), arsp_healthy=np.ones(n),
            params=dict(base_params),
        )

        # Flight 2: idle glide + LAND mode
        dh2 = np.full(n, -2.4)
        th2 = np.zeros(n)
        f2_params = dict(base_params)
        f2_params["THR_CRUISE"] = 58.0
        f2 = FlightLogData(
            tecs_t=t, h=100.0 + np.cumsum(dh2) * 0.2, hdem=100.0 + np.cumsum(dh2) * 0.2,
            dh=dh2, dhdem=dh2, sp=np.full(n, 14.0), spdem=np.full(n, 14.0),
            th=th2, ph=np.zeros(n), att_t=t, pitch=np.zeros(n),
            des_pitch=np.zeros(n), roll=np.zeros(n), arsp_t=t,
            airspeed=np.full(n, 14.0), arsp_healthy=np.ones(n),
            mode_t=np.array([0.0]), mode_nums=np.array([14.0]),
            params=f2_params,
        )

        merged = merge_flight_logs([("flight1.bin", f1), ("flight2.bin", f2)])
        report = analyze_tecs(merged, "2 logs")
        by_name = {r.name: r for r in report.recommendations}

        self.assertAlmostEqual(by_name["THR_CRUISE"].recommended, 46.0, places=1)
        self.assertAlmostEqual(by_name["TECS_CLMB_MAX"].recommended, 3.4, places=1)
        self.assertAlmostEqual(by_name["TECS_SINK_MAX"].recommended, 2.4, places=1)
        self.assertNotEqual(by_name["TECS_LAND_ARSPD"].status, "No Data")
        self.assertIn("F1:50.00 | F2:58.00", by_name["THR_CRUISE"].log_diff)


if __name__ == "__main__":
    unittest.main()

