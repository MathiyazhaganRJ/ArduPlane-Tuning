# ArduPlane Flight-Test Log Tuner

Cross-platform (**Windows & Linux**) ArduPlane DataFlash (`.bin`) log analyzer and parameter tuning tool built with **PySide6 + PyQtGraph**.

## Features
1. **Timeline & Channels:** Linked `Altitude`, `Airspeed`, and `Throttle` plots with Flight Mode bands, left-drag time-range selection, segment tagging (`Vibe`, `PIDs`, `Cruise`, `Climb`, `Glide`, `Turns`, `Auto/L1`, `Land`), and optional raw channel overlays (`ATT`, `CTUN`, `PIDP`, `PIDR`, `TECS`, `VIBE`, `RCOU`).
2. **Parameter Audit & 1-by-1 Walkthrough:** Stage-gated diagnostics (**1. Vibe** → **2. PIDs & CG** → **3. L1 & TECS**), multi-log parameter & measured metric (`Act/Tar`, `RMS`) comparison, `< Prev` / `Next >` parameter plots with `GOOD` target zones, and `.param` export.
3. **Auto-Land & Pseudo-Land:** Approach distance calculator (`D = delta_h * (TECS_LAND_ARSPD / (0.70 * TECS_SINK_MAX))`) and 3-panel landing telemetry plots.
4. **Light / Dark Mode** toggle and **Mission Planner** launcher plugin (`FlightTestTunerPlugin.cs`).
5. **Reference Manual:** `ArduPlane_FixedWing_Tuning_Reference.pdf` (flight-test procedures, log math, Wind vs PID oscillation guide, and dedicated software parameter reference).

## Quick Start (Windows & Linux)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py

# Linux:
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```
