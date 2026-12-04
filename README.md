# Strip grinder control software

## Overview

The pipeline measures overall blade height from a profiler CSV and compares it with the fixed 0.600 in target. An exponentially weighted moving average (EWMA) smooths the height error. When its magnitude exceeds 0.002 in, the controller requests one corrective height change of 0.002 in, called `SINGLE_BLADE_STEP_IN`.

The kinematic calculation uses the tracked actuator positions and latest measured height to determine the motor steps for that correction, with a nominal wheel radius of 4 in. Python writes those steps to an Arduino through pyserial. After the Arduino confirms that motion is complete, the controller updates the tracked positions, clears the EWMA, and starts a feedback wait. The CSV watcher keeps the controller state and serial connection alive throughout a run.

The current implementation handles one grinding station, one CSV folder, and one Arduino serial connection per run. CSV files must already be produced by an external acquisition program. Direct LLT8500-25 acquisition and simultaneous control of both grinding stations are planned extensions.

## Assumptions

- The bottom of the strip is held at a fixed z reference. The blade top is the highest valid z sample in a scan, and increasing z means increasing blade height.
- Each CSV contains one complete blade profile as one column of z values, optionally headed `z`. Consecutive samples are 3 microns apart horizontally, configured by `PROFILE_X_STEP_MICRONS`. That spacing does not affect the maximum-height measurement.
- The z export units are configurable through `CSV_Z_TO_INCHES`. The provisional default treats z values as inches. Set it to `1 / 25.4` for millimeters or `1 / 25400` for microns. `STRIP_BOTTOM_Z_IN` is always in inches.
- The bevel starts at a fixed height above the strip bottom. Overall height changes therefore equal bevel height changes. The provisional bevel height at the 0.600 in target is 0.056534 in from the derivation's scan example. Verify `BEVEL_HEIGHT_AT_TARGET_IN` for the actual blade.
- The bevel is centered and symmetric, with constant strip thickness. Artifact 46's contact geometry changes the bevel angle as bevel height changes. Confirm that this matches the intended grinding motion.
- The linkage dimensions follow Artifact 46, including its revised 45 degree arm offset. The solver stays on the upper assembly and on the current side of the wheel arm's vertical turning point.
- The 4 in nominal radius approximates the actual wheel. Corrections are calculated relative to the current position and measurement, so the model requests a local move around the actual position. Actual height response across wheel wear still needs testing.
- The actual starting lengths of r2 and r5 are known from a home/reference procedure. Motors complete their commanded steps without slipping or losing steps. Position tracking uses the rounded integer steps actually sent.
- EWMA weight, thresholds, motor calibration, and the feedback delay are provisional. The default 17 second wait represents about 20 blades at 72 blades per minute. Set it from the actual feed speed and sensor distance.
- Scans arrive live with unique filenames. The producer finishes a CSV under a temporary extension and renames it to `.csv` when complete. Its modification timestamp represents acquisition time on the same clock as the controller. Files present before monitoring starts are skipped. Invalid scans stop the run with an error.
- The Arduino firmware accepts the command format below and reports completion after both axes finish. Initial blade setup and the home/reference procedure are performed before starting this program.

## Pipeline functions

The implementation lives in `src/strip_grinder.py`, with all configuration constants grouped at the top.

1. `measure_blade_height` reads z samples, converts their units, and subtracts the strip-bottom reference from the highest sample. Empty, missing, nonnumeric, or nonfinite data are rejected.
2. `calculate_height_correction` updates the EWMA using `error = measured height - target height`. Its first eligible reading initializes the average. Subsequent readings use `average = (1 - weight) * previous average + weight * error`. When the average's magnitude exceeds 0.002 in, a tall blade requests -0.002 in and a short blade requests +0.002 in. Otherwise, the function returns zero and the pipeline sends no command. Repeated or out-of-order timestamps and readings from the feedback wait do not affect the average.
3. `calculate_motor_steps` derives the current linkage angle from r2. It anchors the nominal contact geometry at the measured blade and actual actuator positions, then solves the relative change with SciPy. The solved actuator length differences become integer motor steps using calibrated steps per inch and direction. The solver checks loop closure and stays on the current branch. Physical travel limits remain an assembly-specific input to implement.
4. `package_arduino_command` encodes signed r2/r5 step counts as newline-delimited ASCII JSON.
5. `process_csv` runs these stages, prints the individual blade's tolerance result, and writes a requested move through pyserial. It blocks while waiting for `DONE`, then updates actuator lengths using the rounded step counts, clears the EWMA, and starts the feedback wait. Additional CSVs are processed after the reply. Scans acquired during the feedback wait still get individual height checks when processed, but cannot trigger corrections.

`ControllerState` carries actuator lengths, average error, and timing between scans. `blade_contact_vector` holds the W + A + B geometry from Artifact 46. `main` watches the folder in acquisition order and uses one state object and serial connection.

The feedback wait uses each CSV's acquisition timestamp, taken from its modification time. After a confirmed move, scans timestamped at or before the end of the wait are excluded from the EWMA. The first later reading initializes the new average. The watcher continues reading files during this interval. A timeout, partial write, disconnect, or interrupted move leaves the tracked position uncertain and stops further commands. Re-establish the physical positions before starting another run. Position state is held in memory for one session.

The original `src/Grinding Wheel Kinematic Equations Derivation.py` remains the standalone reference calculation. The pipeline expresses the same vector loops as a relative two-variable solve, with loop 1 used to eliminate the other two unknowns.

## Arduino command format

A move is one JSON object followed by a newline, for example

```json
{"steps": {"r2": 120, "r5": -80}}
```

These counts are relative to the current position. Positive and negative values specify motor direction. Configure `MOTOR_DIRECTIONS` so the sign corresponds to the actual wiring and mechanism.

Firmware must parse the two integer counts, execute the coordinated movement, and send `DONE` followed by a newline only after both axes finish. Python accepts either LF or CRLF line endings. The feedback wait starts after motion completes. Reserve this serial connection for commands and completion replies during operation.

This protocol is a proposed interface because the firmware format has not been supplied. Compatible Arduino firmware is required to operate real motors.

## Setup and operation

The project `.venv` contains NumPy, SciPy, pandas, and pyserial. To install them into a recreated environment, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy pandas pyserial
```

Before operation, set `INITIAL_ACTUATOR_POSITIONS_IN` and `MOTOR_STEPS_PER_INCH` for both r2 and r5. Their defaults are `None` because the hardware calibration is unknown. Configure motor directions, profiler units and datum, blade geometry, and feedback timing in the constants section. The program checks the starting configuration before opening the serial port.

Start the watcher using an existing folder receiving live scans and the Arduino's port

```powershell
.\.venv\Scripts\python.exe src\strip_grinder.py "C:\path\to\live-scans" --port COM3
```

Publish a new complete CSV for each blade after the watcher starts. With z units configured as inches and a zero strip-bottom reference, this example measures 0.603 in

```csv
z
0.543
0.590
0.603
0.590
```

Keep the watcher running so motor positions and controller timing persist. Press Ctrl+C to stop. Re-establish current actuator lengths before restarting, especially after any unconfirmed move.

Run the software checks with

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```
