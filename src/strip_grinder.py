"""Measure blade height, request small corrections, and command an Arduino."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import serial
from scipy.optimize import least_squares

#%%---------------------------------------------------Constants-------------------------------------------------#

# Profiler input. Z units and the strip-bottom reference need calibration.
PROFILE_X_STEP_MICRONS = 3.0
CSV_Z_TO_INCHES = 1.0  # Use 1 / 25.4 for mm, or 1 / 25400 for microns.
STRIP_BOTTOM_Z_IN = 0.0

# Controller settings. Weight and timing are provisional until tested.
TARGET_HEIGHT_IN = 0.600
HEIGHT_TOLERANCE_IN = 0.003
EWMA_WEIGHT = 0.20
CORRECTION_THRESHOLD_IN = 0.002
SINGLE_BLADE_STEP_IN = 0.002
FEEDBACK_DELAY_SECONDS = 17.0  # About 20 blades at 72 blades/minute.

# Artifact 46 geometry, in inches and radians. Radius stays nominal during use.
NOMINAL_WHEEL_RADIUS_IN = 4.0
STRIP_THICKNESS_IN = 0.034252
BEVEL_HEIGHT_AT_TARGET_IN = 0.056534  # Provisional value from the scan example.
BEVEL_START_HEIGHT_IN = TARGET_HEIGHT_IN - BEVEL_HEIGHT_AT_TARGET_IN
GROUND_LINK_LENGTH_IN = 8.25  # r1
PIVOT_LINK_LENGTH_IN = 7.0  # r3
WHEEL_ARM_LENGTH_IN = 6.0  # rc
WHEEL_ARM_OFFSET_RAD = np.deg2rad(45.0)  # Revised value in Artifact 46.
BEVEL_REFERENCE_LENGTH_IN = 1.6
KINEMATIC_RESIDUAL_TOLERANCE_IN = 1e-7
HEIGHT_COMPARISON_TOLERANCE_IN = 1e-12

# Set these from the assembled machine. Positions refer to Artifact 46 lengths.
INITIAL_ACTUATOR_POSITIONS_IN = {"r2": None, "r5": None}
MOTOR_STEPS_PER_INCH = {"r2": None, "r5": None}
MOTOR_DIRECTIONS = {"r2": 1, "r5": 1}  # +1 means positive steps extend the axis.

# Arduino transport. Firmware must implement the protocol in README.md.
SERIAL_BAUD_RATE = 115200
SERIAL_TIMEOUT_SECONDS = 30.0
ARDUINO_STARTUP_SECONDS = 2.0
ARDUINO_COMPLETION_REPLY = b"DONE"
CSV_POLL_SECONDS = 0.1


@dataclass
class ControllerState:
    """Remember actuator lengths, EWMA, and timing for one machine session.

    Positions must describe the actual starting configuration. The model uses
    the upper linkage assembly, with theta3 between zero and pi radians.
    """

    actuator_positions_in: dict[str, float]
    average_height_error_in: float | None = None
    feedback_ready_at: float = 0.0
    last_measurement_at: float = float("-inf")
    position_known: bool = True


def measure_blade_height(csv_path: Path) -> float:
    """Return max(z) minus the fixed strip-bottom reference, in inches.

    Expect one blade per CSV, with one z column and an optional 'z' header.
    Consecutive samples are PROFILE_X_STEP_MICRONS apart. Horizontal spacing
    does not affect this maximum-height calculation. Reject empty, nonnumeric,
    or nonfinite samples, and heights at or below the strip bottom.
    """
    samples = pd.read_csv(csv_path, header=None, skip_blank_lines=False)
    if samples.shape[1] != 1:
        raise ValueError("Expected one column of z values per blade CSV.")
    z_values = samples.iloc[:, 0]
    if str(z_values.iloc[0]).strip().lower() == "z":
        z_values = z_values.iloc[1:]
    z_values = pd.to_numeric(z_values, errors="raise").to_numpy(dtype=float)
    if z_values.size == 0 or not np.isfinite(z_values).all():
        raise ValueError("The blade CSV must contain finite z samples.")
    if not np.isfinite(CSV_Z_TO_INCHES) or CSV_Z_TO_INCHES <= 0:
        raise ValueError("CSV_Z_TO_INCHES must be positive and finite.")
    height_in = float(np.max(z_values) * CSV_Z_TO_INCHES - STRIP_BOTTOM_Z_IN)
    if not np.isfinite(height_in) or height_in <= 0:
        raise ValueError("The blade top must be above the strip-bottom reference.")
    return height_in


def calculate_height_correction(
    measured_height_in: float,
    state: ControllerState,
    measurement_time: float,
    target_height_in: float = TARGET_HEIGHT_IN,
) -> float:
    """Update the EWMA and request zero or a signed SINGLE_BLADE_STEP_IN.

    Positive error means a tall blade, so the requested correction is negative.
    Ignore repeated, out-of-order, and pre-correction scans during the feedback
    wait. measurement_time is the scan's acquisition time as a Unix timestamp.
    The first eligible reading initializes the EWMA directly.
    """
    if not np.isfinite([measured_height_in, target_height_in, measurement_time]).all():
        raise ValueError("Height, target, and measurement time must be finite.")
    if not 0 < EWMA_WEIGHT <= 1:
        raise ValueError("EWMA_WEIGHT must be greater than zero and at most one.")
    if not state.position_known:
        raise RuntimeError("Re-establish actuator positions after the failed move.")
    if measurement_time <= state.last_measurement_at:
        return 0.0
    state.last_measurement_at = measurement_time
    if measurement_time <= state.feedback_ready_at:
        return 0.0
    height_error_in = measured_height_in - target_height_in
    if state.average_height_error_in is None:
        state.average_height_error_in = height_error_in
    else:
        state.average_height_error_in = (
            (1 - EWMA_WEIGHT) * state.average_height_error_in
            + EWMA_WEIGHT * height_error_in
        )
    if abs(state.average_height_error_in) <= (
        CORRECTION_THRESHOLD_IN + HEIGHT_COMPARISON_TOLERANCE_IN
    ):
        return 0.0
    return float(-np.sign(state.average_height_error_in) * SINGLE_BLADE_STEP_IN)


def blade_contact_vector(bevel_height_in: float) -> complex:
    """Return Artifact 46's W + A + B vectors for a nominal wheel radius.

    This geometry assumes a centered, symmetric bevel and a fixed bevel start.
    Changing bevel height also changes the modeled bevel angle.
    """
    if not np.isfinite(bevel_height_in) or bevel_height_in <= 0:
        raise ValueError("The modeled bevel height must be positive and finite.")
    wheel_angle_rad = 1.5 * np.pi - np.arctan2(
        2 * bevel_height_in, STRIP_THICKNESS_IN
    )
    return (
        NOMINAL_WHEEL_RADIUS_IN * np.exp(1j * wheel_angle_rad)
        + STRIP_THICKNESS_IN / 4
        - 1j * (BEVEL_REFERENCE_LENGTH_IN - bevel_height_in / 2)
    )


def calculate_motor_steps(
    height_correction_in: float,
    state: ControllerState,
    measured_height_in: float,
) -> dict[str, int]:
    """Solve a relative height correction at the current actuator positions.

    Anchor the nominal-radius geometry at the current measured blade and
    linkage position. Solve the new position on the same assembly branch,
    subtract current lengths, and convert the differences to whole steps.
    The returned counts do not update state until the Arduino confirms motion.
    """
    if not state.position_known:
        raise RuntimeError("The current actuator positions are unknown.")
    if not np.isfinite([height_correction_in, measured_height_in]).all():
        raise ValueError("The requested correction and height must be finite.")
    current_r2_in = state.actuator_positions_in["r2"]
    current_r5_in = state.actuator_positions_in["r5"]
    if not np.isfinite([current_r2_in, current_r5_in]).all() or current_r5_in < 0:
        raise ValueError("Actuator positions must be finite and r5 nonnegative.")
    if not abs(GROUND_LINK_LENGTH_IN - PIVOT_LINK_LENGTH_IN) < current_r2_in < (
        GROUND_LINK_LENGTH_IN + PIVOT_LINK_LENGTH_IN
    ):
        raise ValueError("The r2 length must form a nondegenerate linkage triangle.")
    for motor in MOTOR_STEPS_PER_INCH:
        calibration = MOTOR_STEPS_PER_INCH[motor]
        if calibration is None or not np.isfinite(calibration) or calibration <= 0:
            raise ValueError(f"Set a positive MOTOR_STEPS_PER_INCH for {motor}.")
        if MOTOR_DIRECTIONS[motor] not in (-1, 1):
            raise ValueError(f"MOTOR_DIRECTIONS for {motor} must be +1 or -1.")

    # Loop 1 gives theta3 from the current r2 length on the upper assembly.
    current_link_angle_rad = float(np.arccos(
        (GROUND_LINK_LENGTH_IN**2 + PIVOT_LINK_LENGTH_IN**2 - current_r2_in**2)
        / (2 * GROUND_LINK_LENGTH_IN * PIVOT_LINK_LENGTH_IN)
    ))
    current_bevel_height_in = measured_height_in - BEVEL_START_HEIGHT_IN
    current_contact = blade_contact_vector(current_bevel_height_in)
    target_contact = blade_contact_vector(current_bevel_height_in + height_correction_in)

    def closure_error(position: np.ndarray, contact: complex) -> list[float]:
        """Return relative X and Y loop-closure errors in inches."""
        link_angle_rad, r5_in = position
        link2_vector = (
            -GROUND_LINK_LENGTH_IN
            + PIVOT_LINK_LENGTH_IN * np.exp(1j * link_angle_rad)
        )
        wheel_arm_vector = WHEEL_ARM_LENGTH_IN * np.exp(
            1j * (link_angle_rad + np.pi - WHEEL_ARM_OFFSET_RAD)
        )
        loop = -r5_in + link2_vector + wheel_arm_vector + contact
        return [loop.real, loop.imag]

    # A relative reference avoids an absolute repositioning caused by radius error.
    current_reference = np.array(closure_error(
        np.array([current_link_angle_rad, current_r5_in]), current_contact
    ))
    # Keep the solution on the same side of the wheel arm's vertical turning point.
    turning_angle_rad = np.arctan2(
        PIVOT_LINK_LENGTH_IN - WHEEL_ARM_LENGTH_IN * np.cos(WHEEL_ARM_OFFSET_RAD),
        WHEEL_ARM_LENGTH_IN * np.sin(WHEEL_ARM_OFFSET_RAD),
    )
    angle_limits = (
        (0, turning_angle_rad) if current_link_angle_rad < turning_angle_rad
        else (turning_angle_rad, np.pi)
    )
    solution = least_squares(
        lambda position: np.array(closure_error(position, target_contact)) - current_reference,
        [current_link_angle_rad, current_r5_in],
        bounds=([angle_limits[0], 0], [angle_limits[1], np.inf]),
        x_scale="jac",
        gtol=KINEMATIC_RESIDUAL_TOLERANCE_IN**2,
    )
    if not solution.success or np.linalg.norm(solution.fun) > KINEMATIC_RESIDUAL_TOLERANCE_IN:
        raise ValueError("The requested correction has no converged linkage solution.")
    target_positions_in = {
        "r2": float(abs(-GROUND_LINK_LENGTH_IN + PIVOT_LINK_LENGTH_IN * np.exp(1j * solution.x[0]))),
        "r5": float(solution.x[1]),
    }
    return {
        motor: int(round(
            (target_positions_in[motor] - state.actuator_positions_in[motor])
            * MOTOR_STEPS_PER_INCH[motor] * MOTOR_DIRECTIONS[motor]
        ))
        for motor in target_positions_in
    }


def package_arduino_command(motor_steps: dict[str, int]) -> bytes:
    """Encode signed r2/r5 step counts as one newline-terminated JSON command."""
    if set(motor_steps) != set(MOTOR_STEPS_PER_INCH):
        raise ValueError("A command must contain r2 and r5 step counts.")
    if any(type(steps) is not int for steps in motor_steps.values()):
        raise ValueError("Motor step counts must be integers.")
    return (json.dumps({"steps": motor_steps}) + "\n").encode("ascii")


def process_csv(csv_path: Path, state: ControllerState, arduino: serial.Serial) -> bytes:
    """Process one blade and write any resulting move through pyserial.

    Use the CSV modification time as acquisition time. Firmware must reply
    DONE after both axes finish. Update positions by the actual rounded step
    counts, reset the EWMA, and begin the feedback wait only after that reply.
    A failed transfer marks positions unknown because motion may have started.
    Return the transmitted bytes, or empty bytes when no move was requested.
    """
    measurement_time = csv_path.stat().st_mtime
    measured_height_in = measure_blade_height(csv_path)
    height_correction_in = calculate_height_correction(
        measured_height_in, state, measurement_time
    )
    quality = "within tolerance" if abs(measured_height_in - TARGET_HEIGHT_IN) <= (
        HEIGHT_TOLERANCE_IN + HEIGHT_COMPARISON_TOLERANCE_IN
    ) else "outside tolerance"
    print(f"{csv_path.name}: height {measured_height_in:.6f} in, {quality}")
    if height_correction_in == 0:
        return b""
    motor_steps = calculate_motor_steps(height_correction_in, state, measured_height_in)
    if not any(motor_steps.values()):
        raise ValueError("The requested correction rounds to zero motor steps.")
    command = package_arduino_command(motor_steps)
    try:
        if arduino.write(command) != len(command):
            raise serial.SerialException("The Arduino command was only partially written.")
        arduino.flush()
        if arduino.readline().strip() != ARDUINO_COMPLETION_REPLY:
            raise serial.SerialException("Expected DONE after the Arduino completed motion.")
    except (serial.SerialException, OSError, KeyboardInterrupt):
        state.position_known = False
        raise
    for motor, steps in motor_steps.items():
        state.actuator_positions_in[motor] += (
            steps / (MOTOR_STEPS_PER_INCH[motor] * MOTOR_DIRECTIONS[motor])
        )
    state.average_height_error_in = None
    state.feedback_ready_at = time.time() + FEEDBACK_DELAY_SECONDS
    print(f"Completed motor steps {motor_steps}")
    return command


def main() -> None:
    """Watch a live CSV folder and keep one controller and serial connection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_folder", type=Path, help="Folder receiving one CSV per blade")
    parser.add_argument("--port", required=True, help="Arduino serial port, such as COM3")
    arguments = parser.parse_args()
    if not arguments.csv_folder.is_dir():
        parser.error("csv_folder must be an existing directory.")
    for motor in INITIAL_ACTUATOR_POSITIONS_IN:
        if INITIAL_ACTUATOR_POSITIONS_IN[motor] is None or MOTOR_STEPS_PER_INCH[motor] is None:
            parser.error(f"Configure the starting position and steps per inch for {motor}.")
    state = ControllerState(INITIAL_ACTUATOR_POSITIONS_IN.copy())
    calculate_motor_steps(0.0, state, TARGET_HEIGHT_IN)
    processed_files: set[Path] = set()
    with serial.Serial(
        arguments.port, SERIAL_BAUD_RATE,
        timeout=SERIAL_TIMEOUT_SECONDS, write_timeout=SERIAL_TIMEOUT_SECONDS,
    ) as arduino:
        time.sleep(ARDUINO_STARTUP_SECONDS)
        arduino.reset_input_buffer()
        session_started_at = time.time()
        state.feedback_ready_at = session_started_at
        print(f"Watching {arguments.csv_folder} for new blade scans. Press Ctrl+C to stop.")
        try:
            while True:
                for csv_path in sorted(arguments.csv_folder.glob("*.csv"), key=lambda path: path.stat().st_mtime):
                    if csv_path in processed_files:
                        continue
                    if csv_path.stat().st_mtime > session_started_at:
                        process_csv(csv_path, state, arduino)
                    processed_files.add(csv_path)
                time.sleep(CSV_POLL_SECONDS)
        except KeyboardInterrupt:
            print("Stopped watching blade scans.")


if __name__ == "__main__":
    main()
