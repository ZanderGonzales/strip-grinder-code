"""Exercise measurements, delayed feedback, kinematics, and serial failures."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import serial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import strip_grinder as grinder


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.folder.cleanup)
        self.csv_path = Path(self.folder.name) / "blade.csv"
        self.state = grinder.ControllerState({"r2": 2.51176116, "r5": 4.36566691})
        self.calibration = patch.object(
            grinder, "MOTOR_STEPS_PER_INCH", {"r2": 100000, "r5": 100000}
        )
        self.calibration.start()
        self.addCleanup(self.calibration.stop)
        self.arduino = Mock(spec=serial.Serial)
        self.arduino.write.side_effect = lambda command: len(command)
        self.arduino.readline.return_value = b"DONE\r\n"

    def write_blade(self, height=0.603, timestamp=100):
        self.csv_path.write_text(f"z\n0.543\n{height}\n0.580\n", encoding="utf-8")
        os.utime(self.csv_path, (timestamp, timestamp))

    def process_blade(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return grinder.process_csv(self.csv_path, self.state, self.arduino)

    def test_height_accepts_header_and_headerless_samples(self):
        for contents in ("z\n0.590\n0.603\n", "0.590\n0.603\n"):
            with self.subTest(contents=contents):
                self.csv_path.write_text(contents, encoding="utf-8")
                self.assertAlmostEqual(grinder.measure_blade_height(self.csv_path), 0.603)

    def test_height_converts_units_and_subtracts_bottom_datum(self):
        self.csv_path.write_text("z\n15.24\n17.78\n", encoding="utf-8")
        with patch.object(grinder, "CSV_Z_TO_INCHES", 1 / 25.4), patch.object(
            grinder, "STRIP_BOTTOM_Z_IN", 0.1
        ):
            self.assertAlmostEqual(grinder.measure_blade_height(self.csv_path), 0.6)

    def test_height_rejects_invalid_scans(self):
        for contents in ("", "z\n", "z\nnan\n", "z\ninf\n", "z\n0.5\n\n", "z\nwrong\n", "x,z\n0,0.6\n"):
            with self.subTest(contents=contents):
                self.csv_path.write_text(contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    grinder.measure_blade_height(self.csv_path)

    def test_threshold_and_correction_direction(self):
        for height, expected in ((0.602, 0), (0.598, 0), (0.603, -0.002), (0.597, 0.002)):
            state = grinder.ControllerState(self.state.actuator_positions_in.copy())
            self.assertEqual(grinder.calculate_height_correction(height, state, 100), expected)

    def test_ewma_uses_previous_average(self):
        grinder.calculate_height_correction(0.600, self.state, 100)
        correction = grinder.calculate_height_correction(0.604, self.state, 101)
        self.assertAlmostEqual(self.state.average_height_error_in, 0.0008)
        self.assertEqual(correction, 0)

    def test_cooldown_and_out_of_order_scans_do_not_change_average(self):
        self.state.feedback_ready_at = 110
        for timestamp in (100, 110, 99):
            self.assertEqual(grinder.calculate_height_correction(0.610, self.state, timestamp), 0)
        self.assertIsNone(self.state.average_height_error_in)
        self.assertEqual(grinder.calculate_height_correction(0.600, self.state, 111), 0)
        self.assertAlmostEqual(self.state.average_height_error_in, 0)

    def test_kinematic_steps_close_both_vector_loops_after_rounding(self):
        for correction in (-0.002, 0.002):
            steps = grinder.calculate_motor_steps(correction, self.state, 0.600)
            loops = []
            for positions, bevel_height in (
                (self.state.actuator_positions_in, grinder.BEVEL_HEIGHT_AT_TARGET_IN),
                ({motor: position + steps[motor] / grinder.MOTOR_STEPS_PER_INCH[motor]
                  for motor, position in self.state.actuator_positions_in.items()},
                 grinder.BEVEL_HEIGHT_AT_TARGET_IN + correction),
            ):
                angle3 = np.arccos((8.25**2 + 7**2 - positions["r2"]**2) / (2 * 8.25 * 7))
                link2_vector = -8.25 + 7 * np.exp(1j * angle3)
                angle2 = np.angle(link2_vector)
                loop1 = positions["r2"] * np.exp(1j * angle2) - 7 * np.exp(1j * angle3) + 8.25
                self.assertLess(abs(loop1), 1e-10)
                contact = (
                    4 * np.exp(1j * (1.5 * np.pi - np.arctan2(2 * bevel_height, 0.034252)))
                    + 0.034252 / 4 - 1j * (1.6 - bevel_height / 2)
                )
                loops.append(-positions["r5"] + link2_vector
                             + 6 * np.exp(1j * (angle3 + np.pi - np.deg2rad(45))) + contact)
            self.assertLess(abs(loops[1] - loops[0]), 2e-5)

    def test_step_counts_depend_on_current_linkage_position(self):
        first = grinder.calculate_motor_steps(0.002, self.state, 0.600)
        second_state = grinder.ControllerState({"r2": 3.0, "r5": 4.0})
        second = grinder.calculate_motor_steps(0.002, second_state, 0.600)
        self.assertNotEqual(first, second)

    def test_zero_correction_produces_zero_steps(self):
        self.assertEqual(grinder.calculate_motor_steps(0, self.state, 0.600), {"r2": 0, "r5": 0})

    def test_direction_configuration_changes_step_signs(self):
        positive_wiring = grinder.calculate_motor_steps(0.002, self.state, 0.600)
        with patch.object(grinder, "MOTOR_DIRECTIONS", {"r2": -1, "r5": 1}):
            reversed_wiring = grinder.calculate_motor_steps(0.002, self.state, 0.600)
        self.assertEqual(reversed_wiring["r2"], -positive_wiring["r2"])
        self.assertEqual(reversed_wiring["r5"], positive_wiring["r5"])

    def test_invalid_geometry_and_unknown_calibration_are_rejected(self):
        self.state.actuator_positions_in["r2"] = 100
        with self.assertRaises(ValueError):
            grinder.calculate_motor_steps(0.002, self.state, 0.600)
        self.state.actuator_positions_in["r2"] = 2.5
        with patch.object(grinder, "MOTOR_STEPS_PER_INCH", {"r2": None, "r5": None}):
            with self.assertRaises(ValueError):
                grinder.calculate_motor_steps(0.002, self.state, 0.600)

    def test_command_contains_integer_steps_and_newline(self):
        command = grinder.package_arduino_command({"r2": 12, "r5": -7})
        self.assertTrue(command.endswith(b"\n"))
        self.assertEqual(json.loads(command), {"steps": {"r2": 12, "r5": -7}})
        with self.assertRaises(ValueError):
            grinder.package_arduino_command({"r2": 1.5, "r5": 0})

    def test_confirmed_move_updates_positions_and_waits_for_fresh_blades(self):
        self.write_blade()
        previous_positions = self.state.actuator_positions_in.copy()
        with patch.object(grinder.time, "time", return_value=102):
            command = self.process_blade()
        steps = json.loads(command)["steps"]
        for motor in steps:
            self.assertAlmostEqual(self.state.actuator_positions_in[motor],
                                   previous_positions[motor] + steps[motor] / 100000)
        self.assertEqual(self.state.feedback_ready_at, 102 + grinder.FEEDBACK_DELAY_SECONDS)
        self.assertIsNone(self.state.average_height_error_in)
        self.write_blade(height=0.610, timestamp=103)
        self.assertEqual(self.process_blade(), b"")
        self.write_blade(height=0.600, timestamp=120)
        self.assertEqual(self.process_blade(), b"")
        self.arduino.write.assert_called_once_with(command)

    def test_timeout_and_partial_write_preserve_positions_and_prevent_retry(self):
        for failure in ("timeout", "partial_write", "disconnect"):
            with self.subTest(failure=failure):
                self.state = grinder.ControllerState({"r2": 2.51176116, "r5": 4.36566691})
                self.arduino = Mock(spec=serial.Serial)
                self.arduino.write.side_effect = lambda command: len(command)
                self.arduino.readline.return_value = b"DONE\n"
                self.write_blade()
                previous_positions = self.state.actuator_positions_in.copy()
                if failure == "timeout":
                    self.arduino.readline.return_value = b""
                elif failure == "partial_write":
                    self.arduino.write.side_effect = None
                    self.arduino.write.return_value = 1
                else:
                    self.arduino.write.side_effect = serial.SerialException("Disconnected")
                with self.assertRaises(serial.SerialException):
                    self.process_blade()
                self.assertFalse(self.state.position_known)
                self.assertEqual(self.state.actuator_positions_in, previous_positions)
                with self.assertRaises(RuntimeError):
                    grinder.calculate_height_correction(0.603, self.state, 101)

    def test_zero_rounded_steps_do_not_send_or_reset_the_average(self):
        self.write_blade()
        with patch.object(grinder, "MOTOR_STEPS_PER_INCH", {"r2": 1, "r5": 1}):
            with self.assertRaises(ValueError):
                self.process_blade()
        self.arduino.write.assert_not_called()
        self.assertIsNotNone(self.state.average_height_error_in)

    def test_unreachable_correction_does_not_send_a_command(self):
        self.write_blade()
        # Near the wheel arm's highest point, some height changes have no solution.
        self.state.actuator_positions_in["r2"] = 4.5
        with self.assertRaises(ValueError):
            self.process_blade()
        self.arduino.write.assert_not_called()

    def test_pyserial_loopback_preserves_packaged_command(self):
        command = grinder.package_arduino_command({"r2": -123, "r5": 456})
        with serial.serial_for_url("loop://", timeout=1) as connection:
            self.assertEqual(connection.write(command), len(command))
            self.assertEqual(connection.readline(), command)

    def test_main_watches_new_scans_and_uses_one_serial_connection(self):
        self.write_blade(timestamp=101)
        connection = MagicMock(spec=serial.Serial)
        connection.__enter__.return_value = self.arduino
        with patch.object(grinder, "INITIAL_ACTUATOR_POSITIONS_IN", self.state.actuator_positions_in), patch.object(
            sys, "argv", ["strip_grinder.py", self.folder.name, "--port", "TEST_PORT"]
        ), patch.object(grinder.serial, "Serial", return_value=connection) as open_serial, patch.object(
            grinder.time, "time", side_effect=[100, 102]
        ), patch.object(grinder.time, "sleep", side_effect=[None, KeyboardInterrupt]), contextlib.redirect_stdout(io.StringIO()):
            grinder.main()
        open_serial.assert_called_once()
        self.assertEqual(open_serial.call_args.args[0], "TEST_PORT")
        self.arduino.write.assert_called_once()
        connection.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
