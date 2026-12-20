"""Command-line regression checks from the repository root."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from main import main
from vehicle_sim.integrators import euler_step


class TestCLI(unittest.TestCase):
    def test_selected_scenario(self):
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            main(["--scenario", "step", "--solver", "euler", "--dt", "0.02",
                  "--output", folder])
            path = Path(folder)
            self.assertEqual(len((path / "step_2deg.csv").read_text().splitlines()), 302)
            self.assertTrue((path / "step_2deg.png").is_file())
            self.assertEqual(len(list(path.iterdir())), 2)

    @patch("main.save_comparisons")
    def test_comparison_options(self, save):
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--scenario", "comparison", "--real-time", "--dt", "0.005",
                  "--solver", "euler"])
        opts = save.call_args.kwargs
        self.assertIs(opts["integrator"], euler_step)
        self.assertTrue(opts["real_time_execution"])
        self.assertEqual(opts["dt"], 0.005)

    def test_invalid_step(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main(["--dt", "0"])
        self.assertEqual(error.exception.code, 2)
