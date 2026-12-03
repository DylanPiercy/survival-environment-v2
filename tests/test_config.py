"""Tests for configuration loading and validation."""

import tempfile
import unittest
from pathlib import Path

from config.loader import load_config
from config.models import Config


class ConfigTests(unittest.TestCase):
    """Verify defaults, validation and path resolution."""

    def test_defaults(self) -> None:
        config = Config()
        self.assertEqual(config.simulation.population_size, 500)
        self.assertEqual(config.neural_network.population_settings(), {
            "n_in": 8, "n_h": 16, "n_out": 4, "activation": "relu"
        })

    def test_supplied_yaml(self) -> None:
        path = Path(__file__).resolve().parents[1] / "config.yml"
        config = load_config(path)
        self.assertEqual(config.genetics.keep_percentage, 40)
        self.assertEqual(config.environment.track_path, path.parent / "main_test_track.bmp")

    def test_partial_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            path.write_text("simulation:\n  generations: 2\n", encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config.simulation.generations, 2)
            self.assertEqual(config.simulation.population_size, 500)

    def test_invalid_settings(self) -> None:
        cases = [
            "simulation:\n  population_size: 0\n",
            "simulation:\n  generations: true\n",
            "genetics:\n  crossover_rate: 1.1\n",
            "genetics:\n  keep_percentage: 0\n",
            "genetics:\n  mutation_intensity: .inf\n",
            "neural_network:\n  activation: unknown\n",
            "simulation:\n  typo: true\n",
            "[1, 2]",
            "simulation: [",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            for settings in cases:
                with self.subTest(settings=settings):
                    path.write_text(settings, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_config(Path(directory) / "missing.yml")

    def test_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            path.touch()
            self.assertEqual(load_config(path).simulation.generations, 20)


if __name__ == "__main__":
    unittest.main()
