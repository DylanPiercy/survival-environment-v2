"""Shared fixtures; mutable simulation data is fresh for each test."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
import pytest
from numpy.typing import NDArray

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
matplotlib.use("Agg")

from agent.agent import Car
from agent.models import AgentState
from config.logger import SELogger
from config.models import Config, SimulationConfig
from environment.environment import Track
from environment.models import TrackData
from persistence.run_reader import RunReader
from persistence.run_writer import create_run
from simulation.worker import execute_run
from tests.factories import make_car, make_run_config, open_track_pixels

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication


@pytest.fixture
def fractional_track() -> Track:
    pixels = open_track_pixels((40, 40))
    pixels[12, 10] = 0
    return Track(TrackData(pixels=pixels))


@pytest.fixture
def fractional_car() -> Car:
    return make_car((5.0, 5.0))


@pytest.fixture
def control_track() -> Track:
    pixels = open_track_pixels((50, 50))
    pixels[20, 25] = 4
    pixels[23, 20] = 0
    return Track(TrackData(pixels=pixels))


@pytest.fixture
def control_car() -> Car:
    return make_car((20, 20))


@pytest.fixture
def surface_pixels() -> NDArray[np.uint8]:
    pixels = np.full((5, 14), 255, dtype=np.uint8)
    pixels[2, 1:13] = np.arange(200, 212, dtype=np.uint8)
    pixels[1, 6] = 0
    pixels[4, 1:5] = [1, 2, 3, 4]
    return pixels


@pytest.fixture
def surface_track(surface_pixels: NDArray[np.uint8]) -> Track:
    return Track(TrackData(pixels=surface_pixels))


@pytest.fixture
def winding_track() -> Track:
    pixels = np.zeros((21, 17), dtype=np.uint8)
    pixels[2, 2:15] = 255
    pixels[2:9, 14] = 255
    pixels[8, 2:15] = 255
    pixels[2, 2] = 200
    pixels[8:19, 2] = np.arange(201, 212, dtype=np.uint8)
    return Track(TrackData(pixels=pixels))


@pytest.fixture
def agent_state() -> AgentState:
    return AgentState(fuel_tank_volume=100)


@pytest.fixture
def ranked_population() -> list[Car]:
    population = [make_car((1, 2), hidden_size=16) for _ in range(4)]
    for index, car in enumerate(population):
        car.attributes.mass = 1000 + index * 100
        car.state.fitness = float(index)
        for parameter in car.brain.weights + car.brain.bias:
            parameter.fill(index - 2.0)
    return population


@pytest.fixture
def heading_track() -> Track:
    pixels = open_track_pixels((501, 501))
    pixels[255, 250] = 0
    pixels[250, 240] = 0
    return Track(TrackData(pixels=pixels))


@pytest.fixture
def heading_location() -> list[int]:
    return [250, 250]


@pytest.fixture
def stationary_settings() -> SimulationConfig:
    return SimulationConfig(stationary_iterations=5, stationary_distance=1.0)


@pytest.fixture
def render_track_fixture() -> Track:
    pixels = np.full((6, 14), 255, dtype=np.uint8)
    pixels[0, :] = 0
    pixels[2, :12] = np.arange(200, 212, dtype=np.uint8)
    return Track(TrackData(pixels=pixels))


@pytest.fixture
def run_config(tmp_path: Path) -> Config:
    return make_run_config(tmp_path)


@pytest.fixture
def completed_run(run_config: Config) -> RunReader:
    path = create_run(run_config)
    execute_run(run_config, path, Event(), Event())
    return RunReader(path)


@pytest.fixture
def log_output() -> Iterator[StringIO]:
    logger = logging.getLogger(SELogger.LOGGER_NAME)
    handlers = logger.handlers[:]
    level, propagate = logger.level, logger.propagate
    logger.handlers = []
    output = StringIO()
    try:
        SELogger.configure(colour=False, stream=output)
        yield output
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate
        output.close()


@pytest.fixture(scope="session")
def qt_application() -> QApplication:
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "integration: exercises multiple application components")
