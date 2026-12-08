"""Small, independent test data factories."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from agent.agent import Car
from agent.models import AgentAttributes
from config.models import Config
from environment.environment import Track
from environment.models import TrackData
from neural_network.neural_network import FeedForwardNeuralNetwork


def open_track_pixels(shape: tuple[int, int]) -> NDArray[np.uint8]:
    pixels = np.full(shape, 255, dtype=np.uint8)
    pixels[0, :12] = np.arange(200, 212, dtype=np.uint8)
    return pixels


def make_car(location: tuple[float, float], hidden_size: int = 4) -> Car:
    attributes = AgentAttributes(
        mass=1000,
        top_speed=5,
        max_acceleration=2,
        max_braking=0.5,
        grip_strength=1,
        fuel_type="petrol",
        start_fuel_vol=100,
        max_steering_angle=30,
        wheel_base=2,
    )
    network = FeedForwardNeuralNetwork(9, hidden_size, 2, rng=np.random.default_rng(42))
    car = Car(attributes, network)
    car.update_coordinates(location)
    return car


def make_cache_track(*, wall: bool = False) -> Track:
    pixels = open_track_pixels((40, 40))
    if wall:
        pixels[22, 20] = 0
    return Track(TrackData(pixels=pixels))


def make_connectivity_pixels() -> NDArray[np.uint8]:
    pixels = np.zeros((7, 27), dtype=np.uint8)
    pixels[2:5, 1:26] = 255
    for index, marker in enumerate(range(200, 212)):
        pixels[2:5, 2 + index * 2] = marker
    return pixels


def make_run_config(tmp_path: Path, *, routes: bool = True, population: bool = True) -> Config:
    pixels = np.zeros((24, 64), dtype=np.uint8)
    pixels[3:21, 2:62] = 255
    for index, marker in enumerate(range(200, 212)):
        pixels[3:21, 4 + index * 5] = marker
    source = tmp_path / "source.bmp"
    Image.fromarray(pixels).save(source)
    return Config.model_validate({
        "environment": {"track_path": source},
        "simulation": {"population_size": 4, "generations": 2, "max_iterations": 7},
        "persistence": {
            "output_directory": tmp_path / "runs",
            "recording_interval": 3,
            "save_agent_routes": routes,
            "save_population": population,
        },
    })
