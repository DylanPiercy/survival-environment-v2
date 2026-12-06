"""Concrete exception types grouped by application responsibility."""

from exceptions.base import SEError


class ConfigurationError(SEError):
    """Configuration could not be read, parsed or validated."""


class TrackError(SEError):
    """A track could not be loaded or queried successfully."""


# REVIEW: Should this inherit from 2 exceptions?
class TrackValidationError(TrackError, ValueError):
    """Invalid track pixels or markers, compatible with Pydantic validators."""


class AgentError(SEError):
    """Invalid agent configuration or state."""


class SensorError(SEError):
    """Invalid sensor observation or pose."""


class NeuralNetworkError(SEError):
    """Invalid neural network architecture, activation or observation."""


class GeneticsError(SEError):
    """Invalid genetic algorithm parameters or population."""


class PhysicsError(SEError):
    """Invalid vehicle state or movement command."""


class SimulationError(SEError):
    """Invalid simulation state or failure during execution."""


class PersistenceError(SEError):
    """A saved run could not be read, written or exported."""


class VisualisationError(SEError):
    """Invalid data supplied to a visualisation or failure in the dashboard."""
