"""Tests for agent.models.

Run with `uv run pytest tests/agent/test_models.py`.
"""

from __future__ import annotations

from agent.models import AgentState


def test_agent_states_do_not_share_mutable_defaults() -> None:
    first = AgentState(fuel_tank_volume=100)
    second = AgentState(fuel_tank_volume=100)
    first.checkpoints_passed.append(1)
    first.prev_location.append([1, 2])
    assert second.checkpoints_passed == []
    assert second.prev_location == []
