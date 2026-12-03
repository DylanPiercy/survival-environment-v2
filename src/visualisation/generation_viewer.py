"""Interactive generation navigation, track display and replay controls."""

from collections.abc import Sequence
from time import monotonic

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from environment.environment import Track
from persistence.models import AgentStatus, Frame, GenerationSummary
from persistence.run_reader import Replay, RunReader
from visualisation.statistics_renderer import GenerationCharts
from visualisation.track_renderer import TrackRenderer


class GenerationViewer(QWidget):
    """Display a current or historical generation with independent replay controls."""

    def __init__(self, reader: RunReader, track: Track) -> None:
        super().__init__()
        self.reader = reader
        self.summaries: list[GenerationSummary] = []
        self.live_frames: Sequence[Frame] = ()
        self.replay: Replay | None = None
        self.last_key: tuple[int, int, bool] | None = None
        self.last_chart_update = float("-inf")
        self.last_chart_key: tuple[int, int, bool] | None = None
        self._build_controls()
        self._build_plots(track)
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(100)
        self.play_timer.timeout.connect(self._advance_replay)
        self._connect_controls()

    def _build_controls(self) -> None:
        """Create generation, agent and replay controls."""
        self.layout_root = QVBoxLayout(self)
        nav = QHBoxLayout()
        self.previous = QPushButton("Previous")
        self.next = QPushButton("Next")
        self.generation = QComboBox()
        self.live = QCheckBox("Follow latest generation")
        self.live.setChecked(True)
        for widget in (
            QLabel("Generation:"),
            self.previous,
            self.generation,
            self.next,
            self.live,
        ):
            nav.addWidget(widget)
        nav.addStretch()
        self.layout_root.addLayout(nav)
        self.metrics = QLabel("Waiting for simulation data…")
        self.metrics.setWordWrap(True)
        self.metrics.setStyleSheet("font-size: 14px; font-weight: 600; padding: 8px;")
        self.layout_root.addWidget(self.metrics)
        controls = QHBoxLayout()
        self.agent_mode = QComboBox()
        self.agent_mode.addItems(
            ["Best agent", "Top 10 agents", "All agents", "Individual agent"]
        )
        self.agent_number = QSpinBox()
        self.agent_number.setRange(1, self.reader.config.simulation.population_size)
        self.agent_number.setEnabled(False)
        self.show_sensors = QCheckBox("Show sensors")
        self.show_routes = QCheckBox("Show routes")
        self.show_routes.setChecked(True)
        for widget in (
            QLabel("Display:"),
            self.agent_mode,
            QLabel("Agent:"),
            self.agent_number,
            self.show_routes,
            self.show_sensors,
        ):
            controls.addWidget(widget)
        controls.addStretch()
        self.layout_root.addLayout(controls)
        self.legend = QLabel(
            "Blue: Active / timed out    Red: Crashed    Green: Finished    Purple: Stationary"
        )
        self.layout_root.addWidget(self.legend)

    def _build_plots(self, track: Track) -> None:
        """Embed Matplotlib figures in a resizable side-by-side splitter."""
        track_figure = Figure(figsize=(8, 6), layout="constrained")
        self.track_canvas = FigureCanvasQTAgg(track_figure)
        self.track_renderer = TrackRenderer(track_figure, track)
        track_panel = QWidget()
        track_layout = QVBoxLayout(track_panel)
        track_layout.setContentsMargins(0, 0, 0, 0)
        track_layout.addWidget(NavigationToolbar2QT(self.track_canvas, track_panel))
        track_layout.addWidget(self.track_canvas, 1)
        charts_figure = Figure(figsize=(5, 6), layout="constrained")
        self.chart_canvas = FigureCanvasQTAgg(charts_figure)
        self.charts = GenerationCharts(charts_figure)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(track_panel)
        splitter.addWidget(self.chart_canvas)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        self.layout_root.addWidget(splitter, 1)
        replay_controls = QHBoxLayout()
        self.play = QPushButton("Play")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setEnabled(False)
        self.iteration_label = QLabel("Iteration: —")
        self.play.setEnabled(False)
        for widget in (self.play, self.slider, self.iteration_label):
            replay_controls.addWidget(widget, 1 if widget is self.slider else 0)
        self.layout_root.addLayout(replay_controls)

    def _connect_controls(self) -> None:
        """Connect user actions without interfering with live navigation."""
        self.previous.clicked.connect(lambda: self._navigate(-1))
        self.next.clicked.connect(lambda: self._navigate(1))
        self.generation.activated.connect(self._select_generation)
        self.live.toggled.connect(self._follow_changed)
        self.agent_mode.currentIndexChanged.connect(self._mode_changed)
        self.agent_number.valueChanged.connect(lambda _: self.render(force=True))
        self.show_routes.toggled.connect(lambda _: self.render(force=True))
        self.show_sensors.toggled.connect(lambda _: self.render(force=True))
        self.slider.valueChanged.connect(lambda _: self.render(force=True))
        self.play.clicked.connect(self._toggle_playback)

    def _navigate(self, offset: int) -> None:
        self.live.setChecked(False)
        index = max(
            0, min(self.generation.count() - 1, self.generation.currentIndex() + offset)
        )
        self.generation.setCurrentIndex(index)
        self._load_selection()

    def _select_generation(self, _: int) -> None:
        self.live.setChecked(False)
        self._load_selection()

    def _follow_changed(self, checked: bool) -> None:
        if checked and self.generation.count():
            self.generation.setCurrentIndex(self.generation.count() - 1)
            self._load_selection()

    def _mode_changed(self, mode: int) -> None:
        self.agent_number.setEnabled(mode == 3)
        self.show_sensors.setEnabled(mode in (0, 3))
        self.render(force=True)

    def update_data(
        self, summaries: list[GenerationSummary], live_frames: Sequence[Frame]
    ) -> None:
        """Refresh available generations and keep historical selections stable."""
        self.summaries = summaries
        self.live_frames = live_frames
        numbers = [item.generation for item in summaries]
        if live_frames and live_frames[-1].generation not in numbers:
            numbers.append(live_frames[-1].generation)
        old_selection = self.generation.currentData()
        old_numbers = [
            self.generation.itemData(index) for index in range(self.generation.count())
        ]
        changed = old_numbers != numbers
        if changed:
            self.generation.blockSignals(True)
            self.generation.clear()
            for number in numbers:
                self.generation.addItem(str(number), number)
            if numbers:
                selected = (
                    numbers[-1]
                    if self.live.isChecked() or old_selection not in numbers
                    else old_selection
                )
                self.generation.setCurrentIndex(numbers.index(selected))
            self.generation.blockSignals(False)
        selected = self.generation.currentData()
        newly_committed = (
            selected is not None
            and any(item.generation == selected for item in summaries)
            and (self.replay is None or self.replay.generation != selected)
        )
        if selected != old_selection or newly_committed:
            self._load_selection()
        else:
            self.previous.setEnabled(self.generation.currentIndex() > 0)
            self.next.setEnabled(
                self.generation.currentIndex() < self.generation.count() - 1
            )
            self.render()

    def _load_selection(self) -> None:
        """Load only the selected committed generation, or follow live frames."""
        self.play_timer.stop()
        self.play.setText("Play")
        selected = self.generation.currentData()
        if selected is None:
            return
        summary = next(
            (item for item in self.summaries if item.generation == selected), None
        )
        if summary is not None:
            if self.replay is None or self.replay.generation != selected:
                self.replay = self.reader.replay(int(selected))
            self.slider.blockSignals(True)
            self.slider.setRange(0, len(self.replay) - 1)
            self.slider.setValue(len(self.replay) - 1)
            self.slider.blockSignals(False)
            self.slider.setEnabled(len(self.replay) > 1)
            self.play.setEnabled(len(self.replay) > 1)
        else:
            self.replay = None
            self.slider.setEnabled(False)
            self.play.setEnabled(False)
        self.previous.setEnabled(self.generation.currentIndex() > 0)
        self.next.setEnabled(
            self.generation.currentIndex() < self.generation.count() - 1
        )
        self.render(force=True)

    def _selected_agents(self, frame: Frame) -> NDArray[np.intp]:
        """Return stable per-generation agent indices for the chosen display mode."""
        mode = self.agent_mode.currentIndex()
        if mode == 2:
            return np.arange(len(frame.fitness), dtype=np.intp)
        if mode == 3:
            return np.asarray(
                [min(self.agent_number.value() - 1, len(frame.fitness) - 1)],
                dtype=np.intp,
            )
        # Rank the final fitness during historical replay to avoid switching agents mid-replay.
        ranking = self.replay.fitness[-1] if self.replay is not None else frame.fitness
        return np.argsort(-ranking, kind="stable")[: 1 if mode == 0 else 10]

    def _routes(self, frame: Frame, agents: NDArray[np.intp]) -> Sequence | NDArray:
        """Return bounded display routes from sampled or live observations."""
        if not self.show_routes.isChecked():
            return ()
        if self.replay is not None:
            index = self.slider.value()
            if self.agent_mode.currentIndex() == 0 and index == len(self.replay) - 1:
                return (self.replay.best_route,)
            # Bound display work for dense population overlays, without dropping saved samples.
            if len(agents) > 10 and index > 300:
                sample_indices = np.linspace(0, index, 301, dtype=np.intp)
                return self.replay.positions[
                    sample_indices[:, None], agents[None, :], :
                ].transpose(1, 0, 2)
            return self.replay.routes(index, agents)
        if not self.live_frames:
            return ()
        frames = self.live_frames
        if len(agents) > 10 and len(frames) > 301:
            frames = [
                frames[int(index)]
                for index in np.linspace(0, len(frames) - 1, 301, dtype=np.intp)
            ]
        return np.stack([item.positions[agents] for item in frames]).transpose(1, 0, 2)

    def render(self, *, force: bool = False) -> None:
        """Refresh track and metrics, throttling more expensive chart redraws."""
        selected = self.generation.currentData()
        historical = self.replay is not None
        if historical:
            assert self.replay is not None
            frame = self.replay.frame(self.slider.value())
        elif self.live_frames and self.live_frames[-1].generation == selected:
            frame = self.live_frames[-1]
        else:
            return
        key = (frame.generation, frame.iteration, historical)
        new_frame = key != self.last_key
        if force or new_frame:
            self.last_key = key
            agents = self._selected_agents(frame)
            self.track_renderer.update(
                frame,
                agents,
                self._routes(frame, agents),
                show_sensors=self.show_sensors.isChecked(),
            )
            self.track_canvas.draw_idle()
            self.iteration_label.setText(
                f"Iteration: {frame.iteration} / {self.reader.config.simulation.max_iterations}"
            )
        now = monotonic()
        if force or (
            key != self.last_chart_key and now - self.last_chart_update >= 0.5
        ):
            self.last_chart_key = key
            counts = np.bincount(frame.statuses, minlength=4)
            self.metrics.setText(
                f"Highest fitness: {float(np.max(frame.fitness)):.3f}    "
                f"Average: {float(np.mean(frame.fitness)):.3f}    "
                f"Finished: {counts[AgentStatus.FINISHED]}    Crashed: {counts[AgentStatus.CRASHED]}    "
                f"Stationary: {counts[AgentStatus.STATIONARY]}    Active: {counts[AgentStatus.ACTIVE]}    "
                f"Elapsed: {frame.elapsed_seconds:.1f}s"
            )
            self.charts.update(frame)
            self.chart_canvas.draw_idle()
            self.last_chart_update = now

    def _toggle_playback(self) -> None:
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play.setText("Play")
            return
        if self.slider.value() == self.slider.maximum():
            self.slider.setValue(0)
        self.live.setChecked(False)
        self.play.setText("Pause replay")
        self.play_timer.start()

    def _advance_replay(self) -> None:
        if self.slider.value() >= self.slider.maximum():
            self.play_timer.stop()
            self.play.setText("Play")
        else:
            self.slider.setValue(self.slider.value() + 1)
