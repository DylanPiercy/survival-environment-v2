"""Single-window Qt simulation dashboard and worker lifecycle management."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing import get_context
from multiprocessing.process import BaseProcess
from pathlib import Path
from queue import Empty
from time import monotonic
from typing import Any

from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config.logger import SELogger
from config.models import Config
from environment.environment import Track
from persistence.models import Frame, GenerationSummary
from persistence.run_reader import RunReader
from persistence.run_writer import finish_run
from simulation.worker import worker_entry
from visualisation.generation_viewer import GenerationViewer
from visualisation.statistics_renderer import OverallCharts


class Dashboard(QMainWindow):
    """Host generation replay, overall charts, configuration and run controls."""

    def __init__(
        self,
        reader: RunReader,
        *,
        process: BaseProcess | None = None,
        pause: Any = None,
        stop: Any = None,
        snapshots: Any = None,
    ) -> None:
        super().__init__()
        self.reader = reader
        self.process = process
        self.pause_event = pause
        self.stop_event = stop
        self.snapshots = snapshots
        self.live_frames: deque[Frame] = deque(maxlen=1000)
        self.last_overall_update = float("-inf")
        self.last_overall_key: tuple = ()
        self.close_pending = False
        self.finalised = False
        self.export_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="run-export"
        )
        self.export_future: Future[Path] | None = None
        self.setWindowTitle(f"Survival Environment — {reader.path.name}")
        self.resize(1440, 900)
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(
            max(33, round(1000 / reader.config.visualisation.refresh_rate))
        )
        self.timer.timeout.connect(self.poll)

    def _build_ui(self) -> None:
        """Create the single window and its three tabs."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        header = QHBoxLayout()
        title = QLabel("Survival Environment")
        title.setStyleSheet("font-size: 22px; font-weight: 700;")
        self.status = QLabel("Opening run…")
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.status)
        root.addLayout(header)
        self.progress = QProgressBar()
        self.progress.setRange(0, self.reader.config.simulation.generations)
        self.progress.setFormat("Generations completed: %v / %m")
        root.addWidget(self.progress)
        self.tabs = QTabWidget()
        track = Track(self.reader.path / "track.bmp")
        self.generation_viewer = GenerationViewer(self.reader, track)
        self.tabs.addTab(self.generation_viewer, "Generation Viewer")
        overall_panel = QWidget()
        overall_layout = QVBoxLayout(overall_panel)
        self.overall_note = QLabel(
            "Completed generations; current generation shown provisionally when available."
        )
        overall_layout.addWidget(self.overall_note)
        overall_figure = Figure(figsize=(12, 7), layout="constrained")
        self.overall_canvas = FigureCanvasQTAgg(overall_figure)
        self.overall_charts = OverallCharts(overall_figure)
        overall_layout.addWidget(
            NavigationToolbar2QT(self.overall_canvas, overall_panel)
        )
        overall_layout.addWidget(self.overall_canvas, 1)
        self.tabs.addTab(overall_panel, "Overall Statistics")
        configuration = QPlainTextEdit(
            (self.reader.path / "config.yml").read_text(encoding="utf-8")
        )
        configuration.setReadOnly(True)
        self.tabs.addTab(configuration, "Configuration")
        root.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        path_label = QLabel(f"Run: {self.reader.path}")
        path_label.setTextInteractionFlags(
            path_label.textInteractionFlags()
            | Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.pause_button = QPushButton("Pause training")
        self.stop_button = QPushButton("Stop training")
        self.save_button = QPushButton("Save copy…")
        self.save_button.clicked.connect(self._export)
        self.pause_button.clicked.connect(self._toggle_pause)
        self.stop_button.clicked.connect(self._request_stop)
        self.pause_button.setEnabled(self.process is not None)
        self.stop_button.setEnabled(self.process is not None)
        footer.addWidget(path_label, 1)
        self.save_label = QLabel(
            "Autosaved per generation"
            if self.reader.config.persistence.enabled
            else "Temporary archive — save a copy to keep"
        )
        footer.addWidget(self.save_label)
        footer.addWidget(self.save_button)
        footer.addWidget(self.pause_button)
        footer.addWidget(self.stop_button)
        root.addLayout(footer)

    def start_polling(self) -> None:
        self.poll()
        self.timer.start()

    def _drain_snapshots(self) -> None:
        """Drain the bounded queue and retain only the current generation's trail."""
        if self.snapshots is None:
            return
        for _ in range(4):
            try:
                frame = self.snapshots.get_nowait()
            except Empty, EOFError, OSError:
                break
            if self.live_frames and frame.generation != self.live_frames[-1].generation:
                self.live_frames.clear()
            self.live_frames.append(frame)

    def poll(self) -> None:
        """Update the visible run without blocking on the simulation process."""
        try:
            self._check_export()
            self._drain_snapshots()
            metadata = self.reader.metadata()
            if (
                self.process is not None
                and not self.process.is_alive()
                and not self.finalised
            ):
                self.process.join(timeout=0)
                self.finalised = True
                if metadata.status == "running":
                    finish_run(
                        self.reader.path,
                        "interrupted",
                        f"Worker exited with code {self.process.exitcode}.",
                    )
                    metadata = self.reader.metadata()
            summaries = self.reader.summaries()
            latest = self.live_frames[-1] if self.live_frames else None
            if (
                latest is not None
                and summaries
                and latest.generation <= summaries[-1].generation
            ):
                self.live_frames.clear()
                latest = None
            self.generation_viewer.update_data(summaries, list(self.live_frames))
            self.progress.setValue(sum(not item.partial for item in summaries))
            self._refresh_overall(summaries, latest)
            active = self.process is not None and self.process.is_alive()
            stopping = active and self.stop_event.is_set()
            paused = active and self.pause_event.is_set()
            status = (
                "Stopping…"
                if stopping
                else "Paused"
                if paused
                else metadata.status.capitalize()
            )
            if metadata.status == "running" and self.process is None:
                status = "Archived as running (may have been interrupted)"
            if metadata.error:
                status += f" — {metadata.error}"
            self.status.setText(status)
            self.status.setToolTip(metadata.error or status)
            self.pause_button.setEnabled(active and not stopping)
            self.stop_button.setEnabled(active and not stopping)
            if self.close_pending and not active and self.export_future is None:
                self.close()
        except Exception as exc:
            self.status.setText(f"Dashboard read error: {exc}")
            self.status.setToolTip(str(exc))
            # Do not stop the worker for transient viewer/reader errors.
            if (
                self.close_pending
                and self.export_future is None
                and (self.process is None or not self.process.is_alive())
            ):
                self.close()

    def _refresh_overall(
        self, summaries: list[GenerationSummary], latest: Frame | None
    ) -> None:
        """Limit chart refreshes while displaying new completed or provisional data."""
        now = monotonic()
        key = (
            len(summaries),
            latest.generation if latest else 0,
            latest.iteration if latest else -1,
        )
        if key == self.last_overall_key:
            return
        if (
            len(summaries)
            == (self.last_overall_key[0] if self.last_overall_key else -1)
            and now - self.last_overall_update < 0.5
        ):
            return
        provisional = (
            GenerationSummary.from_frame(latest, partial=True)
            if latest is not None
            else None
        )
        self.overall_charts.update(summaries, provisional)
        self.overall_note.setText(
            "Current generation is provisional."
            if provisional is not None
            else "Showing saved generation statistics."
        )
        self.overall_canvas.draw_idle()
        self.last_overall_update = now
        self.last_overall_key = key

    def _export(self) -> None:
        """Export committed generations on a background thread, keeping the UI responsive."""
        parent = QFileDialog.getExistingDirectory(
            self, "Save run copy to directory", str(self.reader.path.parent)
        )
        if parent:
            self.save_button.setEnabled(False)
            self.save_label.setText("Saving committed generations…")
            self.export_future = self.export_pool.submit(
                self.reader.export, Path(parent)
            )

    def _check_export(self) -> None:
        if self.export_future is None or not self.export_future.done():
            return
        try:
            destination = self.export_future.result()
            self.save_label.setText(f"Saved copy: {destination.name}")
            self.save_label.setToolTip(str(destination))
        except Exception as exc:
            SELogger.error("Run export failed.")
            self.save_label.setText(f"Export failed: {exc}")
        finally:
            self.export_future = None
            self.save_button.setEnabled(True)

    def _toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_button.setText("Pause training")
        else:
            self.pause_event.set()
            self.pause_button.setText("Resume training")

    def _request_stop(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.status.setText("Stopping and saving…")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Cooperatively stop and save an active run before closing the window."""
        if self.process is not None and self.process.is_alive():
            if not self.close_pending:
                answer = QMessageBox.question(
                    self,
                    "Stop training?",
                    "Training is still running. Stop and save the current generation before closing?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer == QMessageBox.StandardButton.Yes:
                    self.close_pending = True
                    self._request_stop()
            event.ignore()
            return
        if self.export_future is not None:
            self.close_pending = True
            event.ignore()
            return
        self.timer.stop()
        self.export_pool.shutdown(wait=False)
        event.accept()


def launch_dashboard(path: Path, config: Config | None = None) -> None:
    """Open a saved run or spawn a new simulation and display its dashboard."""
    app = QApplication.instance() or QApplication([])
    reader = RunReader(path)
    if config is None:
        window = Dashboard(reader)
        window.show()
        window.start_polling()
        app.exec()
        return
    context = get_context("spawn")
    pause = context.Event()
    stop = context.Event()
    snapshots = context.Queue(maxsize=2)
    process = context.Process(
        target=worker_entry,
        args=(config.model_dump(mode="json"), str(path), pause, stop, snapshots),
        name="survival-environment-worker",
    )
    window = Dashboard(
        reader, process=process, pause=pause, stop=stop, snapshots=snapshots
    )
    process.start()
    try:
        window.show()
        window.start_polling()
        app.exec()
    finally:
        stop.set()
        pause.clear()
        # Drain while waiting, so queue shutdown cannot block the worker.
        while process.is_alive():
            try:
                snapshots.get(timeout=0.1)
            except Empty, EOFError, OSError:
                pass
            process.join(timeout=0.05)
        process.join()
        snapshots.close()
        snapshots.join_thread()
        if reader.metadata().status == "running":
            finish_run(
                path, "interrupted", f"Worker exited with code {process.exitcode}."
            )
