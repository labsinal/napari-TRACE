"""
npe2 plugin widget entry point for napari-TRACE.

Allows opening napari-TRACE directly from napari's Plugins menu in addition to
launching it standalone via ``napari-trace`` on the command line.
"""

from __future__ import annotations

import os
import subprocess
import sys

from qtpy.QtWidgets import (
    QFileDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout, QHBoxLayout,
    QWidget, QMessageBox,
)


class TraceLauncherWidget(QWidget):
    """Lightweight npe2 dock widget that launches a napari-TRACE curation session."""

    def __init__(self, napari_viewer=None, parent=None):
        super().__init__(parent)
        self.viewer = napari_viewer
        lay = QVBoxLayout(self)

        title = QLabel("<b>napari-TRACE — Tracking Review & Correction Engine</b>")
        title.setWordWrap(True)
        lay.addWidget(title)

        desc = QLabel(
            "Select an experiment (or previously curated) folder to open the "
            "full curation and statistics workspace."
        )
        desc.setWordWrap(True)
        lay.addWidget(desc)

        row = QHBoxLayout()
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Experiment folder...")
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse)
        row.addWidget(self.folder_edit, 1)
        row.addWidget(btn_browse)
        lay.addLayout(row)

        btn_launch = QPushButton("Launch napari-TRACE session")
        btn_launch.clicked.connect(self._launch)
        lay.addWidget(btn_launch)
        lay.addStretch(1)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select experiment folder")
        if folder:
            self.folder_edit.setText(folder)

    def _launch(self):
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            QMessageBox.warning(self, "napari-TRACE",
                                "Select a valid experiment folder first.")
            return
        subprocess.Popen([sys.executable, "-m", "curator.app", folder])
