"""
Modular panel layout & collapsible section builders extracted from curator/ui.py.
"""

from __future__ import annotations

from magicgui.widgets import Container
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox, QGroupBox, QLabel, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

try:
    from superqt import QCollapsible
    _HAVE_COLLAPSIBLE = True
except Exception:
    _HAVE_COLLAPSIBLE = False


def make_section(title: str, widgets: list, refs: list, collapsed: bool = False) -> QWidget:
    """Wrap a list of magicgui widgets in a collapsible section (or QGroupBox fallback)."""
    inner = Container(widgets=widgets, labels=True)
    refs.append(inner)
    try:
        inner.native.layout().setContentsMargins(8, 6, 8, 6)
    except Exception:
        pass
    if _HAVE_COLLAPSIBLE:
        box = QCollapsible(title)
        box.addWidget(inner.native)
        try:
            box.toggleButton().setStyleSheet(
                "text-align:left; border:none; outline:none;"
                "font-weight:600; padding:4px 2px;")
            box.setDuration(120)
        except Exception:
            pass
        (box.collapse if collapsed else box.expand)(animate=False)
        return box
    gb = QGroupBox(title)
    lay = QVBoxLayout(gb)
    lay.setContentsMargins(8, 6, 8, 6)
    lay.addWidget(inner.native)
    return gb


def build_scrollable_panel(header_widget: QWidget, sections: list[QWidget],
                           extra_header_widgets: list[QWidget] | None = None,
                           min_width: int = 380) -> QScrollArea:
    """Assemble header + collapsible sections into a vertically scrollable dock widget."""
    host = QWidget()
    col = QVBoxLayout(host)
    col.setContentsMargins(4, 4, 4, 4)
    col.setSpacing(6)
    col.addWidget(header_widget)
    for w in (extra_header_widgets or []):
        col.addWidget(w)
    for box in sections:
        col.addWidget(box)
    col.addStretch(1)

    for lab in host.findChildren(QLabel):
        lab.setWordWrap(True)
        # magicgui gives QLabel horizontal Fixed policy, so a long status line
        # widens the dock's minimumSizeHint on Linux/real fonts even with
        # wordWrap=True. Ignoring horizontal hint on non-field-name labels lets
        # them wrap cleanly to the dock width without ever widening the column.
        if not lab.text().endswith(":"):
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
    for cb in host.findChildren(QComboBox):
        cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(8)
        cb.setSizePolicy(QSizePolicy.Ignored, cb.sizePolicy().verticalPolicy())

    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sc.setWidget(host)
    sc.setMinimumWidth(min_width)
    return sc
