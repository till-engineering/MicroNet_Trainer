"""Fenster des Label-Tools (PySide6). Logik: core.py."""

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QGraphicsEllipseItem, QGraphicsPathItem,
                               QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QSlider, QSplitter, QToolButton, QVBoxLayout, QWidget)

import core

MIN_ZOOM_OF_FIT = 0.5           # kleinste Zoomstufe, relativ zum eingepassten Bild
MAX_ZOOM = 40.0                 # Bildschirmpixel je Bildpixel

HELP = """
<h3>Werkzeuge</h3><table cellpadding="3">
<tr><td><b>B</b></td><td>Pinsel: links malen, rechts radieren</td></tr>
<tr><td><b>E</b></td><td>Radierer</td></tr>
<tr><td><b>D</b></td><td>Pore löschen: Klick entfernt eine ganze Pore</td></tr>
<tr><td><b>P</b></td><td>Polygon: Punkte setzen, Doppelklick oder Enter füllt (mit Shift: radiert),
Rechtsklick nimmt den letzten Punkt zurück, Esc bricht ab</td></tr>
<tr><td><b>Strg + Mausrad</b>, <b>[ ]</b></td><td>Pinselgröße</td></tr></table>
<h3>Ansicht</h3><table cellpadding="3">
<tr><td><b>Mausrad</b></td><td>Zoom auf die Stelle unter der Maus</td></tr>
<tr><td><b>Leertaste</b> oder <b>mittlere Maustaste</b> + ziehen</td><td>Bild verschieben</td></tr>
<tr><td><b>F</b> / <b>1</b></td><td>Bild einpassen / 100 %</td></tr>
<tr><td><b>M</b> / <b>H</b></td><td>Maske / Wahrscheinlichkeit ein- und ausblenden</td></tr></table>
<h3>Maske und Fenster</h3><table cellpadding="3">
<tr><td><b>Strg + Z</b> / <b>Strg + Y</b></td><td>rückgängig / wiederholen</td></tr>
<tr><td><b>C</b> / <b>R</b></td><td>Maske leeren / Vorschlag des Modells neu holen</td></tr>
<tr><td><b>Enter</b></td><td>speichern und zum nächsten offenen Fenster</td></tr>
<tr><td><b>N</b> / <b>V</b></td><td>nächstes offenes / vorheriges Fenster, ohne zu speichern</td></tr></table>
<p>Fenster mit ✓ sind gespeichert. Anklicken lädt deine gespeicherte Maske zum Weiterbearbeiten.</p>
"""


def qimage(array: np.ndarray) -> QImage:
    array = np.ascontiguousarray(array)
    height, width = array.shape[:2]
    fmt = QImage.Format_RGBA8888 if array.shape[2] == 4 else QImage.Format_RGB888
    return QImage(array.data, width, height, array.strides[0], fmt).copy()


# ---------------------------------------------------------------- Hintergrund

class Cancelled(Exception):
    pass


class OpenWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, settings, model, source, threshold):
        super().__init__()
        self.args = settings, model, source, threshold
        self.cancelled = False          # True: hört nach der aktuellen Kachel auf

    def _report(self, index, total, text):
        if self.cancelled:
            raise Cancelled
        self.progress.emit(index, total, text)

    def run(self):
        try:
            settings, model, source, threshold = self.args
            self.done.emit(core.open_source(settings, model, source, threshold, self._report))
        except Cancelled:
            pass
        except Exception as error:      # noqa: BLE001 – jede Meldung soll im Fenster ankommen
            self.failed.emit(f"{type(error).__name__}: {error}")


# ---------------------------------------------------------------- Übersicht

class Overview(QWidget):
    """Verkleinerte Aufnahme mit Vorschlägen (gelb), gelabelten (grün) und aktuellem Fenster (rot)."""

    clicked = Signal(int, int)      # y, x in voller Auflösung

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(220)
        self.pixmap = None
        self.factor = 1.0
        self.proposals, self.labeled, self.current = [], [], None

    def set_image(self, rgb: np.ndarray, factor: float):
        self.pixmap, self.factor = QPixmap.fromImage(qimage(rgb)), factor
        self.update()

    def clear(self):
        self.pixmap = None
        self.set_windows([], [], None)

    def set_windows(self, proposals, labeled, current):
        self.proposals, self.labeled, self.current = proposals, labeled, current
        self.update()

    def _frame(self) -> tuple[float, float, float]:
        scale = min(self.width() / self.pixmap.width(), self.height() / self.pixmap.height())
        return (scale, (self.width() - self.pixmap.width() * scale) / 2,
                (self.height() - self.pixmap.height() * scale) / 2)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(40, 40, 40))
        if self.pixmap is None:
            return
        scale, ox, oy = self._frame()
        painter.drawPixmap(QRectF(ox, oy, self.pixmap.width() * scale, self.pixmap.height() * scale),
                           self.pixmap, QRectF(self.pixmap.rect()))
        f = scale / self.factor

        def rect(w):
            return QRectF(ox + w.x * f, oy + w.y * f, max(w.width * f, 2), max(w.height * f, 2))

        painter.setPen(QPen(QColor(255, 210, 0), 1))
        for w in self.proposals:
            painter.drawRect(rect(w))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(0, 200, 80, 120))
        for w in self.labeled:
            painter.drawRect(rect(w))
        if self.current is not None:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(255, 40, 40), 2))
            painter.drawRect(rect(self.current))

    def mousePressEvent(self, event):
        if self.pixmap is None or event.button() != Qt.LeftButton:
            return
        scale, ox, oy = self._frame()
        x = (event.position().x() - ox) / scale * self.factor
        y = (event.position().y() - oy) / scale * self.factor
        if 0 <= x < self.pixmap.width() * self.factor and 0 <= y < self.pixmap.height() * self.factor:
            self.clicked.emit(int(y), int(x))


# ---------------------------------------------------------------- Zeichenfläche

class Canvas(QGraphicsView):
    """Ein Fenster: Bild, Maske (halbtransparent, Rand deckend), optional Wahrscheinlichkeit."""

    changed = Signal()              # Maske geändert
    radius_changed = Signal(int)
    zoomed = Signal(float)          # Bildschirmpixel je Bildpixel
    hover = Signal(str)

    mask = None                     # schon vor __init__ gesetzt: Qt kann resizeEvent früh auslösen
    _fitted = False

    def __init__(self, settings: dict):
        super().__init__()
        self.settings = settings
        self.setScene(QGraphicsScene(self))
        self.image_item = QGraphicsPixmapItem()
        self.heat_item = QGraphicsPixmapItem()
        self.mask_item = QGraphicsPixmapItem()
        self.path_item = QGraphicsPathItem()
        self.cursor_item = QGraphicsEllipseItem()
        for z, item in enumerate((self.image_item, self.heat_item, self.mask_item, self.path_item, self.cursor_item)):
            item.setZValue(z)
            self.scene().addItem(item)
        pen = QPen(QColor(255, 255, 255), 1)
        pen.setCosmetic(True)
        self.cursor_item.setPen(pen)
        pen = QPen(QColor(255, 80, 200), 1.5)
        pen.setCosmetic(True)
        self.path_item.setPen(pen)
        self.heat_item.setVisible(False)
        # Zoom und Verschieben rechnet zoom_at / mouseMoveEvent selbst. AnchorUnderMouse von Qt geht hier nicht:
        # es merkt sich die Mausposition in QGraphicsView.mouseMoveEvent, das diese Klasse ersetzt.
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QColor(30, 30, 30))
        self.setFocusPolicy(Qt.StrongFocus)

        self.mask = None            # (H, W) uint8 0 / 1
        self.prob = None            # (H, W) uint8 0..255 oder None
        self.tool = "brush"
        self.radius = settings["brush"]["radius_px"]
        self.polygon: list[tuple[int, int]] = []
        self.undo_stack, self.redo_stack = [], []
        self._stroke = None         # (Wert, letzter Punkt)
        self._pan = None            # (Mausposition, Scrollwerte) beim Start des Verschiebens
        self._space = False
        self._fitted = True         # Bild ist eingepasst -> bei neuer Fenstergröße wieder einpassen
        self._fit_scale = 1.0
        self._cursor_pixel = None

    # --- Inhalt
    def set_window(self, rgb8: np.ndarray, mask: np.ndarray, prob: np.ndarray | None):
        self.mask, self.prob = mask.astype(np.uint8), prob
        self._stroke = None
        self.image_item.setPixmap(QPixmap.fromImage(qimage(rgb8)))
        if prob is not None:
            heat = cv2.cvtColor(cv2.applyColorMap(np.ascontiguousarray(prob), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            alpha = np.where(prob >= 25, 150, 0).astype(np.uint8)
            self.heat_item.setPixmap(QPixmap.fromImage(qimage(np.dstack([heat, alpha]))))
        else:
            self.heat_item.setPixmap(QPixmap())
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.polygon.clear()
        self._update_path()
        self.render_mask()
        # viel Platz um das Bild: so lässt sich auch am Rand auf den Punkt unter der Maus zoomen
        height, width = rgb8.shape[:2]
        margin = 4 * max(height, width)
        self.setSceneRect(QRectF(-margin, -margin, width + 2 * margin, height + 2 * margin))
        self.fit()

    def clear(self):
        """Kein Fenster offen."""
        self.mask = self.prob = None
        self._stroke = None
        for item in (self.image_item, self.heat_item, self.mask_item):
            item.setPixmap(QPixmap())
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.cancel_polygon()
        self.cursor_item.setVisible(False)

    # --- Zoom
    def _scale(self) -> float:
        return self.transform().m11()

    def fit(self):
        if self.mask is None:
            return
        self.fitInView(QRectF(0, 0, self.mask.shape[1], self.mask.shape[0]), Qt.KeepAspectRatio)
        self._fitted, self._fit_scale = True, self._scale()
        self.zoomed.emit(self._scale())

    def zoom_at(self, position: QPointF, scale: float):
        """Auf `scale` zoomen; der Bildpunkt unter `position` (Pixel der Ansicht) bleibt an seiner Stelle."""
        if self.mask is None:
            return
        old = self._scale()
        new = float(np.clip(scale, min(MIN_ZOOM_OF_FIT * self._fit_scale, 1.0), max(MAX_ZOOM, self._fit_scale)))
        if abs(new / old - 1) < 1e-6:
            return
        before = self.viewportTransform()
        x, y = (position.x() - before.dx()) / before.m11(), (position.y() - before.dy()) / before.m22()
        self.scale(new / old, new / old)
        after = self.viewportTransform().map(QPointF(x, y))         # dort liegt der Punkt jetzt: zurückschieben
        horizontal, vertical = self.horizontalScrollBar(), self.verticalScrollBar()
        horizontal.setValue(horizontal.value() + round(after.x() - position.x()))
        vertical.setValue(vertical.value() + round(after.y() - position.y()))
        self._fitted = False
        self.zoomed.emit(new)

    def zoom_100(self):
        """100 %, auf die Maus zentriert, wenn sie über dem Bild ist, sonst auf die Mitte."""
        position = self.viewport().mapFromGlobal(QCursor.pos())
        if not self.viewport().rect().contains(position):
            position = self.viewport().rect().center()
        self.zoom_at(QPointF(position), 1.0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def set_mask(self, mask: np.ndarray, undoable: bool = True):
        if undoable:
            self.push_undo()
        self.mask = mask.astype(np.uint8)
        self.render_mask()
        self.changed.emit()

    def render_mask(self):
        if self.mask is None:
            return
        color = self.settings["display"]["mask_color"]
        alpha = int(255 * self.settings["display"]["mask_opacity"])
        filled = self.mask > 0
        edge = filled & (cv2.erode(self.mask, np.ones((3, 3), np.uint8)) == 0)
        rgba = np.zeros((*self.mask.shape, 4), np.uint8)
        rgba[filled] = (*color, alpha)
        rgba[edge] = (*color, 255)
        self.mask_item.setPixmap(QPixmap.fromImage(qimage(rgba)))

    # --- Rückgängig
    def push_undo(self):
        self.undo_stack.append(self.mask.copy())
        del self.undo_stack[:-self.settings["brush"]["undo_steps"]]
        self.redo_stack.clear()

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.mask)
            self.mask = self.undo_stack.pop()
            self.render_mask()
            self.changed.emit()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.mask)
            self.mask = self.redo_stack.pop()
            self.render_mask()
            self.changed.emit()

    # --- Werkzeuge
    def set_tool(self, tool: str):
        self.tool = tool
        if tool != "polygon":
            self.cancel_polygon()
        self._update_cursor(None)

    def set_radius(self, radius: int):
        self.radius = int(np.clip(radius, 1, self.settings["brush"]["max_radius_px"]))
        self._update_cursor(None)
        self.radius_changed.emit(self.radius)

    def _pixel(self, event) -> tuple[int, int]:
        point = self.mapToScene(event.position().toPoint())
        return int(np.floor(point.y())), int(np.floor(point.x()))

    def _inside(self, y: int, x: int) -> bool:
        return self.mask is not None and 0 <= y < self.mask.shape[0] and 0 <= x < self.mask.shape[1]

    def _paint(self, y: int, x: int, value: int):
        last = self._stroke[1] if self._stroke else (y, x)
        cv2.line(self.mask, (last[1], last[0]), (x, y), value, thickness=2 * self.radius + 1)
        cv2.circle(self.mask, (x, y), self.radius, value, thickness=-1)
        self._stroke = (value, (y, x))
        self.render_mask()

    def _delete_pore(self, y: int, x: int):
        if not self._inside(y, x) or not self.mask[y, x]:
            return
        _, labels = cv2.connectedComponents(self.mask, connectivity=8)
        mask = self.mask.copy()
        mask[labels == labels[y, x]] = 0
        self.set_mask(mask)

    def close_polygon(self, erase: bool = False):
        if len(self.polygon) >= 3:
            mask = self.mask.copy()
            points = np.array([(x, y) for y, x in self.polygon], np.int32)
            cv2.fillPoly(mask, [points], 0 if erase else 1)
            self.set_mask(mask)
        self.cancel_polygon()

    def cancel_polygon(self):
        self.polygon.clear()
        self._update_path()

    def _update_path(self, extra=None):
        path = QPainterPath()
        points = self.polygon + ([extra] if extra and self.polygon else [])
        for i, (y, x) in enumerate(points):
            (path.moveTo if i == 0 else path.lineTo)(QPointF(x + 0.5, y + 0.5))
        self.path_item.setPath(path)

    def _update_cursor(self, pixel):
        if pixel is not None:
            self._cursor_pixel = pixel
        pixel = self._cursor_pixel
        show = pixel is not None and self.mask is not None and self.tool in ("brush", "eraser")
        self.cursor_item.setVisible(show)
        if show:
            y, x = pixel
            r = self.radius + 0.5
            self.cursor_item.setRect(QRectF(x + 0.5 - r, y + 0.5 - r, 2 * r, 2 * r))

    # --- Maus und Tasten
    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        event.accept()
        if not steps or self._pan is not None:
            return
        if event.modifiers() & Qt.ControlModifier:
            self.set_radius(self.radius + int(np.sign(steps)) * max(1, self.radius // 5))
        else:
            self.zoom_at(event.position(), self._scale() * 1.25 ** steps)

    def mousePressEvent(self, event):
        if self.mask is None:
            return
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self._space):
            self._pan = event.position(), self.horizontalScrollBar().value(), self.verticalScrollBar().value()
            self.setCursor(Qt.ClosedHandCursor)
            return
        y, x = self._pixel(event)
        left, right = event.button() == Qt.LeftButton, event.button() == Qt.RightButton
        if self.tool in ("brush", "eraser") and (left or right) and self._inside(y, x):
            value = 1 if (self.tool == "brush" and left) else 0
            self.push_undo()
            self._stroke = None
            self._paint(y, x, value)
        elif self.tool == "delete" and left:
            self._delete_pore(y, x)
        elif self.tool == "polygon":
            if left and self._inside(y, x):
                self.polygon.append((y, x))
            elif right and self.polygon:
                self.polygon.pop()
            self._update_path((y, x))

    def mouseMoveEvent(self, event):
        if self._pan is not None:
            start, horizontal, vertical = self._pan
            delta = event.position() - start
            self.horizontalScrollBar().setValue(horizontal - round(delta.x()))
            self.verticalScrollBar().setValue(vertical - round(delta.y()))
            self._fitted = False
            return
        if self.mask is None:
            return
        y, x = self._pixel(event)
        self._update_cursor((y, x))
        if self._stroke is not None and event.buttons() & (Qt.LeftButton | Qt.RightButton):
            self._paint(int(np.clip(y, 0, self.mask.shape[0] - 1)), int(np.clip(x, 0, self.mask.shape[1] - 1)),
                        self._stroke[0])
        if self.tool == "polygon":
            self._update_path((y, x))
        if self._inside(y, x):
            prob = f"   Wahrscheinlichkeit {self.prob[y, x] / 255:.2f}" if self.prob is not None else ""
            self.hover.emit(f"Pixel y {y}, x {x}{prob}")

    def mouseReleaseEvent(self, event):
        if self._pan is not None:
            self._pan = None
            self.setCursor(Qt.OpenHandCursor if self._space else Qt.ArrowCursor)
            return
        if self._stroke is not None:
            self._stroke = None
            self.changed.emit()

    def mouseDoubleClickEvent(self, event):
        if self.tool == "polygon" and event.button() == Qt.LeftButton:
            self.close_polygon(bool(event.modifiers() & Qt.ShiftModifier))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        elif event.key() == Qt.Key_Escape:
            self.cancel_polygon()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space = False
            self.setCursor(Qt.ArrowCursor)
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._space = False             # sonst bleibt die Leertaste nach einem Dialog "gedrückt"
        self.setCursor(Qt.ArrowCursor)
        super().focusOutEvent(event)

    def leaveEvent(self, event):
        self._cursor_pixel = None
        self.cursor_item.setVisible(False)
        super().leaveEvent(event)


# ---------------------------------------------------------------- Hauptfenster

class MainWindow(QMainWindow):
    def __init__(self, settings: dict):
        super().__init__()
        self.settings = settings
        self.model = core.Model(settings["paths"]["model"], settings)
        self.threshold = self.model.threshold
        self.opened: core.Opened | None = None
        self.windows: list[core.Window] = []    # Zeilen der Liste: Vorschläge, dann früher gespeicherte Fenster
        self.saved: set[int] = set()            # id() der gespeicherten Fenster aus self.windows
        self.current: core.Window | None = None
        self.proposal = None                    # Vorschlag des Modells bei der aktuellen Schwelle
        self.initial = None                     # Stand beim Öffnen bzw. letzten Speichern (Vergleich für dirty)
        self.loaded = False                     # die Maske stammt aus der gespeicherten Datei
        self.dirty = False
        self.worker = None
        self.rng = np.random.default_rng()
        self.setWindowTitle("MicroNet Label-Tool")
        self.resize(1500, 950)
        self._build()
        self._shortcuts()
        self._fill_sources()

    # --- Aufbau
    def _build(self):
        left = QWidget()
        lay = QVBoxLayout(left)
        self.model_label = QLabel(f"Modell: {self.model.name}")
        self.model_label.setWordWrap(True)
        if not self.model.available:
            self.model_label.setText(f"Modell: keins in {self.settings['paths']['model']} – Vorschläge zufällig, "
                                     f"Masken starten leer")
        self.sources = QComboBox()
        self.open_button = QPushButton("Aufnahme öffnen")
        self.open_button.clicked.connect(lambda: self.open_source())
        self.progress = QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setFormat("")
        self.overview = Overview()
        self.overview.clicked.connect(self.manual_window)
        self.count_label = QLabel("Fenster:")
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._row_changed)
        lay.addWidget(self.model_label)
        lay.addWidget(QLabel("Aufnahme (Ordner input):"))
        lay.addWidget(self.sources)
        lay.addWidget(self.open_button)
        lay.addWidget(self.progress)
        lay.addWidget(QLabel("Übersicht – Klick wählt ein eigenes Fenster:"))
        lay.addWidget(self.overview, 2)
        lay.addWidget(self.count_label)
        lay.addWidget(self.list, 3)

        # oben: Werkzeuge und Ansicht
        top = QHBoxLayout()
        self.tools = QButtonGroup(self)
        for key, text, tip in (("brush", "Pinsel (B)", "links malen, rechts radieren"),
                               ("eraser", "Radierer (E)", "radieren"),
                               ("delete", "Pore löschen (D)", "Klick entfernt eine ganze Pore"),
                               ("polygon", "Polygon (P)", "Punkte setzen, Doppelklick/Enter füllt, Shift = radieren")):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.setCheckable(True)
            button.setProperty("tool", key)
            self.tools.addButton(button)
            top.addWidget(button)
        self.tools.buttons()[0].setChecked(True)
        self.tools.buttonClicked.connect(lambda b: self.canvas.set_tool(b.property("tool")))
        top.addSpacing(12)
        self.radius_label = QLabel()
        self.radius_label.setMinimumWidth(75)
        self.radius = QSlider(Qt.Horizontal)
        self.radius.setRange(1, self.settings["brush"]["max_radius_px"])
        self.radius.setFixedWidth(110)
        self.radius.setToolTip("Pinselradius in Bildpixeln (Strg + Mausrad oder [ ])")
        top.addWidget(self.radius_label)
        top.addWidget(self.radius)
        top.addSpacing(12)
        self.threshold_label = QLabel()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1, 99)
        self.slider.setValue(round(self.threshold * 100))
        self.slider.setFixedWidth(140)
        self.slider.setEnabled(self.model.available)
        self.slider.setToolTip("Schwelle des Modell-Vorschlags; eine schon bearbeitete Maske bleibt unverändert")
        top.addWidget(self.threshold_label)
        top.addWidget(self.slider)
        top.addSpacing(12)
        self.show_mask = QCheckBox("Maske (M)")
        self.show_mask.setChecked(True)
        self.show_heat = QCheckBox("Wahrscheinlichkeit (H)")
        self.show_heat.setEnabled(self.model.available)
        top.addWidget(self.show_mask)
        top.addWidget(self.show_heat)
        top.addStretch(1)
        for text, slot in (("Einpassen (F)", lambda: self.canvas.fit()), ("Hilfe (F1)", lambda: self.show_help())):
            top.addWidget(self._button(text, slot))

        # unten: Maske links, Fensterwechsel rechts
        bottom = QHBoxLayout()
        for text, slot in (("Rückgängig", lambda: self.canvas.undo()), ("Wiederholen", lambda: self.canvas.redo()),
                           ("Leeren (C)", lambda: self.clear_mask()), ("Vorschlag neu (R)", lambda: self.reset_mask())):
            bottom.addWidget(self._button(text, slot))
        bottom.addStretch(1)
        for text, slot in (("‹ Vorheriges (V)", lambda: self.previous()), ("Überspringen (N) ›", lambda: self.skip())):
            bottom.addWidget(self._button(text, slot))
        save = self._button("Speichern + weiter (Enter)", lambda: self.save())
        save.setStyleSheet("font-weight: bold; padding: 6px 16px")
        bottom.addWidget(save)

        self.canvas = Canvas(self.settings)
        self.canvas.changed.connect(self._canvas_changed)
        self.canvas.radius_changed.connect(self._radius_changed)
        self.canvas.hover.connect(lambda text: self.statusBar().showMessage(text))
        self.zoom_label = QLabel()
        self.canvas.zoomed.connect(lambda scale: self.zoom_label.setText(f"Zoom {100 * scale:.0f} %"))
        self.statusBar().addPermanentWidget(self.zoom_label)
        self.radius.setValue(self.canvas.radius)
        self.radius.valueChanged.connect(self.canvas.set_radius)
        self._radius_changed(self.canvas.radius)
        self.show_mask.toggled.connect(lambda on: self.canvas.mask_item.setVisible(on))
        self.show_heat.toggled.connect(lambda on: self.canvas.heat_item.setVisible(on))
        self.slider.valueChanged.connect(self._threshold_changed)
        self.threshold_label.setText(f"Schwelle {self.threshold:.2f}")
        self.info = QLabel("Links eine Aufnahme öffnen.")

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.addLayout(top)
        rlay.addWidget(self.info)
        rlay.addWidget(self.canvas, 1)
        rlay.addLayout(bottom)

        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([380, 1120])
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        # Nur die Zeichenfläche bekommt Tasten: sonst löst die Leertaste den zuletzt geklickten Knopf aus
        for kind in (QPushButton, QToolButton, QCheckBox, QSlider, QComboBox, QListWidget):
            for widget in splitter.findChildren(kind):
                widget.setFocusPolicy(Qt.NoFocus)
        self.canvas.setFocus()

    @staticmethod
    def _button(text: str, slot) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(slot)            # slot ohne Argumente (lambda), clicked(bool) wird verworfen
        return button

    def _shortcuts(self):
        def key(sequence, slot):
            QShortcut(QKeySequence(sequence), self, activated=slot)

        for sequence, tool in (("B", "brush"), ("E", "eraser"), ("D", "delete"), ("P", "polygon")):
            key(sequence, lambda t=tool: self._select_tool(t))
        key("Ctrl+Z", self.canvas.undo)
        key("Ctrl+Y", self.canvas.redo)
        key("M", self.show_mask.toggle)
        key("H", lambda: self.show_heat.isEnabled() and self.show_heat.toggle())
        key("F", self.canvas.fit)
        key("1", self.canvas.zoom_100)
        key("F1", self.show_help)
        key("C", self.clear_mask)
        key("R", lambda: self.reset_mask())
        key("N", self.skip)
        key("V", self.previous)
        key("[", lambda: self.radius.setValue(self.radius.value() - max(1, self.radius.value() // 5)))
        key("]", lambda: self.radius.setValue(self.radius.value() + max(1, self.radius.value() // 5)))
        for sequence in ("Return", "Enter"):
            key(sequence, self._enter)
        key("Shift+Return", lambda: self.canvas.close_polygon(erase=True))

    def show_help(self):
        box = QMessageBox(self)
        box.setWindowTitle("Hilfe")
        box.setTextFormat(Qt.RichText)
        box.setText(HELP)
        box.exec()

    def _select_tool(self, tool: str):
        for button in self.tools.buttons():
            button.setChecked(button.property("tool") == tool)
        self.canvas.set_tool(tool)

    def _radius_changed(self, radius: int):
        self.radius_label.setText(f"Pinsel {radius} px")
        self.radius.blockSignals(True)
        self.radius.setValue(radius)
        self.radius.blockSignals(False)

    def _fill_sources(self):
        files = core.find_inputs(self.settings["paths"]["input"])
        self.source_files = files
        self.sources.addItems([p.name for p in files])
        self.open_button.setEnabled(bool(files))
        if not files:
            self.progress.setFormat(f"keine Aufnahmen in {self.settings['paths']['input']}")

    # --- Aufnahme öffnen
    def open_source(self):
        if not self._may_leave():
            return
        source = self.source_files[self.sources.currentIndex()]
        self._close_source()
        self.open_button.setEnabled(False)
        self.progress.setRange(0, 0)
        self.worker = OpenWorker(self.settings, self.model, source, self.model.threshold)
        self.worker.progress.connect(self._progress)
        self.worker.done.connect(self._opened)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _close_source(self):
        """Alte Aufnahme schließen, damit während des Ladens nichts daran geändert wird."""
        self.opened = self.current = self.proposal = self.initial = None
        self.dirty = False
        self.windows = []
        self.saved.clear()
        self.list.blockSignals(True)
        self.list.clear()
        self.list.blockSignals(False)
        self.canvas.clear()
        self.overview.clear()
        self.info.setText("Aufnahme wird geladen …")
        self.count_label.setText("Fenster:")

    def _progress(self, index: int, total: int, text: str):
        if total > 1:
            self.progress.setRange(0, total)
            self.progress.setValue(index)
        self.progress.setFormat(text)

    def _failed(self, message: str):
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setFormat("Fehler")
        self.info.setText("Die Aufnahme konnte nicht geöffnet werden.")
        self.open_button.setEnabled(True)
        QMessageBox.critical(self, "Fehler", message)

    def _opened(self, opened: core.Opened):
        self.opened = opened
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        height, width = opened.image.shape[:2]
        device = f", {self.model.device}" if self.model.device else ""
        self.progress.setFormat(f"{opened.source.name}: {width} x {height} px, {len(opened.proposals)} Vorschläge{device}")
        self.open_button.setEnabled(True)
        if self.model.device == "cpu":
            self.statusBar().showMessage("Hinweis: keine CUDA-GPU – das Modell rechnet auf der CPU")
        self.overview.set_image(opened.overview, opened.factor)
        self.windows = opened.proposals + opened.labeled
        self.saved = {id(w) for w in opened.labeled}
        self.list.blockSignals(True)
        for w in self.windows:
            self.list.addItem(QListWidgetItem())
        for row in range(len(self.windows)):
            self._update_item(row)
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)
        self._refresh()
        if self.windows:
            self.list.setCurrentRow(0)
        else:
            self.info.setText("Keine Vorschläge – in die Übersicht klicken, um ein eigenes Fenster zu wählen.")

    def _update_item(self, row: int):
        def k(v):
            return f"{v / 1000:.1f}k" if v >= 1000 else str(v)
        w, item = self.windows[row], self.list.item(row)
        done = id(w) in self.saved
        details = f"  unsicher {k(w.uncertain_px)}  Poren {k(w.pore_px)}" if w.kind == "Poren" else ""
        item.setText(f"{'✓ ' if done else ''}{w.kind}{details}   (y {w.y}, x {w.x})")
        if done:
            item.setForeground(QColor(120, 120, 120))

    def _refresh(self):
        """Übersicht und Fortschritt."""
        if self.opened:
            offen = [w for w in self.windows if id(w) not in self.saved]
            self.overview.set_windows(offen, self.opened.labeled, self.current)
            self.count_label.setText(f"Fenster: {len(self.saved)} von {len(self.windows)} gespeichert "
                                     f"(unsichere zuerst, ✓ = gespeichert)")

    # --- Fenster wechseln
    def _may_leave(self) -> bool:
        """Ungespeicherte Änderungen: speichern, verwerfen oder bleiben (False)."""
        if not self.dirty:
            return True
        box = QMessageBox(QMessageBox.Question, "Nicht gespeichert",
                          "Die Maske dieses Fensters wurde geändert. Speichern?", QMessageBox.NoButton, self)
        save = box.addButton("Speichern", QMessageBox.AcceptRole)
        discard = box.addButton("Verwerfen", QMessageBox.DestructiveRole)
        cancel = box.addButton("Abbrechen", QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() == save:
            return self._save_current()
        return box.clickedButton() == discard

    def _row(self) -> int:
        """Zeile des aktuellen Fensters (nach Identität, nicht nach Position im Bild); -1 = keine."""
        return next((i for i, w in enumerate(self.windows) if w is self.current), -1)

    def _select_row(self, row: int):
        """Zeile nur markieren, ohne das Fenster zu wechseln."""
        self.list.blockSignals(True)
        self.list.setCurrentRow(row)
        self.list.blockSignals(False)

    def _row_changed(self, row: int):
        if self.opened is None or row < 0 or self.windows[row] is self.current:
            return
        if self._may_leave():
            self.show_window(self.windows[row])
        else:                   # erst nach dem Klick zurücksetzen, sonst markiert Qt danach wieder die neue Zeile
            QTimer.singleShot(0, lambda: self._select_row(self._row()))

    def _go(self, row: int):
        """Zu einer Zeile wechseln; ungespeicherte Änderungen sind schon geklärt."""
        self.dirty = False
        self._select_row(row)
        self.show_window(self.windows[row])

    def manual_window(self, y: int, x: int):
        if self.opened is None or not self._may_leave():
            return
        window = core.manual_window(y, x, self.opened.image.shape[:2], self.settings, self.rng)
        self.windows.insert(0, window)
        self.list.blockSignals(True)
        self.list.insertItem(0, QListWidgetItem())
        self.list.blockSignals(False)
        self._update_item(0)
        self._go(0)

    def _crop(self, window: core.Window):
        o = self.opened
        sl = (slice(window.y, window.y + window.height), slice(window.x, window.x + window.width))
        prob = np.array(o.prob[sl]) if o.prob is not None else None
        return o.image[sl], prob

    def _proposal_mask(self, prob):
        if prob is None:
            return np.zeros((self.current.height, self.current.width), np.uint8)
        return (prob >= round(self.threshold * 255)).astype(np.uint8)

    def show_window(self, window: core.Window):
        crop, prob = self._crop(window)
        try:
            stored = core.load_mask(self.settings, self.opened.source, window)
        except Exception as error:      # noqa: BLE001 – unlesbare Datei: Vorschlag zeigen
            stored = None
            QMessageBox.warning(self, "Maske nicht lesbar", f"{type(error).__name__}: {error}")
        self.current = window
        self.loaded = stored is not None
        if self.loaded:
            self.saved.add(id(window))
        self.proposal = self._proposal_mask(prob)
        self.initial = self.proposal.copy() if stored is None else stored
        self.dirty = False
        self.canvas.set_window(core.to_display(crop, self.settings["display"]["auto_contrast"]),
                               self.initial.copy(), prob)
        self.canvas.mask_item.setVisible(self.show_mask.isChecked())
        self.canvas.heat_item.setVisible(self.show_heat.isChecked())
        self._update_item(self._row())
        self._update_info()
        self._refresh()
        self.canvas.setFocus()

    def _update_info(self):
        w = self.current
        if w is None:
            return
        pores = cv2.connectedComponents(self.canvas.mask, connectivity=8)[0] - 1
        if self.dirty:
            state = "geändert, nicht gespeichert"
        elif self.loaded:
            state = "✓ gespeichert"
        elif id(w) in self.saved:       # z. B. schon in den Trainingsordner verschoben
            state = "früher gespeichert, Maske liegt aber nicht (passend) in output/masks – gezeigt wird der Vorschlag"
        else:
            state = "unverändert"
        self.info.setText(f"{core.label_name(self.opened.source, w)}   {w.kind}   {w.width} x {w.height} px   "
                          f"{pores} Poren in der Maske   ({state})")

    def _canvas_changed(self):
        if self.canvas.mask is not None and self.initial is not None:
            self.dirty = bool(np.any(self.canvas.mask != self.initial))
        self._update_info()

    # --- Schwelle und Maske
    def _threshold_changed(self, value: int):
        self.threshold = value / 100
        self.threshold_label.setText(f"Schwelle {self.threshold:.2f}")
        if self.current is None:
            return
        if not self.loaded and np.array_equal(self.canvas.mask, self.proposal):
            self.reset_mask(undoable=False)
        else:
            self.statusBar().showMessage("Deine Maske bleibt unverändert – R holt den Vorschlag mit der neuen Schwelle")

    def reset_mask(self, undoable: bool = True):
        """Vorschlag des Modells bei der aktuellen Schwelle; bei gespeicherten Fenstern gilt das als Änderung."""
        if self.current is None:
            return
        _, prob = self._crop(self.current)
        self.proposal = self._proposal_mask(prob)
        if not self.loaded:
            self.initial = self.proposal.copy()
        self.canvas.set_mask(self.proposal.copy(), undoable=undoable)

    def clear_mask(self):
        if self.canvas.mask is not None:
            self.canvas.set_mask(np.zeros_like(self.canvas.mask))

    # --- Speichern / weiter
    def _enter(self):
        if self.canvas.polygon:
            self.canvas.close_polygon()
        else:
            self.save()

    def _next_open(self) -> int:
        """Nächste nicht gespeicherte Zeile nach der aktuellen, am Ende wieder von vorn; -1 = keine."""
        row, count = self._row(), len(self.windows)
        for i in [*range(row + 1, count), *range(0, max(row, 0))]:
            if id(self.windows[i]) not in self.saved:
                return i
        return -1

    def skip(self):
        if self.current is None:
            return
        if self._next_open() < 0:
            self.statusBar().showMessage("Kein weiteres offenes Fenster")
        elif self._may_leave():
            self._go(self._next_open())

    def previous(self):
        if self.current is None:
            return
        if self._row() < 1:
            self.statusBar().showMessage("Erstes Fenster der Liste")
        elif self._may_leave():
            self._go(self._row() - 1)

    def save(self):
        if self.current is None or not self._save_current():
            return
        row = self._next_open()
        if row < 0:
            self.statusBar().showMessage("Gespeichert – alle Fenster dieser Aufnahme sind bearbeitet")
        else:
            self._go(row)

    def _save_current(self) -> bool:
        w = self.current
        # war deine gespeicherte Maske geladen, wird sie ohne Rückfrage ersetzt
        if not self.loaded and core.exists(self.settings, self.opened.source, w):
            answer = QMessageBox.question(self, "Überschreiben", "Für dieses Fenster gibt es schon eine Datei. "
                                                                 "Überschreiben?")
            if answer != QMessageBox.Yes:
                return False
        crop, _ = self._crop(w)
        try:
            name = core.save(self.settings, self.opened.source, w, crop, self.canvas.mask, self.proposal,
                             self.threshold, self.model.name)
        except PermissionError as error:
            QMessageBox.critical(self, "Fehler beim Speichern", f"Datei ist gesperrt – ist labels.csv in Excel "
                                                                f"geöffnet? Schließen und noch einmal speichern.\n\n{error}")
            return False
        except Exception as error:      # noqa: BLE001
            QMessageBox.critical(self, "Fehler beim Speichern", f"{type(error).__name__}: {error}")
            return False
        labeled = core.Window(w.y, w.x, w.height, w.width, "gelabelt")
        if labeled not in self.opened.labeled:
            self.opened.labeled.append(labeled)
        self.saved.add(id(w))
        self.loaded = True
        self.initial = self.canvas.mask.copy()
        self.dirty = False
        self._update_item(self._row())
        self._update_info()
        self._refresh()
        self.statusBar().showMessage(f"gespeichert: {name}.png")
        return True

    # --- Beenden
    def closeEvent(self, event):
        if not self._may_leave():
            event.ignore()
            return
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancelled = True        # hört nach der aktuellen Kachel auf
            self.hide()
            self.worker.wait()
        event.accept()
