"""外觀：色票、樣式表和幾個自繪小元件。"""
from __future__ import annotations

import math
from collections import deque

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QComboBox, QPushButton, QWidget

from i18n import T

BG, RAISED, FIELD, HOVER, LINE = "#15171a", "#1c1f23", "#272b30", "#32373d", "#2f3439"
TEXT, SOFT, MUTED = "#efede8", "#b9bcc0", "#878d94"
ACCENT, ACCENT_HI, INK, ERR = "#f4cc4b", "#ffdd70", "#1b1605", "#ff9b87"   # 電影字幕的黃
# 中文字型要排第一：當備援字型時 Windows 會挑到過細的 Light
FONTS = ["Noto Sans TC", "Microsoft JhengHei UI"]
ICONS = ["Segoe Fluent Icons", "Segoe MDL2 Assets"]
GEAR, LOCK, CLOSE, COPY, TRASH, CHEVRON = (
    "\ue713", "\ue72e", "\ue711", "\ue8c8", "\ue74d", "\ue70d")

QSS = f"""
* {{ color: {TEXT}; font-size: 14px; }}
QMainWindow, #page, #log {{ background: {BG}; }}
#header {{ background: {BG}; border-bottom: 1px solid {LINE}; }}
#drawer, #drawerBody {{ background: {RAISED}; }}
#drawer {{ border: none; border-left: 1px solid {LINE}; }}
#log {{ border: none; }}
#section {{ font-size: 15px; font-weight: 700; }}
#field, #status, #time, #value {{ color: {MUTED}; font-size: 13px; }}
#zh {{ font-size: 19px; font-weight: 500; }}
#zh[live="true"] {{ color: {SOFT}; }}
#en {{ color: {MUTED}; font-size: 14px; }}
#en[only="true"] {{ color: {TEXT}; font-size: 18px; }}
#rowError {{ color: {ERR}; font-size: 13px; }}
#emptyTitle {{ font-size: 24px; font-weight: 700; }}
#emptyHint {{ color: {MUTED}; font-size: 15px; }}
#banner {{ background: #38231f; border-radius: 8px; }}
#banner QLabel {{ color: {ERR}; }}

QPushButton {{ background: {FIELD}; border: 1px solid transparent; border-radius: 8px;
               padding: 0 14px; min-height: 34px; }}
QPushButton:hover {{ background: {HOVER}; }}
QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled, QLabel:disabled {{ color: #5a6067; }}
QPushButton:focus {{ border-color: {MUTED}; }}
QPushButton#segment {{ background: transparent; color: {SOFT}; padding: 0 4px; min-height: 30px;
                       border-radius: 6px; }}
QPushButton#segment:hover {{ color: {TEXT}; }}
QPushButton#segment:checked {{ background: #42484f; color: {TEXT}; }}
#segments {{ background: {FIELD}; border-radius: 8px; }}

QComboBox, QLineEdit {{ background: {FIELD}; border: 1px solid transparent; border-radius: 8px;
                        padding: 0 12px; min-height: 34px; selection-background-color: #5a4d22; }}
QComboBox:hover {{ background: {HOVER}; }}
QComboBox:focus, QLineEdit:focus {{ border-color: {MUTED}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: none; }}
QComboBox QAbstractItemView {{ background: {FIELD}; border: 1px solid {LINE}; outline: 0; padding: 4px; }}
QComboBox QAbstractItemView::item {{ min-height: 32px; padding: 0 8px; border-radius: 5px; }}
QComboBox QAbstractItemView::item:selected {{ background: #42484f; }}

QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {SOFT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -6px 0; border-radius: 8px;
                              background: {TEXT}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: #4a5057; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #3a4046; border-radius: 3px; min-height: 36px; }}
QScrollBar::handle:vertical:hover {{ background: #545b63; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QToolTip {{ background: {FIELD}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px; }}
"""


def app_icon() -> QIcon:
    icon = QIcon()
    for s in (16, 24, 32, 48, 64, 256):
        pm = QPixmap(s, s)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ACCENT))
        p.drawRoundedRect(QRectF(0, s * .1, s, s * .8), s * .2, s * .2)
        p.setBrush(QColor(INK))
        for x, y, w in ((.18, .44, .64), (.29, .64, .42)):
            p.drawRoundedRect(QRectF(s * x, s * y, s * w, s * .11), s * .055, s * .055)
        p.end()
        icon.addPixmap(pm)
    return icon


def icon_font(px: int) -> QFont:
    f = QFont()
    f.setFamilies(ICONS)
    f.setPixelSize(px)
    return f


class IconButton(QAbstractButton):
    def __init__(self, glyph: str, tip: str, size=36, parent=None):
        super().__init__(parent)
        self.glyph = glyph
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setFixedSize(size, size)
        self.setCursor(Qt.PointingHandCursor)

    def enterEvent(self, e):
        self.update()

    def leaveEvent(self, e):
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        lit = self.underMouse() or self.isChecked()
        if lit:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(HOVER))
            p.drawRoundedRect(self.rect(), 8, 8)
        if self.hasFocus():
            p.setPen(QPen(QColor(MUTED), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 8, 8)
        p.setPen(QColor(TEXT if lit else SOFT))
        p.setFont(icon_font(int(self.width() * .45)))
        p.drawText(self.rect(), Qt.AlignCenter, self.glyph)


class GoButton(QPushButton):
    """開始／停止。執行中收斂成灰色，黃色只留給「還沒開始」。"""

    def __init__(self):
        super().__init__()
        self.setFixedSize(104, 38)
        self.setCursor(Qt.PointingHandCursor)
        self.set_running(False)

    def set_running(self, on: bool):
        self.running = on
        self.setText(T("停止") if on else T("開始"))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        hot = self.underMouse()
        if self.running:
            back, ink = HOVER if hot else FIELD, TEXT
        else:
            back, ink = ACCENT_HI if hot else ACCENT, INK
        p.setBrush(QColor(back))
        p.setPen(QPen(QColor(TEXT), 1.5) if self.hasFocus() and not hot else Qt.NoPen)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 9, 9)
        p.setPen(QPen(QColor(ink), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(QColor(ink))
        if self.running:
            p.drawRect(QRectF(27, 14.5, 9, 9))
        else:
            p.drawPolygon([QPointF(27, 13.5), QPointF(36.5, 19), QPointF(27, 24.5)])
        f = QFont(self.font())
        f.setPixelSize(15)
        f.setWeight(QFont.Bold)
        p.setFont(f)
        p.drawText(QRectF(47, 0, 50, self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.text())


class Combo(QComboBox):
    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setPen(QColor(MUTED))
        p.setFont(icon_font(10))
        p.drawText(QRectF(self.width() - 28, 0, 16, self.height()), Qt.AlignCenter, CHEVRON)

    def wheelEvent(self, e):      # 捲動設定頁時不要誤改選項
        e.ignore()


class Switch(QAbstractButton):
    def __init__(self, name: str, on=False):
        super().__init__()
        self.setAccessibleName(name)
        self.setCheckable(True)
        self.setChecked(on)
        self.setFixedSize(42, 24)
        self.setCursor(Qt.PointingHandCursor)
        self.t = float(on)
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(130)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._tick)
        self.toggled.connect(self._go)

    def _tick(self, v):
        self.t = v
        self.update()

    def _go(self, on):
        self.anim.stop()
        self.anim.setStartValue(self.t)
        self.anim.setEndValue(float(on))
        self.anim.start()

    def sizeHint(self):
        return QSize(42, 24)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.t > .5
        p.setPen(QPen(QColor(TEXT), 1.5) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(ACCENT if on else "#454b52"))
        p.drawRoundedRect(QRectF(1, 1, 40, 22), 11, 11)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK if on else TEXT))
        p.drawEllipse(QPointF(12 + 18 * self.t, 12), 7, 7)


class Meter(QWidget):
    """最近一秒多的音量，用來一眼確認有沒有收到聲音。"""
    N = 22

    def __init__(self):
        super().__init__()
        self.setFixedSize(self.N * 5 - 2, 26)
        self.setToolTip(T("收到的聲音"))
        self.reset()

    def reset(self):
        self.v = deque([0.0] * self.N, maxlen=self.N)
        self._acc: list[float] = []
        self.update()

    def push(self, rms: float):
        self._acc.append(rms)
        if len(self._acc) < 3:
            return
        db = 20 * math.log10(max(max(self._acc), 1e-5))
        self._acc.clear()
        self.v.append(min(1.0, max(0.0, (db + 55) / 45)))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for i, v in enumerate(self.v):
            h = 3 + v * (self.height() - 3)
            p.setBrush(QColor(ACCENT if v > .02 else "#454b52"))
            p.drawRoundedRect(QRectF(i * 5, (self.height() - h) / 2, 3, h), 1.5, 1.5)
