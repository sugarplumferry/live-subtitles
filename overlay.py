"""浮動字幕：視窗本身全透明、大小固定，字幕由下往上畫，所以不會跳動。"""
from __future__ import annotations

import time

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QGuiApplication, QPainter, QPainterPath,
                           QPen, QTextLayout, QTextOption)
from PySide6.QtWidgets import QHBoxLayout, QWidget

from i18n import T
from widgets import CLOSE, FONTS, LOCK, RAISED, IconButton

PAD_X, PAD_Y, TOOLBAR = 26, 14, 44
IDLE_SECONDS = 8.0        # 沒人講話這麼久就淡出
DWELL = 0.8               # 整句模式：每句至少停留這麼久才換下一句
STYLES = {                # 名稱: (中文色, 英文色, 描邊)
    "cinema": ("#ffffff", "#c9ccd1", False),
    "outline": ("#ffffff", "#f1efe9", True),
    "contrast": ("#ffe04a", "#ffffff", False),
}


def wrap(text: str, font: QFont, width: float) -> list[str]:
    """斷行，並讓各行長度接近，不要最後一行只剩一兩個字。"""
    def lines(w):
        lay = QTextLayout(text, font)
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        lay.setTextOption(opt)
        lay.beginLayout()
        out = []
        while (ln := lay.createLine()).isValid():
            ln.setLineWidth(w)
            out.append(text[ln.textStart():ln.textStart() + ln.textLength()].strip())
        lay.endLayout()
        return out

    best = lines(width)
    if len(best) > 1:
        n, lo, hi = len(best), width / 3, width
        for _ in range(6):
            mid = (lo + hi) / 2
            got = lines(mid)
            if len(got) <= n:
                best, hi = got, mid
            else:
                lo = mid
    return best


class Overlay(QWidget):
    moved = Signal(list)
    lock_clicked = Signal()
    hide_clicked = Signal()

    def __init__(self, cfg: dict):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                         | Qt.WindowDoesNotAcceptFocus | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_AlwaysShowToolTips)
        self.setMouseTracking(True)
        self.cfg = cfg
        self.cur: dict | None = None
        self.queue: list[dict] = []
        self.sample = True
        self.hover = False
        self.items: list = []
        self.panel = self._target = QRectF()
        self.fade = self.shown = 1.0
        self._drag = None
        self._last = time.monotonic()

        self.bar = QWidget(self)
        self.bar.setObjectName("bar")
        self.bar.setAttribute(Qt.WA_StyledBackground)
        self.bar.setStyleSheet(f"#bar {{ background: {RAISED}; border-radius: 9px; }}")
        row = QHBoxLayout(self.bar)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self.tips = []
        for glyph, tip, sig in ((LOCK, "鎖定，滑鼠可穿透（到主視窗的設定解除）", self.lock_clicked),
                                (CLOSE, "隱藏浮動字幕", self.hide_clicked)):
            b = IconButton(glyph, T(tip), 30)
            self.tips.append((b, tip))
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(lambda _=False, s=sig: s.emit())
            row.addWidget(b)
        self.bar.hide()

        self.a_panel = self._animation(130, self._set_panel)
        self.a_fade = self._animation(180, self._set_fade)
        self.a_shown = self._animation(350, self._set_shown)
        self.leave_timer = QTimer(self)
        self.leave_timer.setSingleShot(True)
        self.leave_timer.setInterval(350)
        self.leave_timer.timeout.connect(self._leave)
        self.next_timer = QTimer(self)
        self.next_timer.setSingleShot(True)
        self.next_timer.timeout.connect(self._advance)
        self.idle = QTimer(self)
        self.idle.timeout.connect(self._check_idle)
        self.idle.start(500)

        scr = QGuiApplication.primaryScreen().availableGeometry()
        self.cx, self.by, self.w = scr.center().x(), scr.bottom() - 70, int(scr.width() * .56)
        try:
            cx, by, w = map(int, cfg["overlay_pos"])
            if any(s.geometry().contains(cx, by - 10) for s in QGuiApplication.screens()):
                self.cx, self.by, self.w = cx, by, max(380, w)
        except (TypeError, ValueError):
            pass
        self.retext()

    def retext(self):
        """套用目前的介面語言。"""
        self.setWindowTitle(T("浮動字幕"))
        for b, tip in self.tips:
            b.setToolTip(T(tip))
            b.setAccessibleName(T(tip))
        self.restyle()

    # ---- 動畫
    def _animation(self, ms, slot):
        a = QVariantAnimation(self)
        a.setDuration(ms)
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.valueChanged.connect(slot)
        return a

    @staticmethod
    def _play(anim, a, b):
        anim.stop()
        anim.setStartValue(a)
        anim.setEndValue(b)
        anim.start()

    def _set_panel(self, r):
        self.panel = r
        self.update()

    def _set_fade(self, v):
        self.fade = v
        self.update()

    def _set_shown(self, v):
        self.shown = v
        self.update()

    def _show_text(self, on: bool):
        target = 1.0 if on else 0.0
        if self.a_shown.endValue() != target:
            self._play(self.a_shown, self.shown, target)

    def _check_idle(self):
        if self.cur and not self.sample and not self.hover and \
                time.monotonic() - self._last > IDLE_SECONDS:
            self._show_text(False)

    # ---- 內容
    def push(self, row: dict):
        """整句模式：排隊一句一句換，連續好幾句時才不會一閃而過。"""
        self.queue.append(row)
        if not self.next_timer.isActive():
            self._advance()

    def _advance(self):
        if not self.queue:
            return
        row = self.queue.pop(0)
        self.set_rows([row], keep_queue=True)
        # 積太多就加快，字幕不能越落越後面
        stay = min(2.0, max(DWELL, .07 * len(row["zh"]), .03 * len(row["en"])))    # 長句多留一下
        self.next_timer.start(int(stay * 1000 / (1 + len(self.queue))))

    def set_rows(self, rows: list[dict], keep_queue=False):
        if not keep_queue:
            self.queue.clear()
            self.next_timer.stop()
        cur = rows[-1] if rows else None
        if cur is not self.cur and cur:
            self._play(self.a_fade, 0.0, 1.0)
        self.cur = cur
        self._last = time.monotonic()
        self._show_text(bool(cur) or self.sample)
        self.relayout()

    def set_sample(self, on: bool):
        """沒有字幕時顯示範例，方便調位置和樣式。"""
        self.sample = on
        self._last = time.monotonic()
        self._show_text(on or bool(self.cur))
        self.relayout()

    def _font(self, px, weight):
        f = QFont()
        f.setFamilies(FONTS)
        f.setPixelSize(int(px))
        f.setWeight(weight)
        return f

    def restyle(self):
        size = self.cfg["text_px"]
        self.f_zh = self._font(size, QFont.Bold)
        self.f_en = self._font(max(13, size * .54), QFont.Medium)
        h = int(size * 9 + 2 * PAD_Y + TOOLBAR)
        self.setGeometry(int(self.cx - self.w / 2), int(self.by - h), int(self.w), h)
        self.relayout()

    def relayout(self):
        cur = self.cur
        if cur is None:
            cur = {"zh": "字幕會出現在這裡，拖曳可以移動",   # 示範字幕，本來就是兩種語言
                   "en": "Subtitles appear here. Drag to move", "done": True}
        zh_c, en_c, _ = STYLES[self.cfg["style"]]
        room = self.w - 2 * PAD_X - 8
        blocks = []                                   # (行, 字型, 顏色, 不透明度, 段前距離)
        show = self.cfg["show"]
        dim = 1.0 if cur["done"] else .86
        if show == "en" or (cur["done"] and not cur["zh"]):   # 原文就是主角，用大字
            blocks.append((wrap(cur["en"], self.f_zh, room), self.f_zh, zh_c, dim, 0))
        elif cur["zh"]:
            blocks.append((wrap(cur["zh"], self.f_zh, room), self.f_zh, zh_c, dim, 0))
            if show == "both":
                blocks.append((wrap(cur["en"], self.f_en, room), self.f_en, en_c, .95, 3))
        else:
            blocks.append((wrap(cur["en"], self.f_en, room), self.f_en, en_c, .95, 0))

        def height(bs):
            return sum(QFontMetricsF(b[1]).height() * len(b[0]) + (b[4] if i else 0)
                       for i, b in enumerate(bs))

        h = height(blocks)
        bottom = self.height() - 4
        y, widest = bottom - PAD_Y - h, 0.0
        self.items = []
        for i, (ls, f, color, op, gap) in enumerate(blocks):
            fm = QFontMetricsF(f)
            y += gap if i else 0
            path = QPainterPath()
            path.setFillRule(Qt.WindingFill)
            for ln in ls:
                w = fm.horizontalAdvance(ln)
                widest = max(widest, w)
                path.addText(QPointF((self.w - w) / 2, y + fm.ascent()), f, ln)
                y += fm.height()
            self.items.append((path, color, op, f.pixelSize()))
        pw = min(self.w - 2, widest + 2 * PAD_X)
        target = QRectF((self.w - pw) / 2, bottom - h - 2 * PAD_Y, pw, h + 2 * PAD_Y)
        if self.panel.isNull() or not self.isVisible() or self.shown < .02:
            self.a_panel.stop()
            self.panel = target
        elif target != self._target:
            self._play(self.a_panel, self.panel, target)
        self._target = target
        self.bar.adjustSize()
        self.bar.move(int((self.w - self.bar.width()) / 2),
                      max(0, int(target.top() - self.bar.height() - 6)))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.hover:
            # 幾乎透明的底，讓滑鼠在整個範圍都抓得到；虛線標出可用寬度
            p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.DashLine))
            p.setBrush(QColor(0, 0, 0, 2))
            top = min(self._target.top(), self.panel.top())
            p.drawRoundedRect(QRectF(1, top, self.w - 2, self.height() - 2 - top), 14, 14)
            p.fillRect(QRectF(self.bar.geometry()).adjusted(-30, 0, 30, 8), QColor(0, 0, 0, 2))
        if self.shown <= .01:
            return
        p.setOpacity(self.shown)
        style = self.cfg["style"]
        back = {"cinema": max(2, self.cfg["back"] * 255 // 100), "contrast": 255, "outline": 2}[style]
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(10, 11, 13, back))
        p.drawRoundedRect(self.panel, 14, 14)
        for path, color, op, px in self.items:
            p.setOpacity(self.shown * op * (.25 + .75 * self.fade))
            if STYLES[style][2]:
                for w, a in ((px * .30, 70), (px * .17, 255)):
                    p.strokePath(path, QPen(QColor(0, 0, 0, a), w, Qt.SolidLine, Qt.RoundCap,
                                            Qt.RoundJoin))
            elif style == "cinema":
                p.fillPath(path.translated(0, 1.5), QColor(0, 0, 0, 150))
            p.fillPath(path, QColor(color))

    # ---- 滑鼠
    def set_locked(self, on: bool):
        shown = self.isVisible()
        self._leave(force=True)
        self.setWindowFlag(Qt.WindowTransparentForInput, on)   # 這一步會把視窗藏起來
        if shown:
            self.show()

    def enterEvent(self, _):
        self.leave_timer.stop()
        if not self.cfg["locked"]:
            self.hover = True
            self.bar.show()
            self.update()

    def leaveEvent(self, _):
        if not self._drag:
            self.leave_timer.start()

    def _leave(self, force=False):
        if not force and self.underMouse():
            return
        self.hover = False
        self._drag = None
        self.bar.hide()
        self.update()

    def _edge(self, x):
        return x < 14 or x > self.w - 14

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            g = e.globalPosition()
            self._drag = (self._edge(e.position().x()), g.x() - self.cx, g.y() - self.by)

    def mouseMoveEvent(self, e):
        if not self._drag:
            self.setCursor(Qt.SizeHorCursor if self._edge(e.position().x()) else Qt.SizeAllCursor)
            return
        resize, dx, dy = self._drag
        g = e.globalPosition()
        if resize:
            self.w = int(max(380, abs(g.x() - self.cx) * 2))
            self.restyle()
        else:
            self.cx, self.by = g.x() - dx, g.y() - dy
            self.move(int(self.cx - self.w / 2), int(self.by - self.height()))

    def mouseReleaseEvent(self, _):
        if self._drag:
            self._drag = None
            self.moved.emit([int(self.cx), int(self.by), int(self.w)])
            if not self.underMouse():
                self.leave_timer.start()
