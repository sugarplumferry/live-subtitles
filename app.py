"""即時字幕：把電腦正在播放的英文，即時變成中文字幕。"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QPushButton, QScrollArea, QSizePolicy, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from engine import Engine, Settings, list_outputs
from i18n import T, again, set_language, system_language
from overlay import Overlay
from translate import GLOSSARY, local_models
from widgets import (CLOSE, COPY, FONTS, GEAR, QSS, TRASH, Combo, GoButton, IconButton, Meter, Switch,
                     app_icon)

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.json"
LANGS = [("繁體中文", "zh-TW"), ("簡體中文", "zh-CN"), ("日文", "ja"), ("韓文", "ko")]
SHOWS = [("原文＋翻譯", "both"), ("只有翻譯", "zh"), ("只有原文", "en")]
PACES = [("整句出現", True), ("邊講邊更新", False)]
UIS = [("中文", "zh"), ("English", "en")]
LOOKS = [("影院", "cinema"), ("描邊", "outline"), ("高對比", "contrast")]
DEFAULTS = {"output": "", "lang": "zh-TW", "quality": "auto", "topic": "", "style": "cinema", "stable": True,
            "text_px": 32, "back": 68, "show": "both", "overlay": True, "locked": False,
            "overlay_pos": None, "drawer": False, "ui": ""}
MAX_ROWS = 400


def load_config() -> dict:
    try:
        saved = json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    cfg = {**DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}}
    if "show" not in saved:                   # 舊版的兩個設定併成一個
        cfg["show"] = ("en" if saved.get("quality") == "off" else
                       "both" if saved.get("show_en", True) else "zh")
    if cfg["ui"] not in [v for _, v in UIS]:
        cfg["ui"] = system_language()
    if cfg["style"] not in [v for _, v in LOOKS]:
        cfg["style"] = DEFAULTS["style"]
    return cfg


def quality_options() -> list[tuple[str, str]]:
    models = [m.stem for m in local_models()]          # 由大到小
    names = {models[-1]: "順暢", models[0]: "高品質"} if models else {}
    return [("自動", "auto"), *[(names.get(m, m), m) for m in models],
            ("Google 線上翻譯", "google")]


class Bridge(QObject):
    """引擎在別的執行緒，事件經由 signal 排隊回到介面。"""
    event = Signal(int, str, object)


def label(text="", name="", wrap=False) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    w.setTextFormat(Qt.PlainText)
    return w


class Row(QWidget):
    """一句字幕：左邊時間，右邊中文大字、英文小字。"""

    def __init__(self, stamp: str):
        super().__init__()
        self.time = label(stamp, "time")
        self.time.setFixedWidth(50)
        self.time.setContentsMargins(0, 5, 0, 0)
        self.zh, self.en, self.err = label("", "zh", True), label("", "en", True), label("", "rowError", True)
        g = QGridLayout(self)
        g.setContentsMargins(0, 8, 0, 8)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(3)
        g.addWidget(self.time, 0, 0, 3, 1, Qt.AlignTop)
        for i, w in enumerate((self.zh, self.en, self.err)):
            w.setTextInteractionFlags(Qt.TextSelectableByMouse)
            g.addWidget(w, i, 1)
            w.hide()
        g.setColumnStretch(1, 1)

    def show_row(self, row: dict, show: str):
        self.zh.setText(row["zh"])
        has_zh = bool(row["zh"]) and show != "en"
        self.zh.setVisible(has_zh)
        self.en.setText(row["en"])
        self.en.setVisible(show != "zh" or not has_zh)
        self.err.setText(row["err"])
        self.err.setVisible(bool(row["err"]))
        for w, prop, val in ((self.zh, "live", not row["done"]), (self.en, "only", not has_zh)):
            if w.property(prop) != val:
                w.setProperty(prop, val)
                w.style().unpolish(w)
                w.style().polish(w)


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        set_language(self.cfg["ui"])
        self.engine: Engine | None = None
        self.gen = 0
        self.rows: dict[int, dict] = {}      # 還沒定稿的句子
        self.history: list[dict] = []        # 畫面上所有句子，由舊到新
        self.heard: dict[int, str] = {}      # 整句模式：已定稿、還在等翻譯的英文
        self.minute = ""
        self.sw: dict[str, Switch] = {}
        self.bridge = Bridge()
        self.bridge.event.connect(self._on_event)

        self.setMinimumSize(720, 460)
        area = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(960, area.width() - 40), min(720, area.height() - 60))
        self.move(area.center() - self.rect().center())
        self.notice = self.state = ""         # 目前的錯誤訊息和狀態，切換語言時要重組
        self._build()

        self.overlay = Overlay(self.cfg)
        self.overlay.moved.connect(lambda pos: self._set("overlay_pos", pos))
        self.overlay.lock_clicked.connect(lambda: self.sw["locked"].setChecked(True))
        self.overlay.hide_clicked.connect(lambda: self.sw["overlay"].setChecked(False))
        if self.cfg["locked"]:
            self.overlay.set_locked(True)
        self._idle_text()
        self.gear.setChecked(self.cfg["drawer"])
        self._toggle_drawer(self.cfg["drawer"])

    # ---- 版面
    def _build(self):
        self.setWindowTitle(T("即時字幕"))
        page = QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        col = QVBoxLayout(page)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self._header())
        col.addWidget(self._url_row())
        mid = QHBoxLayout()
        mid.setSpacing(0)
        col.addLayout(mid, 1)
        left = QVBoxLayout()
        left.setSpacing(0)
        mid.addLayout(left, 1)
        left.addWidget(self._banner())
        left.addWidget(self._body(), 1)
        left.addWidget(self._footer())
        mid.addWidget(self._drawer())

    def _rebuild(self):
        """換介面語言：整頁重做，已經有的字幕、網址和執行狀態搬過去。"""
        url, used, top = self.url.text(), self.used_url, self.drawer.verticalScrollBar().value()
        for r in self.history:
            r["w"].setParent(None)
        self._build()
        self.url.setText(url)
        self.used_url = used
        for r in self.history:
            self.list.addWidget(r["w"])
            if r["err"]:
                r["err"] = again(r["err"])
                r["w"].show_row(r, self.cfg["show"])
            r["w"].show()
        self.stack.setCurrentIndex(1 if self.history else 0)
        self.go.set_running(self.engine is not None)
        self.back.setEnabled(self.cfg["style"] == "cinema")
        self.gear.blockSignals(True)
        self.gear.setChecked(self.cfg["drawer"])
        self.gear.blockSignals(False)
        self.drawer.setVisible(self.cfg["drawer"])
        self._idle_text()
        if self.engine:
            self._preparing_text()
            if self.state:
                self._status(again(self.state))
        if self.notice:
            self._error(again(self.notice))
        self.overlay.retext()
        QTimer.singleShot(0, lambda: self.drawer.verticalScrollBar().setValue(top))

    def _header(self):
        box = QFrame()
        box.setObjectName("header")
        h = QHBoxLayout(box)
        h.setContentsMargins(18, 13, 14, 13)
        h.setSpacing(12)
        self.go = GoButton()
        self.go.clicked.connect(self.toggle)
        h.addWidget(self.go)
        try:
            outs = list_outputs()
        except Exception:
            outs = []
        source = self._combo("output", [("跟隨系統輸出", ""), *[(o, o) for o in outs]], T("聲音來源"))
        source.setFixedWidth(270)
        h.addWidget(source)
        self.meter = Meter()
        h.addWidget(self.meter)
        h.addStretch(1)
        h.addWidget(label(T("浮動字幕")))
        h.addWidget(self._switch("overlay", T("浮動字幕")))
        h.addSpacing(4)
        self.gear = IconButton(GEAR, T("設定"), 38)
        self.gear.setCheckable(True)
        self.gear.toggled.connect(self._toggle_drawer)
        h.addWidget(self.gear)
        return box

    def _url_row(self):
        box = QFrame()
        box.setObjectName("header")
        h = QHBoxLayout(box)
        h.setContentsMargins(18, 10, 14, 10)
        self.url = QLineEdit()
        self.url.setAccessibleName(T("影片網址"))
        self.url.setPlaceholderText(T("看 YouTube 或 Twitch：貼上網址可以先聽先翻，字幕跟說話同步。留空就直接聽電腦聲音"))
        self.url.setClearButtonEnabled(True)
        self.url.editingFinished.connect(self._url_changed)
        h.addWidget(self.url)
        self.used_url = ""
        return box

    def _url_changed(self):
        if self.engine and self._url() != self.used_url:
            self.stop()
            self.start()

    def _url(self) -> str:
        u = self.url.text().strip()
        return u if not u or "://" in u else "https://" + u

    def _banner(self):
        self.banner = QWidget()
        o = QVBoxLayout(self.banner)
        o.setContentsMargins(18, 14, 18, 0)
        box = QFrame()
        box.setObjectName("banner")
        o.addWidget(box)
        h = QHBoxLayout(box)
        h.setContentsMargins(14, 8, 8, 8)
        self.banner_text = label(wrap=True)
        h.addWidget(self.banner_text, 1)
        x = IconButton(CLOSE, T("關閉訊息"), 28)
        x.clicked.connect(self._clear_error)
        h.addWidget(x, 0, Qt.AlignTop)
        self.banner.hide()
        return self.banner

    def _body(self):
        self.stack = QStackedWidget()
        empty = QWidget()
        e = QVBoxLayout(empty)
        e.setSpacing(8)
        e.setContentsMargins(40, 0, 40, 30)
        self.empty_title, self.empty_hint = label("", "emptyTitle", True), label("", "emptyHint", True)
        e.addStretch(1)
        for w in (self.empty_title, self.empty_hint):
            w.setAlignment(Qt.AlignCenter)
            e.addWidget(w)
        e.addStretch(1)
        self.stack.addWidget(empty)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("log")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("log")
        self.list = QVBoxLayout(inner)
        self.list.setContentsMargins(22, 14, 26, 14)
        self.list.setSpacing(0)
        self.list.addStretch(1)               # 句子少的時候靠下，新的永遠在同一個位置
        self.scroll.setWidget(inner)
        self.follow = True                    # 往上捲看舊字幕時不要被拉回底部
        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(lambda v: setattr(self, "follow", v >= bar.maximum() - 30))
        bar.rangeChanged.connect(lambda _, hi: bar.setValue(hi) if self.follow else None)
        self.stack.addWidget(self.scroll)
        return self.stack

    def _footer(self):
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(22, 4, 14, 10)
        h.setSpacing(4)
        self.status = label("", "status")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        h.addWidget(self.status, 1)
        for glyph, tip, slot in ((COPY, T("複製全部字幕"), self.copy_all), (TRASH, T("清除字幕"), self.clear)):
            b = IconButton(glyph, tip, 34)
            b.clicked.connect(slot)
            h.addWidget(b)
        return box

    def _drawer(self):
        body = QWidget()
        body.setObjectName("drawerBody")
        v = QVBoxLayout(body)
        v.setContentsMargins(20, 18, 20, 18)
        v.setSpacing(6)

        v.addWidget(label("Language 介面語言", "section"))
        v.addSpacing(4)
        v.addWidget(self._segments("ui", UIS))
        v.addSpacing(14)
        v.addWidget(label(T("字幕內容"), "section"))
        v.addSpacing(4)
        v.addWidget(self._segments("show", SHOWS))
        v.addSpacing(4)
        v.addWidget(self._segments("stable", PACES))
        v.addSpacing(14)
        v.addWidget(label(T("字幕樣式"), "section"))
        v.addSpacing(4)
        v.addWidget(self._segments("style", LOOKS))
        v.addSpacing(8)
        self._slider(v, "text_px", T("字級"), 18, 64, "")
        self.back = self._slider(v, "back", T("底色濃度"), 0, 100, "%")
        self._toggle_line(v, "locked", T("鎖定位置，滑鼠穿透"))

        v.addSpacing(10)
        outer, box = v, QWidget()             # 只有原文時整區停用
        self.tr_box = box
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        outer.addWidget(box)
        v.addWidget(label(T("翻譯"), "section"))
        v.addSpacing(2)
        v.addWidget(label(T("翻成"), "field"))
        v.addWidget(self._combo("lang", LANGS, T("翻成")))
        v.addSpacing(4)
        v.addWidget(label(T("品質"), "field"))
        v.addWidget(self._combo("quality", quality_options(), T("翻譯品質")))
        v.addSpacing(4)
        v.addWidget(label(T("正在看什麼"), "field"))
        topic = QLineEdit(self.cfg["topic"])
        topic.setPlaceholderText(T("遊戲或實況主名稱"))
        topic.setAccessibleName(T("正在看什麼"))
        topic.editingFinished.connect(lambda: self._set("topic", topic.text().strip()))
        v.addWidget(topic)
        v.addSpacing(8)
        words = QPushButton(T("編輯詞彙表"))
        words.clicked.connect(lambda: os.startfile(GLOSSARY))
        v.addWidget(words)
        outer.addStretch(1)
        box.setEnabled(self.cfg["show"] != "en")

        self.drawer = QScrollArea()
        self.drawer.setObjectName("drawer")
        self.drawer.setWidgetResizable(True)
        self.drawer.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.drawer.setFixedWidth(300)
        self.drawer.setWidget(body)
        return self.drawer

    def _segments(self, key, options):
        box = QFrame()
        box.setObjectName("segments")
        s = QHBoxLayout(box)
        s.setContentsMargins(3, 3, 3, 3)
        s.setSpacing(2)
        group = QButtonGroup(box)
        for name, val in options:
            b = QPushButton(name if key == "ui" else T(name))
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setChecked(self.cfg[key] == val)
            b.clicked.connect(lambda _=False, x=val: self._set(key, x))
            group.addButton(b)
            s.addWidget(b, 1)
        return box

    def _combo(self, key, options, name):
        c = Combo()
        c.setAccessibleName(name)
        c.setMinimumContentsLength(8)
        c.setSizeAdjustPolicy(Combo.AdjustToMinimumContentsLengthWithIcon)
        for text, val in options:
            c.addItem(T(text), val)
        i = c.findData(self.cfg[key])
        if i < 0:                             # 上次選的裝置或模型不在了
            self.cfg[key], i = options[0][1], 0
        c.setCurrentIndex(i)
        c.activated.connect(lambda _: self._set(key, c.currentData()))
        return c

    def _switch(self, key, name):
        sw = self.sw[key] = Switch(name, self.cfg[key])
        sw.toggled.connect(lambda on: self._set(key, on))
        return sw

    def _toggle_line(self, v, key, text):
        h = QHBoxLayout()
        h.setContentsMargins(0, 5, 0, 5)
        h.addWidget(label(text), 1)
        h.addWidget(self._switch(key, text))
        v.addLayout(h)

    def _slider(self, v, key, text, lo, hi, unit):
        h = QHBoxLayout()
        value = label(f"{self.cfg[key]}{unit}", "value")
        h.addWidget(label(text), 1)
        h.addWidget(value)
        v.addLayout(h)
        s = QSlider(Qt.Horizontal)
        s.setAccessibleName(text)
        s.setRange(lo, hi)
        s.setValue(int(self.cfg[key]))
        s.valueChanged.connect(lambda x: (value.setText(f"{x}{unit}"), self._set(key, x)))
        v.addWidget(s)
        return s

    # ---- 設定
    def _set(self, key, value):
        if self.cfg[key] == value:
            return
        old, self.cfg[key] = self.cfg[key], value
        self.save()
        if key in ("output", "lang", "quality"):
            if self.engine:                   # 這三項要重新載入才會生效
                self.stop()
                self.start()
        elif key == "ui":
            set_language(value)
            QTimer.singleShot(0, self._rebuild)   # 等按鈕自己的事件跑完才能換掉它
        elif key == "topic":
            if self.engine and self.engine.tr:
                self.engine.tr.topic = value
        elif key == "stable":
            for row in self.rows.values():    # 講到一半的舊句子就停在目前的樣子
                row["done"] = True
                row["w"].show_row(row, self.cfg["show"])
            self.rows.clear()
            if self.engine:
                self.engine.s.stable = value
                if self.engine.seg:
                    self.engine.seg.stable = value
        elif key == "overlay":
            self.overlay.setVisible(value)
        elif key == "locked":
            self.overlay.set_locked(value)
        elif key in ("style", "text_px", "back", "show"):
            self.back.setEnabled(self.cfg["style"] == "cinema")
            self.overlay.restyle()
            if key == "show":
                self.tr_box.setEnabled(value != "en")
                for r in self.history:
                    r["w"].show_row(r, value)
                if self.engine and "en" in (old, value):   # 載入或卸下翻譯模型
                    self.stop()
                    self.start()

    def save(self):
        try:
            CONFIG.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError as e:
            self._error(T("設定沒有存成功：{e}", e=e))

    def _toggle_drawer(self, on):
        self.drawer.setVisible(on)
        self.back.setEnabled(self.cfg["style"] == "cinema")
        self._set("drawer", on)
        self._sample()

    def _sample(self):
        self.overlay.set_sample(self.engine is None or self.cfg["drawer"])

    # ---- 控制
    def toggle(self):
        self.stop() if self.engine else self.start()

    def start(self):
        self.gen += 1
        gen = self.gen                        # 忽略上一次啟動殘留的事件
        self._clear_error()
        self.state = ""
        c = self.cfg
        self.used_url = self._url()
        self.engine = Engine(Settings(c["output"] or None, "auto", c["lang"],
                                      "off" if c["show"] == "en" else c["quality"], c["topic"],
                                      self.used_url,
                                      c["stable"]),
                             lambda kind, data: self.bridge.event.emit(gen, kind, data))
        self.go.set_running(True)
        self._preparing_text()
        self._sample()
        self.engine.start()

    def stop(self):
        if self.engine:
            self.engine.stop()
        self._stopped()

    def _stopped(self):
        self.engine = None
        self.gen += 1                         # 停止後晚到的事件不要再改畫面
        for row in self.rows.values():        # 講到一半就停的句子照樣留著
            row["done"] = True
            row["w"].show_row(row, self.cfg["show"])
        self.rows.clear()
        self.heard.clear()
        self.go.set_running(False)
        self.meter.reset()
        self._idle_text()
        self._sample()

    def _preparing_text(self):
        self.empty_title.setText(T("準備中…"))
        self.empty_hint.setText(T("正在載入語音和翻譯模型"))

    def _idle_text(self):
        self.empty_title.setText(T("播放英文直播或影片，這裡就會出現中文"))
        self.empty_hint.setText(T("先按「開始」，字幕也會浮在畫面最上層"))
        self.status.setText("")
        self.status.setToolTip("")

    def clear(self):
        self.rows.clear()
        self.heard.clear()
        for r in self.history:
            r["w"].deleteLater()
        self.history.clear()
        self.minute = ""
        self.stack.setCurrentIndex(0)
        self.overlay.set_rows([])

    def copy_all(self):
        text = "\n\n".join("\n".join(t for t in (r["zh"], r["en"]) if t) for r in self.history)
        if not text:
            return
        QGuiApplication.clipboard().setText(text)
        done = T("已複製 {n} 句", n=len(self.history))
        self.status.setText(done)
        QTimer.singleShot(1800, lambda: self.status.text() == done and
                          self.status.setText(self.state.partition("　|　")[0] if self.engine else ""))

    def showEvent(self, e):
        super().showEvent(e)
        if sys.platform == "win32":           # 標題列跟內容同色
            hwnd = ctypes.c_void_p(int(self.winId()))
            for attr, val in ((20, 1), (35, 0x1A1715)):
                v = ctypes.c_int(val)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), 4)
        if not e.spontaneous():
            self.overlay.setVisible(self.cfg["overlay"])

    def closeEvent(self, e):
        self.stop()
        self.save()
        self.overlay.close()
        e.accept()
        QTimer.singleShot(300, QApplication.quit)   # 留時間讓本機翻譯程式收掉

    # ---- 引擎事件
    def _error(self, text):
        self.notice = text
        self.banner_text.setText(text)
        self.banner.show()

    def _clear_error(self):
        self.notice = ""
        self.banner.hide()

    def _status(self, text):
        self.state = text
        main, _, detail = text.partition("　|　")
        self.status.setText(main)
        self.status.setToolTip(detail)
        if detail:
            self.empty_title.setText(T("正在聽"))
            self.empty_hint.setText(T("有人講英文時，字幕會出現在這裡"))
        else:
            self.empty_hint.setText(main)

    def _on_event(self, gen, kind, d):
        if gen != self.gen:
            return
        if kind == "level":
            self.meter.push(d)
        elif kind == "status":
            self._status(d)
        elif kind == "error":
            self._error(d)
        elif kind == "notice_off":
            self._clear_error()
        elif kind == "stopped":
            self._stopped()
        else:
            self._subtitle(kind, d)

    def _whole(self, kind, d):
        """整句模式：中英文都定稿了才一起出現，出現後不再改。"""
        if kind == "final":
            self.heard[d["id"]] = d["en"]
        elif kind == "final_zh" and d["id"] in self.heard:
            row = self._add_row(d["id"])
            del self.rows[d["id"]]
            row.update(en=self.heard.pop(d["id"]), zh=d["zh"], done=True)
            if d.get("error"):
                row["err"] = T("這句沒有翻成功：{e}", e=d["error"])
            row["w"].show_row(row, self.cfg["show"])
            self.overlay.push(row)

    def _subtitle(self, kind, d):
        if self.cfg["stable"]:
            self._whole(kind, d)
            return
        sid = d["id"]
        row = self.rows.get(sid)
        if kind == "drop":
            if row is None:
                return
            del self.rows[sid]
            self.history = [r for r in self.history if r is not row]
            row["w"].deleteLater()
            if not self.history:
                self.stack.setCurrentIndex(0)
        else:
            if row is None:
                if kind.endswith("_zh"):      # 已清除的句子
                    return
                row = self._add_row(sid)
            if kind in ("partial", "final"):
                row["en"] = d["en"]
            elif kind == "partial_zh":
                row["zh"] = d["zh"]
            elif kind == "final_zh":
                row["zh"], row["done"] = d["zh"] or row["zh"], True
                if d.get("error"):
                    row["err"] = T("這句沒有翻成功：{e}", e=d["error"])
                del self.rows[sid]
            row["w"].show_row(row, self.cfg["show"])
        self.overlay.set_rows(self.history[-2:])

    def _add_row(self, sid):
        now = time.strftime("%H:%M")
        w = Row(now if now != self.minute else "")     # 同一分鐘只標一次
        self.minute = now
        row = self.rows[sid] = {"en": "", "zh": "", "err": "", "done": False, "w": w}
        self.history.append(row)
        self.list.addWidget(w)
        self.stack.setCurrentIndex(1)
        if len(self.history) > MAX_ROWS:
            self.history.pop(0)["w"].deleteLater()
        return row


def make_app() -> QApplication:
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)
    f = QFont()
    f.setFamilies(FONTS)
    app.setFont(f)
    app.setStyleSheet(QSS)
    app.setWindowIcon(app_icon())
    return app


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("live.subtitles")
    app = make_app()
    win = Window()
    win.show()
    sys.exit(app.exec())
