"""先聽再顯示：自己抓 YouTube／Twitch 的聲音提前翻好，再對準使用者正在播的位置。

  Source   抓聲音（影片整支下載；直播從最新的片段往後追）
  Locator  拿電腦播出的聲音跟 Source 比對，算出現在播到哪裡。
           所以不需要瀏覽器外掛，拖時間軸、暫停、廣告都只是「比對不到，重新找」
  Ahead    在播放位置前面先辨識、翻譯，時間到才送出字幕
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from engine import FILLER, LEFT_CONTEXT, SR, drop_echo, ends_sentence, text_of
from i18n import T
from translate import glossary_hits, kill_with_parent, load_glossary

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LIVE_KEEP = 600           # 直播只留最近這麼多秒
LOOK_AHEAD = 60.0         # 最多先翻到播放位置後面這麼遠
WINDOW = 12.0             # 一次最多辨識這麼長（加上前文不能超過顯示記憶體上限）
CUE_SECONDS = 6.0         # 一句超過這麼長就拆開顯示
SETTLE = 0.8
CHUNK = 120.0             # 找位置時影片分成這麼長一段
QUERY, TRACK = 4.0, 1.2   # 全域搜尋、持續追蹤時拿來比對的長度
# 相關分數門檻。實測同一段聲音（混了別的聲音）5% 分位 0.46；不相干的短段最高 0.09，
# 搜整支影片時重複的音效可能到 0.4，所以搜尋要更嚴；分數普通的要連續兩次指向同一處才算
TRACK_MATCH, FIND_MATCH, FIND_MAYBE = 0.22, 0.42, 0.18
QUIET, SILENT = 0.003, 0.0005
SAFE_LEAD = 5.0           # 直播至少要領先這麼多秒，字幕才來得及
PAUSE = 0.12              # 完全沒聲音這麼久就當作暫停
NEAR, NEAR_QUERY = 30.0, 1.0              # 跳轉後先在前後這麼多秒內，拿最後這麼長的聲音找
NEAR_MATCH, NEAR_MAYBE = 0.45, 0.25
FRESH, FRESH_SPAN, FRESH_MATCH = 0.5, 12.0, 0.3              # 每 0.1 秒拿最後這麼長的聲音，跟前後這麼多秒比


# ------------------------------------------------------------------ 抓聲音
class Source(threading.Thread):
    def __init__(self, url: str, on_error):
        super().__init__(daemon=True, name="source")
        self.url, self.on_error = url, on_error
        self.title, self.live, self.duration = "", False, 0.0
        self.ready = threading.Event()        # 已經知道是影片還是直播
        self.done = False
        self._halt = False
        self._lock = threading.Lock()
        self._data = np.zeros(SR * 600, np.int16)
        self._n = 0
        self._base = 0                        # _data[0] 的絕對位置（取樣數）
        self._procs: list = []

    # ---- 緩衝區（單位：秒）
    @property
    def start_at(self) -> float:
        return self._base / SR

    @property
    def end_at(self) -> float:
        return (self._base + self._n) / SR

    def get(self, a: float, b: float) -> tuple[np.ndarray, float]:
        """回傳聲音和它實際的起點。"""
        with self._lock:
            i = max(0, int(a * SR) - self._base)
            j = min(self._n, int(b * SR) - self._base)
            if j <= i:
                return np.zeros(0, np.float32), a
            return self._data[i:j].astype(np.float32) / 32768, (self._base + i) / SR

    def _append(self, x: np.ndarray):
        with self._lock:
            if self._n + len(x) > len(self._data):
                keep = LIVE_KEEP * SR
                if self.live and self._n > keep:
                    cut = self._n - keep
                    self._data[:keep] = self._data[cut:self._n].copy()
                    self._base += cut
                    self._n = keep
                if self._n + len(x) > len(self._data):
                    grown = np.zeros(len(self._data) * 2, np.int16)
                    grown[:self._n] = self._data[:self._n]
                    self._data = grown
            self._data[self._n:self._n + len(x)] = x
            self._n += len(x)

    # ---- 下載
    def _spawn(self, cmd, **kw):
        p = subprocess.Popen(cmd, creationflags=NO_WINDOW, **kw)
        self._procs.append((p, kill_with_parent(p)))
        return p

    def _info(self):
        import yt_dlp
        opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
                "js_runtimes": {"node": {}, "deno": {}}, "format": "bestaudio/worst"}
        with yt_dlp.YoutubeDL(opts) as y:
            i = y.extract_info(self.url, download=False)
        return i["entries"][0] if i.get("entries") else i

    def run(self):
        tries = 0
        while not self._halt:
            try:
                i = self._info()
                self.title = i.get("title") or ""
                self.live = bool(i.get("is_live"))
                if self.live and "twitch" in (i.get("extractor") or ""):   # title 只有頻道名
                    self.title = f"{i.get('uploader') or ''} {i.get('description') or ''}".strip()[:120]
                self.duration = i.get("duration") or 0.0
                self.ready.set()
                # yt-dlp 分段下載時會在工作目錄留下片段檔，不要掉在專案資料夾裡
                with tempfile.TemporaryDirectory(prefix="live-subtitles-", ignore_cleanup_errors=True) as tmp:
                    got = self._pump(i, tmp)
                if self._halt:
                    return
                if not self.live:
                    if not got:
                        raise RuntimeError(T("抓不到聲音"))
                    self.done = True
                    return
                tries = 0 if got else tries + 1
            except FileNotFoundError:
                self.on_error(T("找不到 ffmpeg，沒辦法抓影片的聲音"))
                break
            except Exception as e:
                tries += 1
                if tries >= 3 or not self.live:
                    self.on_error(T("抓不到這個網址的聲音：{e}", e=str(e).replace("ERROR: ", "")[:200]))
                    break
            if tries >= 3:
                self.on_error(T("直播已經結束，或是聲音來源中斷了"))
                break
            time.sleep(2)
        self.done = True
        self.ready.set()

    def _pump(self, i, tmp: str) -> bool:
        out = ["-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
        pipe = None
        if self.live:
            heads = "".join(f"{k}: {v}\r\n" for k, v in (i.get("http_headers") or {}).items())
            cmd = ["ffmpeg", "-v", "error", "-headers", heads, "-live_start_index", "-6", "-i", i["url"]]
        else:
            pipe = self._spawn([sys.executable.replace("pythonw", "python"), "-m", "yt_dlp", "-q",
                                "--no-warnings", "--no-playlist", "--js-runtimes", "node", "-N", "8",
                                "-f", "bestaudio/worst", "-o", "-", self.url],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               cwd=tmp)
            cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0"]
        ff = self._spawn(cmd + out, stdin=pipe.stdout if pipe else subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if pipe:
            pipe.stdout.close()
        got, rest = False, b""
        while not self._halt:
            b = ff.stdout.read(32000)
            if not b:
                break
            b = rest + b
            k = len(b) // 2 * 2
            rest = b[k:]
            self._append(np.frombuffer(b[:k], np.int16))
            got = True
        return got

    def stop(self):
        self._halt = True
        for p, _ in self._procs:
            if p.poll() is None:
                p.kill()


# ------------------------------------------------------------------ 對位置
def whiten(S: np.ndarray, width: int) -> np.ndarray:
    """壓平頻譜，背景音樂的長音才不會讓不相干的片段看起來很像。"""
    m = np.abs(S)
    c = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])
    i = np.arange(len(S))
    lo, hi = np.maximum(0, i - width // 2), np.minimum(len(S), i + width // 2 + 1)
    return (S / np.maximum((c[hi] - c[lo]) / (hi - lo), m.max() * 1e-4 + 1e-12)).astype(np.complex64)


def condense(audio: np.ndarray) -> np.ndarray:
    """比對用的版本：只留 200–1900 Hz、壓平頻譜、降到 4 kHz。"""
    n = max(4096, 1 << int(np.ceil(np.log2(len(audio) + 1))))
    m = n // 4
    f = np.fft.rfftfreq(n, 1 / SR)[:m // 2 + 1]
    X = whiten(np.fft.rfft(audio, n)[:m // 2 + 1], max(3, 40 * n // SR)) * ((f > 200) & (f < 1900))
    x = np.fft.irfft(X, m)[:len(audio) // 4]
    return (x / max(float(np.abs(x).max()), 1e-12)).astype(np.float32)


def scores(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """condense 過的 q 放在 x 每個位置的正規化相關係數。"""
    last = len(x) - len(q)
    if last < 0:
        return np.zeros(0)
    m = 1 << int(np.ceil(np.log2(len(x))))
    c = np.fft.irfft(np.fft.rfft(x, m) * np.conj(np.fft.rfft(q, m)), m)[:last + 1]
    e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    energy = e[len(q):] - e[:last + 1]
    return c / np.sqrt(np.maximum(energy, max(energy.max() * 1e-4, 1e-9)) * max(float((q ** 2).sum()), 1e-9))


def match(q: np.ndarray, x: np.ndarray) -> tuple[int, float]:
    """condense 過的 q 在 x 裡最像的位置和正規化相關係數。"""
    s = scores(q, x)
    if not len(s):
        return 0, 0.0
    k = int(np.argmax(s))
    return k, float(s[k])


def correlate(query: np.ndarray, audio: np.ndarray) -> tuple[int, float]:
    k, score = match(condense(query), condense(audio))
    return k * 4, score


def rms(x) -> float:
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


class Locator(threading.Thread):
    """offset = 影片位置 − 時鐘。now() 沒對上時回傳 None。"""

    def __init__(self, src: Source):
        super().__init__(daemon=True, name="locator")
        self.src = src
        self.offset: float | None = None      # 最近一次可信的對應
        self.locked = False
        self.silent = True
        self._chunks: list[np.ndarray] = []   # condense 過的影片，每 CHUNK 秒一段
        self._maybe: float | None = None
        self._near_maybe: float | None = None
        self._pool = ThreadPoolExecutor(4)
        self._ring = np.zeros(0, np.float32)
        self._t_end = time.monotonic()
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._hush = 0                        # 結尾連續完全無聲的取樣數
        self.paused_at: float | None = None   # 完全沒聲音時，時鐘停在這個時間
        self.doubt = False                    # 最近的聲音對不上：可能剛跳轉，先別出新字幕

    def feed(self, x: np.ndarray):
        with self._lock:
            self._ring = np.concatenate([self._ring, x])[-40 * SR:]
            self._t_end = now = time.monotonic()
            loud = np.flatnonzero(np.abs(x) > SILENT)
            if len(loud):
                self._hush = len(x) - 1 - int(loud[-1])
                if self.paused_at is not None:    # 又有聲音：從停下的地方接著走
                    if self.offset is not None:
                        self.offset -= now - self._hush / SR - self.paused_at
                    self.paused_at = None
            else:
                self._hush += len(x)
                # 瀏覽器暫停時就不送聲音了。不等比對失敗，時鐘先停在聲音斷掉的地方，
                # 才不會在暫停時跑出下一句。影片本身的靜音也會停，有聲音時再對一次就好
                if self.paused_at is None and self._hush >= PAUSE * SR:
                    self.paused_at = now - self._hush / SR

    def now(self) -> float | None:
        if not self.locked:
            return None
        return (self.paused_at if self.paused_at is not None else time.monotonic()) + self.offset

    def stop(self):
        self._halt.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _tail(self, seconds, back=0.0):
        with self._lock:
            end = len(self._ring) - int(back * SR)
            return self._ring[max(0, end - int(seconds * SR)):max(0, end)], self._t_end - back

    def run(self):
        miss, n = 0, 0
        while not self._halt.wait(.1):
            if self.paused_at is not None:    # 暫停中，沒東西可比
                continue
            # 完整比對要 1 秒以上的聲音，跳轉後要一陣子才發現；這段時間舊位置的時鐘
            # 還在走，會跑出不該出現的下一句。所以先用最後半秒快速檢查
            fresh = self._fresh() if self.locked else True
            if fresh is not None:             # 太小聲判斷不了，就維持上一次的判斷
                self.doubt = not fresh
            n += 1
            if n % 3:
                continue
            if self.locked and self._track():
                miss = 0
                self._prepare()
                continue
            miss += 1
            # 多半是使用者往前後跳了幾秒：先在附近找，比整支影片找快很多
            if self.offset is not None and not self.src.live and self._near():
                miss = 0
                continue
            if self.locked and miss < 2:
                continue
            self.locked = False               # 對不上就先停字幕，不要繼續播舊位置的
            if not self._search():
                self._prepare()

    def _fresh(self) -> bool | None:
        q, t = self._tail(FRESH)
        if len(q) < FRESH * SR * .9 or rms(q) < QUIET:
            return None
        pos = t + self.offset
        audio, a = self.src.get(pos - FRESH - FRESH_SPAN, pos + FRESH_SPAN)
        s = scores(condense(q), condense(audio))
        if len(s) < 2 * SR // 4:
            return True
        # 分數低、而且附近別處更像，才算跳走了。只看分數的話，遊戲聲或別人講話也會讓分數變低
        k = int(round((pos - FRESH - a) * SR / 4))       # q 該在的位置
        here = s[max(0, k - SR // 40):k + SR // 40 + 1]  # 前後 0.1 秒
        rest = np.concatenate([s[:max(0, k - SR // 10)], s[k + SR // 10:]])
        if not len(here) or not len(rest):
            return True
        return not (here.max() < FRESH_MATCH and rest.max() > here.max())

    def _near(self) -> bool:
        q, t = self._tail(NEAR_QUERY)
        if len(q) < NEAR_QUERY * SR * .9 or rms(q) < SILENT:
            return False
        guess = t + self.offset
        audio, a = self.src.get(guess - NEAR, guess + NEAR)
        if len(audio) < 2 * len(q):
            return False
        k, score = correlate(q, audio)
        new = a + (k + len(q)) / SR - t
        maybe, self._near_maybe = self._near_maybe, new if score >= NEAR_MAYBE else None
        if score >= NEAR_MATCH or (maybe is not None and abs(new - maybe) < .05):
            # 找到的還是原來的位置（聲音裡多半還混著跳轉前的），就不算重新對上
            self.doubt = self.doubt and abs(new - self.offset) < .3
            self.offset, self.locked = new, True
            return True
        return False

    def _prepare(self):
        """影片整支分段先算好，使用者跳轉時才能馬上找到。一次只算一段。"""
        if self.src.live:
            return
        a = len(self._chunks) * CHUNK
        if self.src.end_at >= a + CHUNK + QUERY:
            self._chunks.append(condense(self.src.get(a, a + CHUNK + QUERY)[0]))

    def _track(self) -> bool:
        q, t = self._tail(TRACK)
        pos = t + self.offset                 # q 的結尾應該在影片的這裡
        audio, a = self.src.get(pos - TRACK - .4, pos + .4)
        if len(audio) < len(q) + SR // 10:
            return rms(q) > QUIET             # 超前聲音來源，沒東西可比
        self.silent = rms(q) < SILENT
        if self.silent:
            return rms(audio) < QUIET         # 該有聲音卻沒有：暫停了
        k, score = correlate(q, audio)
        if score < TRACK_MATCH:
            return False
        new = a + (k + len(q)) / SR - t
        self.offset += .5 * (new - self.offset)
        return True

    def _search(self) -> bool:
        q, _ = self._tail(1.0)
        self.silent = rms(q) < SILENT
        if self.silent:
            return False
        # 直播時播放器可能比我們還快，這時要拿更早聽到的聲音才找得到
        for back in (0.0, 10.0, 20.0, 30.0) if self.src.live else (0.0,):
            q, t = self._tail(QUERY, back)
            loud = np.flatnonzero(np.abs(q) > SILENT)
            q = q[loud[0]:] if len(loud) else q[:0]   # 剛按播放時，前面的靜音不要拿來比
            if len(q) < 2 * SR:
                return False
            # 剛跳轉時 4 秒裡還混著舊位置的聲音，先用最後 2.2 秒找，很像才採用
            score, pos = self._find(q[-int(2.2 * SR):])
            if score < .6:
                score, pos = self._find(q)
            maybe, self._maybe = self._maybe, pos - t if score >= FIND_MAYBE else None
            if score >= FIND_MATCH or (score >= FIND_MAYBE and maybe is not None
                                       and abs(pos - t - maybe) < .05):
                same = self.offset is not None and abs(pos - t - self.offset) < .3
                self.doubt = self.doubt and same
                self.offset, self.locked = pos - t, True
                return True
        return False

    def _find(self, q) -> tuple[float, float]:
        """(分數, q 結尾在影片裡的位置)。由上次的位置往外找，夠像就提早收工。"""
        lo, hi = self.src.start_at, self.src.end_at
        guess = time.monotonic() + self.offset if self.offset is not None else lo
        starts = sorted(np.arange(lo, max(lo + .1, hi - 2), CHUNK), key=lambda s: abs(s + CHUNK / 2 - guess))
        q4 = condense(q)

        def one(a):
            i = int(a // CHUNK)
            if not self.src.live and i < len(self._chunks):
                x, a0 = self._chunks[i], a
            else:
                audio, a0 = self.src.get(a, a + CHUNK + QUERY)
                if len(audio) < len(q):
                    return 0.0, 0.0
                x = condense(audio)
            k, score = match(q4, x)
            return score, a0 + k / (SR / 4) + len(q) / SR

        best = (0.0, 0.0)
        for i in range(0, len(starts), 4):
            if self._halt.is_set():
                break
            best = max(best, *self._pool.map(one, starts[i:i + 4]), key=lambda b: b[0])
            if best[0] > .75:
                break
        return best


# ------------------------------------------------------------------ 先翻好
@dataclass
class Cue:
    start: float
    end: float
    en: str
    zh: str = ""
    error: str = ""


def split_cues(words, bound_next: float | None, whole: bool) -> tuple[list[list], int]:
    """把辨識出的字分成句子；回傳 (句子們, 用掉幾個字)。whole=True 時全部用掉。"""
    out, i = [], 0
    for k, (w, s, e) in enumerate(words):
        if ends_sentence(w) and (whole or (bound_next is not None and bound_next - e >= SETTLE)):
            out.append(words[i:k + 1])
            i = k + 1
    if whole and i < len(words):
        out.append(words[i:])
        i = len(words)
    parts = []
    for s in out:
        while s[-1][2] - s[0][1] > CUE_SECONDS and len(s) >= 8:
            mid = (s[0][1] + s[-1][2]) / 2
            # 優先切在靠中間的逗號，沒有就切在停頓最長的地方
            rng = range(3, len(s) - 3)
            commas = [k for k in rng if s[k - 1][0].endswith(",")]
            k = min(commas, key=lambda k: abs(s[k][1] - mid)) if commas else \
                max(rng, key=lambda k: s[k][1] - s[k - 1][2] - abs(s[k][1] - mid) * .05)
            parts.append(s[:k])
            s = s[k:]
        parts.append(s)
    return parts, i


class Ahead:
    def __init__(self, url, rec, backend, topic, emit):
        self.rec, self.b, self.topic, self.emit = rec, backend, topic, emit
        self.src = Source(url, lambda m: emit("error", m))
        self.loc = Locator(self.src)
        self.glossary = load_glossary()
        self.cues: list[Cue] = []
        self.spans: list[list[float]] = []    # 已經處理過的時間範圍，排序且不重疊
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self.feed = self.loc.feed
        self.label = ""
        self.leads: deque = deque(maxlen=8)

    def start(self):
        self.src.start()
        self.loc.start()
        threading.Thread(target=self._guard, args=(self._work,), daemon=True, name="ahead").start()
        threading.Thread(target=self._guard, args=(self._show,), daemon=True, name="show").start()

    def stop(self):
        self._halt.set()
        self.src.stop()
        self.loc.stop()

    def _guard(self, fn):
        try:
            fn()
        except Exception as e:
            self.emit("error", T("先聽功能停止：{e}", e=f"{type(e).__name__}: {e}"))
        finally:
            if fn == self._work:
                self.b.close()

    # ---- 辨識＋翻譯
    def _covered(self, t: float) -> float:
        """從 t 開始連續處理好到哪裡。"""
        for a, b in self.spans:
            if a - .05 <= t < b:
                t = b
        return t

    def _cover(self, a, b):
        self.spans.append([a, b])
        self.spans.sort()
        out = []
        for s in self.spans:
            if out and s[0] <= out[-1][1] + .05:
                out[-1][1] = max(out[-1][1], s[1])
            else:
                out.append(s)
        self.spans = out[-200:]

    def _work(self):
        self.src.ready.wait()
        context: deque = deque(maxlen=4)
        last, prev_end, tried, seen = None, None, 0.0, 0.0
        while not self._halt.is_set():
            pos = self.loc.now()
            if pos is not None:
                seen = pos
            elif self.src.live:               # 還沒對上：直播接著翻最新的
                pos = max(self.src.start_at, self.src.end_at - 20)
            else:                             # 影片從上次看到的地方（或開頭）翻起
                pos = seen
            at = max(self._covered(max(self.src.start_at, pos)), self.src.start_at)
            have = self.src.end_at - at
            if at - pos > LOOK_AHEAD or have <= (0.05 if self.src.done else 1.0) or \
                    (have < WINDOW and not self.src.done and self.src.end_at - tried < .5):
                if self._halt.wait(.1):
                    return
                continue
            tried = self.src.end_at
            if prev_end is None or abs(at - prev_end) > .05:
                last = None                   # 跳到別的地方，前文不算數
                context.clear()
                # 多半落在句子中間，往前多聽一點才接得到句首
                at = max([self.src.start_at, at - 2.5] + [b for _, b in self.spans if b <= at + .05])
            wall = min([a for a, _ in self.spans if a > at + .05], default=1e9)   # 後面已經翻過的不要重複
            end = min(at + WINDOW, self.src.end_at, wall)
            s0 = max(self.src.start_at, end - np.ceil(end - at + LEFT_CONTEXT))
            audio, off = self.src.get(s0, end)
            words = [(w, s + off, e + off) for w, s, e in self.rec.words(audio) if s + off >= at]
            words = drop_echo(words, last)
            full = end - at >= WINDOW - .1
            final = end >= wall or (self.src.done and end >= self.src.end_at - .05)
            if not words:
                if full or final:
                    prev_end = end if final else end - 1.0
                    self._cover(at, prev_end)
                elif have > 3:                # 直播：沒人講話就往前走，留一點免得切到字
                    prev_end = end - 1.0
                    self._cover(at, prev_end)
                continue
            parts, used = split_cues(words, end, final)
            if not used:
                # 直播沒有那麼多時間等句子講完，領先多少就等多少
                room = (at - pos) + have - 1.5 if self.src.live and self.loc.locked else WINDOW
                if not full and have < max(3.0, min(WINDOW, room)):
                    continue
                keep = max(range(len(words) // 2, len(words)), key=lambda k: (
                    words[k - 1][0].endswith(","), words[k][1] - words[k - 1][2])) if len(words) > 3 else len(words)
                parts, _ = split_cues(words[:keep], None, True)
                used = keep
            last = words[used - 1]
            stop = (last[1] + words[used][1]) / 2 if used < len(words) else min(end, last[2] + .2)
            for p in parts:
                if self._halt.is_set():
                    return
                cue = Cue(p[0][1], p[-1][2], text_of(p))
                if not cue.en or FILLER.match(cue.en):
                    continue
                try:
                    cue.zh = self.b.translate(cue.en, tuple(context), self.topic or self.src.title,
                                              glossary_hits(cue.en, self.glossary))
                except Exception as e:
                    cue.error = str(e)
                context.append(cue.en)
                with self._lock:
                    self.cues.append(cue)
            prev_end = stop
            self._cover(at, stop)

    # ---- 時間到就顯示
    def _show(self):
        sid, prev, at, shown, told, warned = 0, None, 0.0, deque(maxlen=50), 0.0, False
        while not self._halt.wait(.04):
            pos = self.loc.now()
            if time.monotonic() - told > 1.0:
                told = time.monotonic()
                warned = self._report(pos, warned)
            if pos is None or self.loc.doubt:
                continue
            jumped = prev is None or not -1 < pos - prev < time.monotonic() - at + 1
            if jumped:
                shown.clear()                 # 跳轉過，同一句可以再出現一次
            with self._lock:
                due = [c for c in self.cues if c.start - .1 <= pos < max(c.end, c.start + 1) + 1.0
                       and not any(c is s for s in shown)]
            due.sort(key=lambda c: c.start)
            if jumped:                        # 只顯示最新的一句，前面的也算顯示過，不要晚一步又冒出來
                shown.extend(due[:-1])
                due = due[-1:]
            for c in due:
                sid += 1
                shown.append(c)
                self.emit("final", {"id": sid, "en": c.en, "t": c.end, "audio_end": c.end})
                self.emit("final_zh", {"id": sid, "zh": c.zh, "error": c.error or None})
            prev, at = pos, time.monotonic()

    def _report(self, pos, warned) -> bool:
        s = self.src
        detail = T("{title}　{label}", title=s.title, label=self.label)
        if not s.ready.is_set():
            self.emit("status", T("正在讀取影片資訊…"))
            return warned
        if pos is None:
            self.leads.clear()
            if self.loc.silent:
                m = T("已經先聽好了，請在瀏覽器播放") if self.cues else T("正在先聽影片…")
            else:
                m = T("正在比對你播到哪裡…")
            self.emit("status", T("{main}　|　{detail}", main=m, detail=detail))
            return warned
        lead = s.end_at - pos if s.live else self._covered(pos) - pos
        h, r = divmod(int(max(0, pos)), 3600)
        at = T("直播") if s.live else (f"{h}:" if h else "") + f"{r // 60:02d}:{r % 60:02d}"
        self.emit("status", T("{main}　|　{detail}", detail=detail,
                                main=T("已對準 {at}，領先 {lead} 秒", at=at, lead=round(max(0, lead)))))
        # 直播是一段一段到的，領先秒數會上下跳，看最近幾秒的最低點才準
        self.leads.append(lead)
        low = min(self.leads)
        if s.live and len(self.leads) == self.leads.maxlen:
            if low < SAFE_LEAD - 2 and not warned:
                self.emit("error", T("播放器太接近直播現場，有些字幕會慢 1–3 秒。在瀏覽器按暫停，等約 {wait} 秒再播放，就能同步。",
                                     wait=int(SAFE_LEAD + 3 - low)))
                return True
            if low >= SAFE_LEAD - 1 and warned:
                self.emit("notice_off", None)
                return False
        return warned
