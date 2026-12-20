"""即時字幕引擎：系統聲音 → 英文辨識 → 斷句 → 翻譯。

每個階段一條執行緒，用 queue 串接；UI 只收 emit(kind, data) 事件：
  status   str
  error    str
  notice_off None                  剛才的 error 已經解決
  level    float                   收到的音量（RMS），每秒約 50 次
  partial  {"id", "en"}            講到一半的英文（會一直改寫）
  partial_zh {"id", "zh"}          講到一半的暫時譯文
  final    {"id", "en", "audio_end"}  定稿英文
  final_zh {"id", "zh"}            定稿譯文
"""
from __future__ import annotations

import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from i18n import T

SR = 16000
HOP = 512                 # Silero VAD 的固定視窗（32 ms）
SPEECH_ON, SPEECH_OFF = 0.5, 0.35
END_SILENCE = 0.45        # 停頓多久算講完一句
LEFT_CONTEXT = 2.0        # 辨識時往前多聽幾秒
PRE_ROLL = 0.35           # 句首往前多留一點，避免吃掉第一個字
ECHO = 0.3                # 同一個字在這麼短的時間內又出現，是重複辨識不是講了兩次
GPU_MEM_LIMIT = 3000 * 1024 * 1024

# 縮寫後面的句點不是句尾
ABBREV = {"mr.", "mrs.", "ms.", "dr.", "vs.", "st.", "etc.", "e.g.", "i.e."}


@dataclass(frozen=True)
class Pace:
    every: float      # 多久重新辨識一次
    settle: float     # 標點後面至少還有這麼多聲音，才相信那個標點
    quick: float      # 停頓這麼久而且句子完整，就不等 END_SILENCE
    clause: float     # 超過這個長度，逗號也可以切
    longest: float    # 一直不停頓時的強制切點


LIVE = Pace(.30, .70, END_SILENCE, 7.0, 12.0)    # 邊講邊更新
# 整句模式要定稿才看得到，所以每一步都縮短。再縮（settle .2）實測不會更快，只會更碎
WHOLE = Pace(.20, .35, .20, 2.5, 6.0)


# ------------------------------------------------------------------ 收音
def list_outputs() -> list[str]:
    import pyaudiowpatch as pa
    p = pa.PyAudio()
    try:
        return [d["name"].replace(" [Loopback]", "")
                for d in p.get_loopback_device_info_generator()]
    finally:
        p.terminate()


class LoopbackCapture(threading.Thread):
    """擷取 Windows 正在播放的聲音（WASAPI loopback），輸出 16 kHz 單聲道。

    沒有聲音播放時 WASAPI 不會送資料，所以由這裡補靜音，斷句才會往前走；
    持續沒資料時順便檢查預設輸出是否換了裝置。
    """

    def __init__(self, sink, device: str | None, on_status):
        super().__init__(daemon=True, name="capture")
        self.sink, self.device, self.on_status = sink, device, on_status
        self._halt = threading.Event()

    def stop(self):
        self._halt.set()

    def _find(self, p):
        if self.device:
            for d in p.get_loopback_device_info_generator():
                if d["name"].replace(" [Loopback]", "") == self.device:
                    return d
            raise RuntimeError(T("找不到輸出裝置：{name}", name=self.device))
        return p.get_default_wasapi_loopback()

    def run(self):
        current = None
        while not self._halt.is_set():
            try:
                current = self._session(current)
            except Exception as e:  # 裝置被拔掉或切換時重連
                self.on_status(T("收音中斷，重新連線：{e}", e=e))
                current = None
                self._halt.wait(1.0)

    def _session(self, previous):
        import pyaudiowpatch as pa
        import soxr
        p = pa.PyAudio()
        stream = None
        try:
            dev = self._find(p)
            rate, ch = int(dev["defaultSampleRate"]), dev["maxInputChannels"]
            raw: queue.Queue[bytes] = queue.Queue()

            def cb(data, frames, info, status):
                raw.put(data)
                return None, pa.paContinue

            stream = p.open(format=pa.paFloat32, channels=ch, rate=rate, input=True,
                            input_device_index=dev["index"],
                            frames_per_buffer=rate // 50, stream_callback=cb)
            if dev["name"] != previous:
                self.on_status(T("收音中：{name}", name=dev["name"].replace(" [Loopback]", "")))
            rs = soxr.ResampleStream(rate, SR, 1, dtype="float32")
            last_data = time.monotonic()
            padded_until = last_data
            while not self._halt.is_set():
                try:
                    data = raw.get(timeout=0.1)
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_data > 0.15:
                        n = int((now - max(padded_until, last_data)) * SR)
                        self.sink(np.zeros(n, np.float32))
                        padded_until = now
                    if now - last_data > 3.0:
                        return dev["name"]   # 重開一次，跟上預設裝置的變更
                    continue
                last_data = padded_until = time.monotonic()
                x = np.frombuffer(data, np.float32).reshape(-1, ch)
                # 7.1 裝置播立體聲時其他聲道是空的，用相加而不是平均，音量才不會變小
                mono = np.clip(x.sum(axis=1) / min(ch, 2), -1.0, 1.0)
                self.sink(rs.resample_chunk(mono))
            return dev["name"]
        finally:
            if stream is not None:
                stream.close()
            p.terminate()


# ------------------------------------------------------------------ 辨識
class Recognizer:
    def __init__(self, device: str = "auto"):
        import onnx_asr
        import onnxruntime as rt
        rt.set_default_logger_severity(3)
        rt.preload_dlls()
        so = rt.SessionOptions()
        so.log_severity_level = 3
        so.enable_mem_pattern = False
        cuda = ("CUDAExecutionProvider", {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
            "gpu_mem_limit": str(GPU_MEM_LIMIT),
        })
        # 刻意不用 int8 版：在這台機器的 CPU 上只會輸出空字串。
        def load(providers):
            m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2",
                                    sess_options=so, providers=providers)
            m.recognize(np.zeros(SR, np.float32), sample_rate=SR)
            return m
        self.device = "cpu"
        model = None
        if device != "cpu" and "CUDAExecutionProvider" in rt.get_available_providers():
            try:
                model = load([cuda, "CPUExecutionProvider"])
                self.device = "cuda"
            except Exception:
                if device == "cuda":
                    raise
        self._model = (model or load(["CPUExecutionProvider"])).with_timestamps()
        from huggingface_hub import hf_hub_download
        vad_opt = rt.SessionOptions()
        vad_opt.intra_op_num_threads = 1
        self._vad = rt.InferenceSession(
            hf_hub_download("istupakov/silero-vad-onnx", "silero_vad.onnx"),
            vad_opt, providers=["CPUExecutionProvider"])
        for sec in (3, 4, 5, 8, 14):     # 暖機，避免第一句特別慢
            self.words(np.zeros(sec * SR, np.float32))

    def words(self, audio: np.ndarray) -> list[tuple[str, float, float]]:
        """回傳 [(字, 開始秒, 結束秒)]。"""
        r = self._model.recognize(audio, sample_rate=SR)
        toks, starts = r.tokens or [], r.timestamps or []
        ends = getattr(r, "end_timestamps", None) or starts
        out: list[list] = []
        for t, s, e in zip(toks, starts, ends):
            t = t.replace("\u2581", " ")
            if t.startswith(" ") or not out:
                out.append([t.strip(), float(s), float(e)])
            else:
                out[-1][0] += t
                out[-1][2] = float(e)
        return [tuple(w) for w in out if w[0]]


class Vad:
    def __init__(self, session):
        self.s = session
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.ctx = np.zeros((1, HOP // 8), np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        f = frame[None, :]
        out, self.state = self.s.run(
            ["output", "stateN"],
            {"input": np.concatenate((self.ctx, f), axis=1), "state": self.state, "sr": [SR]})
        self.ctx = f[:, -HOP // 8:].copy()
        return float(out[0, 0])


def text_of(words) -> str:
    return " ".join(w[0] for w in words)


def ends_sentence(word: str) -> bool:
    return word[-1] in ".?!" and word.lower() not in ABBREV


def find_cut(words, now: float, duration: float, pace: Pace = LIVE) -> int:
    """可以先定稿的字數；0 表示還不能切。

    講話不停頓的實況主不會給靜音，所以靠標點切：句號後面還有足夠的聲音時，
    模型已經看過下文，那個句號才可信。
    """
    if len(words) < 2:
        return 0
    for i in range(len(words) - 2, -1, -1):
        if ends_sentence(words[i][0]) and now - words[i][2] >= pace.settle:
            return i + 1
    if duration >= pace.clause:
        for i in range(len(words) - 2, 3, -1):
            if words[i][0].endswith(",") and now - words[i][2] >= pace.settle:
                return i + 1
    if duration >= pace.longest:
        # 強制切：選後半段間隔最大的地方，不切在字中間
        lo = len(words) // 2
        return max(range(lo, len(words) - 1),
                   key=lambda i: words[i + 1][1] - words[i][2], default=len(words) - 2) + 1
    return 0


def drop_echo(words, last):
    """切句後重新辨識，上一句的最後一個字有時會飄過邊界再出現一次，拿掉它。"""
    bare = lambda w: w.lower().strip(".,?!")
    if words and last and words[0][1] - last[1] < ECHO and bare(words[0][0]) == bare(last[0]):
        return words[1:]
    return words


FILLER = re.compile(r"^(?:(?:uh|um|mm|hmm|mhm|mm-hmm|uh-huh|ah|oh|er)[\s,.!?]*)+$", re.I)


class Segmenter(threading.Thread):
    """VAD + 滾動辨識。clock 記錄音訊時間，供延遲測試使用。"""

    def __init__(self, rec: Recognizer, emit, on_partial, on_final):
        super().__init__(daemon=True, name="asr")
        self.rec, self.emit = rec, emit
        self.on_partial, self.on_final = on_partial, on_final
        self.q: queue.Queue = queue.Queue()
        self.vad = Vad(rec._vad)
        self.seg_id = 0
        self.stable = False

    def feed(self, x: np.ndarray):
        self.q.put(x)

    def stop(self):
        self.q.put(None)

    def run(self):
        try:
            self._run()
        except Exception as e:
            self.emit("error", T("辨識停止：{e}", e=f"{type(e).__name__}: {e}"))

    def _decode(self):
        """辨識目前這一句，回傳絕對時間（秒）的字。

        視窗固定取整秒，多出來的長度用前面的真實聲音補：
        長度種類少，GPU 記憶體不會一直長；補零則會破壞模型的音量正規化，
        而且前文能讓句首聽得更準。已定稿的字再用時間濾掉。
        """
        end = self.hist_start + len(self.hist)
        need = end - int(self.bound * SR) + int(LEFT_CONTEXT * SR)
        start = max(self.hist_start, end - -(-need // SR) * SR)
        audio = self.hist[start - self.hist_start:]
        off = start / SR
        words = [(w, s + off, e + off) for w, s, e in self.rec.words(audio)
                 if s + off >= self.bound]
        return drop_echo(words, self.last_word)

    def _run(self):
        pend = np.zeros(0, np.float32)
        self.hist = np.zeros(0, np.float32)   # 最近的聲音，絕對位置從 hist_start 起算
        self.hist_start = 0
        self.last_word = None                 # 上一句的最後一個字
        self.bound = 0.0                      # 這個時間之前的字都已經定稿
        speaking, silence, last_dec = False, 0.0, 0.0
        last_text = ""
        checked = False                       # 這次停頓已經試過提早收句
        while True:
            x = self.q.get()
            stop = x is None
            chunks = [] if stop else [x]
            while not stop:          # 落後時一次把積壓的音訊吃完
                try:
                    y = self.q.get_nowait()
                except queue.Empty:
                    break
                if y is None:
                    stop = True
                else:
                    chunks.append(y)
            pend = np.concatenate([pend, *chunks])
            pace = WHOLE if self.stable else LIVE
            ended, used = False, 0
            t0 = (self.hist_start + len(self.hist)) / SR
            while len(pend) - used >= HOP and not ended:
                frame = pend[used:used + HOP]
                used += HOP
                now = t0 + used / SR
                prob = self.vad(frame)
                if not speaking:
                    if prob >= SPEECH_ON:
                        speaking, silence = True, 0.0
                        self.bound = max(self.bound, now - HOP / SR - PRE_ROLL)
                        last_dec, last_text = now, ""
                        self.seg_id += 1
                else:
                    silence = 0.0 if prob >= SPEECH_OFF else silence + HOP / SR
                    ended = silence >= END_SILENCE
                    checked = checked and silence > 0
            self.hist = np.concatenate([self.hist, pend[:used]])
            pend = pend[used:]
            now = (self.hist_start + len(self.hist)) / SR
            if len(pend) >= HOP:     # 這一輪剛好講完，剩下的下一輪處理
                self.q.put(np.zeros(0, np.float32))
            if speaking and (ended or stop):
                self._finish(self._decode(), now)
                self.bound = now - (END_SILENCE / 2 if ended else 0)
                speaking = False
            elif speaking and silence >= pace.quick and not checked:
                checked, last_dec = True, now
                words = self._decode()
                if words and ends_sentence(words[-1][0]):
                    self._finish(words, now)
                    self.bound = now - silence / 2
                    speaking = False
            elif speaking and now - last_dec >= pace.every:
                last_dec = now
                words = self._decode()
                cut = find_cut(words, now, now - self.bound, pace)
                if cut:
                    self._finish(words[:cut], now)
                    self.seg_id += 1
                    # 下次重新辨識時字的時間會稍微飄移，邊界放在前後兩字起點的正中間最安全
                    self.bound = (words[cut - 1][1] + words[cut][1]) / 2
                    words = words[cut:]
                text = text_of(words)
                if text and text != last_text:
                    last_text = text
                    self.emit("partial", {"id": self.seg_id, "en": text})
                    if not self.stable:
                        self.on_partial(self.seg_id, text)
            # 丟掉用不到的舊聲音
            keep = int(((self.bound if speaking else now) - LEFT_CONTEXT - 2) * SR)
            if keep - self.hist_start > 5 * SR:
                self.hist = self.hist[keep - self.hist_start:]
                self.hist_start = keep
            if stop:
                return

    def _finish(self, words, t_audio):
        if words:
            self.last_word = words[-1]
        text = text_of(words)
        if not text or FILLER.match(text):
            self.emit("drop", {"id": self.seg_id})
            return
        self.emit("final", {"id": self.seg_id, "en": text, "t": t_audio,
                            "audio_end": t_audio})
        self.on_final(self.seg_id, text)


# ------------------------------------------------------------------ 整合
@dataclass
class Settings:
    device_name: str | None = None
    asr_device: str = "auto"
    target: str = "zh-TW"
    translator: str = "auto"
    topic: str = ""
    url: str = ""            # 有網址就先抓聲音提前翻，見 ahead.py
    stable: bool = False     # 整句模式：只要定稿，不翻講到一半的


class Engine:
    def __init__(self, settings: Settings, emit):
        self.s, self.emit = settings, emit
        self.capture = self.seg = self.tr = None
        self._stopped = False

    def start(self):
        threading.Thread(target=self._start, daemon=True, name="boot").start()

    def _start(self):
        from translate import TranslateWorker, make_backend
        try:
            self.emit("status", T("載入語音模型…（第一次會下載約 2.5 GB）"))
            rec = Recognizer(self.s.asr_device)
            if self._stopped:
                return
            self.emit("status", T("準備翻譯…"))
            backend = make_backend(self.s.translator, self.s.target, self.emit)
            label = T("辨識 {dev}・翻譯 {name}", dev=rec.device.upper(), name=T(backend.name))
            if self.s.url:
                from ahead import Ahead
                self.tr = Ahead(self.s.url, rec, backend, self.s.topic, self.emit)
                self.tr.label = label
                self.capture = LoopbackCapture(self._feed, self.s.device_name, lambda m: None)
                self.tr.start()
                self.capture.start()
                if self._stopped:
                    self.stop()
                return
            self.tr = TranslateWorker(backend, self.s.topic, self.emit)
            self.tr.start()
            if self._stopped:
                self.tr.stop()
                return
            self.seg = Segmenter(rec, self.emit, self.tr.partial, self.tr.final)
            self.seg.stable = self.s.stable
            self.seg.start()
            self.capture = LoopbackCapture(self._feed, self.s.device_name,
                                           lambda m: self.emit("status", T("{main}　|　{detail}", main=m, detail=label)))
            self.capture.start()
            if self._stopped:
                self.stop()
        except Exception as e:
            self.emit("error", T("啟動失敗：{e}", e=f"{type(e).__name__}: {e}"))
            self.emit("stopped", None)

    def _feed(self, x):
        if len(x):
            self.emit("level", float(np.sqrt(np.mean(x * x))))
        (self.seg or self.tr).feed(x)

    def stop(self):
        self._stopped = True
        for part in (self.capture, self.seg, self.tr):
            if part:
                part.stop()
