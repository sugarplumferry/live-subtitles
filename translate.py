"""翻譯後端與排程。

LocalLLM：本機 llama-server + Hy-MT3，會參考前文、主題與詞彙表。
Google  ：免費端點，逐句翻，沒有上下文。
"""
from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

from i18n import T

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "bin" / "llama" / "llama-server.exe"
MODELS = ROOT / "models"
GLOSSARY = ROOT / "glossary.txt"
TARGETS = {"zh-TW": "繁体中文", "zh-CN": "简体中文", "ja": "日语", "ko": "韩语"}


def load_glossary(path: Path = GLOSSARY) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            en, zh = (p.strip() for p in line.split("=", 1))
            # 「Kog'Maw | Cockmore = 寇格魔」：後面幾個是常聽錯的寫法
            out += [(e.strip(), zh) for e in en.split("|") if e.strip() and zh]
    return out


def glossary_hits(text: str, glossary) -> list[tuple[str, str]]:
    return [(en, zh) for en, zh in glossary
            if re.search(rf"(?<!\w){re.escape(en)}(?!\w)", text, re.I)]


def build_prompt(text, target, context=(), topic="", terms=()) -> str:
    """Hy-MT3 模型卡的「背景資訊」格式，前面加上術語對照。"""
    bg = ["英语直播或影片的口语内容。"]
    if topic:
        bg.append(f"主题：{topic}")
    if context:
        bg.append("前文：\n" + "\n".join(context))
    head = ""
    if terms:
        head = "参考下面的翻译：\n" + "\n".join(f"{a} 翻译成 {b}" for a, b in terms) + "\n\n"
    return (f"{head}【背景信息】\n" + "\n".join(bg) +
            f"\n\n请结合背景信息将以下文本翻译为{TARGETS[target]}，"
            f"注意只需要输出翻译后的结果，不要额外解释。\n\n【待翻译文本】\n{text}")


class Google:
    name = "Google"
    partial_gap = 0.8          # 免費端點有流量限制，暫時譯文不要打太密

    def __init__(self, target):
        self.target = target

    def translate(self, text, context=(), topic="", terms=()):
        url = ("https://translate.googleapis.com/translate_a/single?client=gtx&sl=en"
               f"&tl={self.target}&dt=t&q={urllib.parse.quote(text)}")
        with urllib.request.urlopen(url, timeout=5) as r:
            return "".join(p[0] for p in json.load(r)[0] if p[0])

    def close(self):
        pass


class LocalLLM:
    partial_gap = 0.25

    def __init__(self, target, model: Path, url: str | None = None, gpu=True):
        self.target, self.name = target, model.stem
        self.proc = None
        self._cc = None
        if target == "zh-TW":
            from opencc import OpenCC
            self._cc = OpenCC("s2twp")     # 模型偶爾夾簡體，統一轉成台灣用字
        if url:
            self.url = url
            return
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.proc = subprocess.Popen(
            [str(SERVER), "-m", str(model), "-c", "4096", "-np", "1",
             *(["-ngl", "99"] if gpu else ["--device", "none", "-t", "8"]),
             "--host", "127.0.0.1", "--port", str(port), "--jinja"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW)
        self._job = kill_with_parent(self.proc)
        deadline = time.monotonic() + 90
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(T("llama-server 啟動失敗（可能是顯示記憶體不足）"))
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1).close()
                return
            except OSError:
                if time.monotonic() > deadline:
                    self.close()
                    raise RuntimeError(T("llama-server 啟動逾時"))
                time.sleep(0.3)

    def translate(self, text, context=(), topic="", terms=()):
        body = {"messages": [{"role": "user", "content":
                              build_prompt(text, self.target, context, topic, terms)}],
                "temperature": 0, "repeat_penalty": 1.05,
                "max_tokens": 60 + 4 * len(text.split())}
        req = urllib.request.Request(self.url + "/v1/chat/completions",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as r:
            out = json.load(r)["choices"][0]["message"]["content"].strip()
        return self._cc.convert(out) if self._cc else out

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class NoTranslation:
    name = "關閉"
    partial_gap = 0

    def translate(self, *a, **k):
        return ""

    def close(self):
        pass


def local_models() -> list[Path]:
    """由大到小，大的翻得比較好。"""
    if not SERVER.exists():
        return []
    return sorted(MODELS.glob("*.gguf"), key=lambda m: -m.stat().st_size)


def free_vram_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def fitting(models: list[Path], free_mb: int | None) -> list[Path]:
    """只留放得進顯示記憶體的模型，另外留 1 GB 給遊戲和瀏覽器。"""
    if free_mb is None:
        return models[-1:]
    return [m for m in models if m.stat().st_size / 2**20 + 850 + 1024 <= free_mb]


def kill_with_parent(proc):
    """主程式不管怎麼結束，llama-server 都跟著關，不會留在背景佔顯示記憶體。"""
    import ctypes
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job = k.CreateJobObjectW(None, None)
    info = (ctypes.c_byte * 144)()                  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    ctypes.c_uint32.from_buffer(info, 16).value = 0x2000   # KILL_ON_JOB_CLOSE
    k.SetInformationJobObject(job, 9, info, 144)
    k.AssignProcessToJobObject(job, int(proc._handle))
    return job                                      # 控制代碼留著，程式結束時才會關閉


def start_local(target: str, choice: str, emit):
    """choice 是模型名稱或 auto。顯示記憶體放不下就改用處理器跑最小的，都不行才回傳 None。"""
    models = local_models()
    if not models:
        return None
    wanted = [m for m in models if m.stem == choice] or fitting(models, free_vram_mb())
    for m in wanted:
        try:
            return LocalLLM(target, m)
        except Exception as e:
            emit("error", T("{name} 無法啟動：{e}", name=m.stem, e=e))
    try:
        b = LocalLLM(target, models[-1], gpu=False)
        emit("error", T("顯示記憶體不足，翻譯改用處理器跑，會慢一點。關掉其他吃顯示卡的程式再重新開始，就會恢復。"))
        return b
    except Exception as e:
        emit("error", T("本機翻譯無法啟動：{e}", e=e))
        return None


class GoogleOrLocal:
    """Google 常常會擋掉免費請求（429）；一被擋就換成本機模型，同一句馬上重翻。"""

    def __init__(self, target, emit):
        self.target, self.emit = target, emit
        self.b, self.name, self.partial_gap = Google(target), Google.name, Google.partial_gap

    def translate(self, *a):
        try:
            return self.b.translate(*a)
        except urllib.error.HTTPError as e:
            if e.code != 429 or not isinstance(self.b, Google):
                raise
            local = start_local(self.target, "auto", self.emit)
            if local is None:
                raise
            self.b, self.name, self.partial_gap = local, local.name, local.partial_gap
            self.emit("error", T("Google 翻譯暫時擋掉這台電腦的請求，已自動改用本機翻譯。"))
            return self.b.translate(*a)

    def close(self):
        self.b.close()


def make_backend(choice: str, target: str, emit):
    """只有使用者自己選 Google 時，文字才會送出去。"""
    if choice == "off":
        return NoTranslation()
    if choice == "google":
        return GoogleOrLocal(target, emit)
    b = start_local(target, choice, emit)
    if b is None:
        emit("error", T("沒有可用的本機翻譯模型，先只顯示原文。"))
        return NoTranslation()
    return b


def agreed(shown: str, before: str, now: str) -> str:
    """講到一半的中文只顯示前後兩次譯文開頭相同的部分，已經顯示的字在定稿前不再改。

    每次都是整句重翻，直接顯示會整句跳來跳去：實測每 100 字會改掉 107 字，這樣做剩 6 字，
    代價是第一段中文晚約 0.5 秒出現。
    """
    n = next((i for i, (a, b) in enumerate(zip(before, now)) if a != b), min(len(before), len(now)))
    same = now[:n].rstrip("。！？….!? ")       # 句子還沒完，句尾標點不可信
    return same if same.startswith(shown) else shown


class TranslateWorker(threading.Thread):
    """定稿依序翻、一句不漏；暫時譯文只翻最新的，而且讓路給定稿。"""

    def __init__(self, backend, topic, emit):
        super().__init__(daemon=True, name="translate")
        self.b, self.topic, self.emit = backend, topic, emit
        self.glossary = load_glossary()
        self.context: deque[str] = deque(maxlen=4)
        self._finals: deque = deque()
        self._partial = None
        self._cv = threading.Condition()
        self._halt = False
        self._last_partial = 0.0
        self._draft = (None, "", "")          # 講到一半的句子：編號、上一次譯文、已經顯示的部分

    def final(self, sid, text):
        with self._cv:
            self._finals.append((sid, text))
            if self._partial and self._partial[0] <= sid:
                self._partial = None
            self._cv.notify()

    def partial(self, sid, text):
        if len(text.split()) < 3 or not self.b.partial_gap:
            return
        with self._cv:
            self._partial = (sid, text)
            self._cv.notify()

    def stop(self):
        with self._cv:
            self._halt = True
            self._cv.notify()
        if threading.current_thread() is not self and not self.is_alive():
            self.b.close()

    def _next(self):
        with self._cv:
            while not self._halt:
                if self._finals:
                    return "final", *self._finals.popleft()
                wait = None
                if self._partial:
                    wait = self._last_partial + self.b.partial_gap - time.monotonic()
                    if wait <= 0:
                        sid, text = self._partial
                        self._partial = None
                        return "partial", sid, text
                self._cv.wait(wait)
        return None

    def run(self):
        try:
            while (job := self._next()):
                kind, sid, text = job
                terms = glossary_hits(text, self.glossary)
                try:
                    zh = self.b.translate(text, tuple(self.context), self.topic, terms)
                except Exception as e:
                    if kind == "final":
                        self.emit("final_zh", {"id": sid, "zh": "", "error": str(e)})
                        self.context.append(text)
                    self._last_partial = time.monotonic() + 1.0
                    continue
                if kind == "final":
                    self.context.append(text)
                    self.emit("final_zh", {"id": sid, "zh": zh})
                else:
                    self._last_partial = time.monotonic()
                    old, before, shown = self._draft
                    if old != sid:
                        before = shown = ""
                    text = agreed(shown, before, zh)
                    self._draft = (sid, zh, text)
                    if text != shown:
                        self.emit("partial_zh", {"id": sid, "zh": text})
        finally:
            self.b.close()
