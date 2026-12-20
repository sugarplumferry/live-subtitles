"""介面文字。程式裡直接寫中文，T() 依介面語言換成英文；漏翻的會被測試抓到。"""
from __future__ import annotations

import ctypes
import sys

EN = {
    # 主視窗
    "即時字幕": "Live Subtitles",
    "浮動字幕": "Floating subtitles",
    "聲音來源": "Audio source",
    "跟隨系統輸出": "Follow system output",
    "設定": "Settings",
    "開始": "Start",
    "停止": "Stop",
    "收到的聲音": "Incoming audio",
    "影片網址": "Video URL",
    "看 YouTube 或 Twitch：貼上網址可以先聽先翻，字幕跟說話同步。留空就直接聽電腦聲音":
        "Paste a YouTube or Twitch URL to translate ahead and stay in sync, or leave empty to just listen",
    "關閉訊息": "Dismiss",
    "複製全部字幕": "Copy all subtitles",
    "清除字幕": "Clear subtitles",
    "準備中…": "Getting ready…",
    "正在載入語音和翻譯模型": "Loading the speech and translation models",
    "播放英文直播或影片，這裡就會出現中文": "Play an English stream or video to see subtitles here",
    "先按「開始」，字幕也會浮在畫面最上層": "Press Start first. Subtitles also float on top of your other windows",
    "正在聽": "Listening",
    "有人講英文時，字幕會出現在這裡": "Subtitles appear here when someone speaks English",
    "已複製 {n} 句": "Copied {n} lines",
    "設定沒有存成功：{e}": "Could not save settings: {e}",
    "這句沒有翻成功：{e}": "Could not translate this line: {e}",
    # 設定
    "字幕內容": "Show",
    "原文＋翻譯": "Both",
    "只有翻譯": "Translation",
    "只有原文": "Original",
    "整句出現": "Full sentences",
    "邊講邊更新": "As spoken",
    "字幕樣式": "Subtitle style",
    "影院": "Cinema",
    "描邊": "Outline",
    "高對比": "Contrast",
    "字級": "Text size",
    "底色濃度": "Background",
    "鎖定位置，滑鼠穿透": "Lock and click through",
    "翻譯": "Translation",
    "翻成": "Translate to",
    "繁體中文": "Traditional Chinese",
    "簡體中文": "Simplified Chinese",
    "日文": "Japanese",
    "韓文": "Korean",
    "品質": "Quality",
    "翻譯品質": "Translation quality",
    "自動": "Auto",
    "順暢": "Fast (small model)",
    "高品質": "Best (large model)",
    "Google 線上翻譯": "Google (online)",
    "正在看什麼": "What you're watching",
    "遊戲或實況主名稱": "Game or streamer name",
    "編輯詞彙表": "Edit glossary",
    # 浮動字幕
    "鎖定，滑鼠可穿透（到主視窗的設定解除）": "Lock and click through (unlock in Settings)",
    "隱藏浮動字幕": "Hide floating subtitles",
    # 引擎
    "{main}　|　{detail}": "{main}　|　{detail}",
    "{title}　{label}": "{title}　{label}",
    "載入語音模型…（第一次會下載約 2.5 GB）": "Loading the speech model… (about 2.5 GB to download the first time)",
    "準備翻譯…": "Preparing translation…",
    "收音中：{name}": "Listening to {name}",
    "收音中斷，重新連線：{e}": "Audio capture interrupted, reconnecting: {e}",
    "找不到輸出裝置：{name}": "Output device not found: {name}",
    "辨識 {dev}・翻譯 {name}": "Speech: {dev} · Translation: {name}",
    "關閉": "off",
    "辨識停止：{e}": "Speech recognition stopped: {e}",
    "啟動失敗：{e}": "Could not start: {e}",
    # 翻譯
    "llama-server 啟動失敗（可能是顯示記憶體不足）": "llama-server failed to start (possibly out of video memory)",
    "llama-server 啟動逾時": "llama-server took too long to start",
    "{name} 無法啟動：{e}": "{name} could not start: {e}",
    "本機翻譯無法啟動：{e}": "Local translation could not start: {e}",
    "顯示記憶體不足，翻譯改用處理器跑，會慢一點。關掉其他吃顯示卡的程式再重新開始，就會恢復。":
        "Not enough video memory, so translation is running on the CPU and will be slower. "
        "Close other GPU-heavy programs and start again to get full speed.",
    "Google 翻譯暫時擋掉這台電腦的請求，已自動改用本機翻譯。":
        "Google Translate is blocking requests from this PC for now. Switched to local translation.",
    "沒有可用的本機翻譯模型，先只顯示原文。": "No local translation model found. Showing the original text only.",
    # 先聽先翻
    "正在讀取影片資訊…": "Reading video info…",
    "已經先聽好了，請在瀏覽器播放": "Ready. Press play in your browser",
    "正在先聽影片…": "Listening ahead…",
    "正在比對你播到哪裡…": "Finding your position…",
    "已對準 {at}，領先 {lead} 秒": "In sync at {at}, {lead} s ahead",
    "直播": "live",
    "播放器太接近直播現場，有些字幕會慢 1–3 秒。在瀏覽器按暫停，等約 {wait} 秒再播放，就能同步。":
        "The player is too close to live, so some subtitles will be 1–3 s late. "
        "Pause it in the browser for about {wait} s, then play to get back in sync.",
    "先聽功能停止：{e}": "Listening ahead stopped: {e}",
    "找不到 ffmpeg，沒辦法抓影片的聲音": "ffmpeg not found, so the video's audio can't be fetched",
    "抓不到聲音": "no audio received",
    "抓不到這個網址的聲音：{e}": "Could not get audio from this URL: {e}",
    "直播已經結束，或是聲音來源中斷了": "The stream has ended or its audio was interrupted",
}

_lang = "zh"


class Text(str):
    """記得自己是怎麼組出來的字串，切換介面語言後可以用 again() 重組。"""
    def again(self) -> Text:
        return T(self.key, **{k: again(v) for k, v in self.kw.items()})


def T(key: str, **kw) -> Text:
    s = key if _lang == "zh" else EN.get(key, key)
    t = Text(s.format(**kw) if kw else s)
    t.key, t.kw = key, kw
    return t


def again(x):
    return x.again() if isinstance(x, Text) else x


def set_language(lang: str):
    global _lang
    _lang = lang


def system_language() -> str:
    if sys.platform != "win32":
        return "en"
    return "zh" if ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF == 4 else "en"
