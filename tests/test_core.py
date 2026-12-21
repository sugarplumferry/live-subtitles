import ast, json, re, sys, threading, time, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ahead import FIND_MATCH, TRACK_MATCH, Locator, correlate, split_cues
from engine import FILLER, WHOLE, drop_echo, find_cut
from i18n import EN, T, again, set_language
from translate import LocalLLM, TranslateWorker, agreed, build_prompt, fitting, glossary_hits


class Cut(unittest.TestCase):
    W = [("No", 0, .2), ("way.", .3, .6), ("He", .8, .9), ("did", 1.0, 1.2)]

    def test_waits_until_period_settles(self):
        self.assertEqual(find_cut(self.W, 1.2, 1.2), 0)
        self.assertEqual(find_cut(self.W, 1.4, 1.4), 2)

    def test_abbreviation_is_not_sentence_end(self):
        w = [("Dr.", 0, .2), ("Phil", .3, .6), ("is", .8, .9)]
        self.assertEqual(find_cut(w, 3, 3), 0)

    def test_forced_cut(self):
        w = [(f"w{i}", i * .5, i * .5 + .3) for i in range(25)]
        self.assertEqual(find_cut(w, 11, 11), 0)
        self.assertTrue(12 <= find_cut(w, 12.5, 12.5) < 25)

    def test_stable_mode_cuts_sooner(self):
        w = [(f"w{i}" + ("," if i == 5 else ""), i * .5, i * .5 + .3) for i in range(9)]
        self.assertEqual(find_cut(w, 4.4, 4.4), 0)
        self.assertEqual(find_cut(w, 4.4, 4.4, WHOLE), 6)

    def test_echo_of_last_word_is_dropped(self):
        last = ("good.", 5.0, 5.2)
        self.assertEqual(drop_echo([("good", 5.1, 5.3), ("I", 5.6, 5.7)], last), [("I", 5.6, 5.7)])
        self.assertEqual(len(drop_echo([("good", 5.6, 5.8)], last)), 1)      # 真的講了兩次

    def test_filler(self):
        self.assertTrue(FILLER.match("Mm-hmm."))
        self.assertFalse(FILLER.match("Oh god, run."))


class AheadMode(unittest.TestCase):
    def test_finds_position_under_other_sound(self):
        rng = np.random.default_rng(0)
        audio = np.convolve(rng.normal(0, .1, 16000 * 20), np.ones(4) / 4, "same").astype(np.float32)
        q = audio[16000 * 7:16000 * 9] * .4 + rng.normal(0, .02, 32000).astype(np.float32)
        k, score = correlate(q, audio)
        self.assertAlmostEqual(k / 16000, 7, delta=.005)
        self.assertGreater(score, FIND_MATCH)
        self.assertLess(correlate(rng.normal(0, .1, 32000).astype(np.float32), audio)[1], TRACK_MATCH)

    def test_waits_for_sentence_end_and_splits_long_ones(self):
        w = [("Yes.", 0, .4), ("And", .6, .8), ("then", .9, 1.1)]
        parts, used = split_cues(w, 1.3, False)
        self.assertEqual((len(parts), used), (1, 1))
        self.assertEqual(split_cues(w, None, True)[1], 3)
        long = [(f"w{i}" + ("," if i == 9 else ""), i * .5, i * .5 + .4) for i in range(20)]
        parts, _ = split_cues(long, None, True)
        self.assertEqual([len(p) for p in parts], [10, 10])


class Translate(unittest.TestCase):
    def test_glossary_whole_word(self):
        g = [("ult", "大招")]
        self.assertEqual(glossary_hits("No ULT!", g), g)
        self.assertEqual(glossary_hits("the result", g), [])

    def test_model_choice_follows_free_vram(self):
        class M:
            def __init__(self, gb): self.n = int(gb * 2**30)
            def stat(self): return type("S", (), {"st_size": self.n})
        big, small = M(4.8), M(1.8)
        self.assertEqual(fitting([big, small], 8000), [big, small])
        self.assertEqual(fitting([big, small], 4000), [small])
        self.assertEqual(fitting([big, small], 1000), [])

    def test_prompt(self):
        p = build_prompt("He has no ult", "zh-TW", ["Run."], "LoL", [("ult", "大招")])
        for s in ("ult 翻译成 大招", "LoL", "Run.", "繁体中文"):
            self.assertIn(s, p)

    def test_llm_client_converts_to_traditional(self):
        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                b = json.dumps({"choices": [{"message": {"content": "这个软件"}}]}).encode()
                self.send_response(200); self.end_headers(); self.wfile.write(b)
            def log_message(self, *a): pass
        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        llm = LocalLLM("zh-TW", Path("x.gguf"), f"http://127.0.0.1:{srv.server_port}")
        self.assertEqual(llm.translate("this app"), "這個軟體")
        srv.shutdown(); srv.server_close()

    def test_finals_never_dropped_and_beat_partials(self):
        class B:
            name, partial_gap = "fake", .01
            def translate(self, t, *a): time.sleep(.02); return t.upper()
            def close(self): pass
        ev = []
        w = TranslateWorker(B(), "", lambda k, d: ev.append((k, d["id"])))
        for i in range(5):
            w.partial(i, "a b c d"); w.final(i, "a b c d")
        w.start(); time.sleep(.2)
        w.partial(5, "a b c d"); time.sleep(.2)      # 第一次還沒有東西可以比對，不顯示
        w.partial(5, "a b c d e"); time.sleep(.2); w.stop(); w.join()
        self.assertEqual(ev, [("final_zh", i) for i in range(5)] + [("partial_zh", 5)])

    def test_draft_only_grows(self):
        self.assertEqual(agreed("", "", "他就像那個。"), "")
        self.assertEqual(agreed("", "他就像那個。", "他就像是究極的存在。"), "他就像")
        self.assertEqual(agreed("他就像", "他就像是究極的存在。", "他就像是究極的吸血鬼。"), "他就像是究極的")
        self.assertEqual(agreed("他就像是究極的", "你好", "你好嗎"), "他就像是究極的")
        self.assertEqual(agreed("", "你好。", "你好。"), "你好")


class Pause(unittest.TestCase):
    def test_clock_stops_on_silence_and_resumes_there(self):
        loc = Locator(None)
        loc.offset, loc.locked = 100.0 - time.monotonic(), True
        loc.feed(np.full(1600, .1, np.float32))
        loc.feed(np.zeros(3200, np.float32))          # 0.2 s 完全無聲：瀏覽器暫停了
        held = loc.now()
        time.sleep(.3)
        self.assertEqual(loc.now(), held)
        loc.feed(np.full(160, .1, np.float32))         # 又有聲音：從停下的地方接著走
        self.assertAlmostEqual(loc.now(), held, delta=.05)


class Language(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[1]

    def test_every_interface_string_has_english(self):
        missing = set()
        for f in ("app", "engine", "translate", "ahead", "overlay", "widgets"):
            for n in ast.walk(ast.parse((self.ROOT / f"{f}.py").read_text(encoding="utf-8"))):
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "T":
                    missing |= {c.value for c in ast.walk(n.args[0]) if isinstance(c, ast.Constant)
                                and isinstance(c.value, str) and re.search("[\u4e00-\u9fff]", c.value)} - set(EN)
        self.assertEqual(missing, set())

    def test_option_lists_have_english(self):
        import app
        for options in (app.SHOWS, app.PACES, app.LOOKS, app.LANGS):
            for name, _ in options:
                self.assertIn(name, EN)

    def test_placeholders_match(self):
        for zh, en in EN.items():
            self.assertEqual(set(re.findall(r"{\w+}", zh)), set(re.findall(r"{\w+}", en)), zh)

    def test_message_can_switch_language(self):
        self.addCleanup(set_language, "zh")
        m = T("{main}　|　{detail}", main=T("已對準 {at}，領先 {lead} 秒", at=T("直播"), lead=8), detail="x")
        set_language("en")
        self.assertEqual(again(m), "In sync at live, 8 s ahead　|　x")


if __name__ == "__main__":
    unittest.main()
