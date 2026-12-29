"""Текст песен: группировка строк, ASR-обёртка, описание, хранение."""

import json

import pytest

from autodj import db as dbmod, lyrics


def test_group_words_to_lines_breaks_and_cleanup():
    words = [
        {"w": "Привет", "s": 0.0, "e": 0.4, "p": 0.9},
        {"w": "как", "s": 0.45, "e": 0.6, "p": 0.9},
        {"w": "дела", "s": 0.6, "e": 0.9, "p": 0.9},
        {"w": "?", "s": 0.9, "e": 1.0, "p": 0.9},
        # пауза > gap_break → новая строка
        {"w": "Хорошо", "s": 3.0, "e": 3.5, "p": 0.8},
        {"w": "!", "s": 3.5, "e": 3.6, "p": 0.8},
        # повторные одинаковые строки-галлюцинации
        {"w": "Хорошо", "s": 6.0, "e": 6.5, "p": 0.8},
        {"w": "!", "s": 6.5, "e": 6.6, "p": 0.8},
        {"w": "Хорошо", "s": 9.0, "e": 9.5, "p": 0.8},
        {"w": "!", "s": 9.5, "e": 9.6, "p": 0.8},
        {"w": "Хорошо", "s": 12.0, "e": 12.5, "p": 0.8},
        {"w": "!", "s": 12.5, "e": 12.6, "p": 0.8},
    ]
    lines = lyrics.group_words_to_lines(words)
    texts = [x["text"] for x in lines]
    assert texts[0] == "Привет как дела?"
    assert texts.count("Хорошо!") == 1  # 3 одинаковые подряд схлопнуты в 1
    assert all(x["end"] >= x["start"] for x in lines)
    assert lines[0]["start"] == 0.0 and lines[0]["end"] >= 1.0


def test_group_words_max_len_and_spacing():
    words = [{"w": ("слово" if i else "Начало"), "s": i * 0.3,
              "e": i * 0.3 + 0.25, "p": 0.8} for i in range(12)]
    words.append({"w": ",", "s": 3.7, "e": 3.75, "p": 0.8})
    lines = lyrics.group_words_to_lines(words, max_words=5)
    assert len(lines) >= 3
    assert all(len(x["text"].split()) <= 5 for x in lines)
    assert all(" ," not in x["text"] for x in lines)


class _W:
    def __init__(self, word, start, end, probability=0.8):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _Seg:
    def __init__(self, start, end, text, words=None, avg_logprob=-0.2):
        self.start = start
        self.end = end
        self.text = text
        self.words = words
        self.avg_logprob = avg_logprob


class _Info:
    language = "ru"
    language_probability = 0.97


class _FakeModel:
    def __init__(self, segments):
        self.segments = segments
        self.kw = None

    def transcribe(self, path, **kw):
        self.kw = kw
        return iter(self.segments), _Info()


def test_transcribe_vocal_words_and_segments_fallback():
    segs = [_Seg(0.0, 2.0, " Привет мир", [
        _W(" Привет", 0.0, 0.5, 0.9), _W(" мир", 0.5, 1.0, 0.7)])]
    m = _FakeModel(segs)
    res = lyrics.transcribe_vocal("vocal.flac", m, language="ru", audio=[0.0])
    assert res["lang"] == "ru" and res["lines"][0]["text"] == "Привет мир"
    assert 0.7 <= res["confidence"] <= 0.95
    assert res["plain"] == "Привет мир"
    assert res["instrumental"] is False
    assert m.kw["language"] == "ru" and m.kw["vad_filter"] is True

    # без word_timestamps — строки из сегментов
    segs2 = [_Seg(1.0, 3.0, " Один два три", None, -0.1),
             _Seg(5.0, 6.0, " Четыре", None, -0.3)]
    res2 = lyrics.transcribe_vocal("vocal.flac", _FakeModel(segs2),
                                   language="", audio=[0.0])
    assert [x["text"] for x in res2["lines"]] == ["Один два три", "Четыре"]
    assert res2["instrumental"] is False


def test_transcribe_marks_instrumental():
    segs = [_Seg(0.0, 1.0, " ♪", None, -1.0)]
    res = lyrics.transcribe_vocal("vocal.flac", _FakeModel(segs), audio=[0.0])
    assert res["instrumental"] is True and res["lines"] == []


class _PostResp:
    status_code = 200

    def __init__(self, content):
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def test_summarize_text_parses_llm(monkeypatch):
    import autodj.vibe as vibe

    monkeypatch.setattr(vibe, "_pick_lm_model", lambda base, pref=None: "m")
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["payload"] = json
        return _PostResp('```json\n{"summary_ru": "Песня о лете и любви.", '
                         '"themes": ["лето", "любовь"], "explicit": false}\n```')

    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    out = lyrics.summarize_text("Текст песни", lang="ru", use_local=False)
    assert out["summary_ru"] == "Песня о лете и любви."
    assert out["themes"] == ["лето", "любовь"] and out["explicit"] is False
    assert "Текст песни" in captured["payload"]["messages"][1]["content"]

    # пустой текст не зовёт LLM
    assert lyrics.summarize_text("")["summary_ru"] == ""


def test_save_load_count_lyrics(tmp_path):
    dbp = tmp_path / "l.db"
    conn = dbmod.connect(dbp)
    out_dir = tmp_path / "lyrics"
    data = {
        "lang": "ru", "source": "whisper", "model": "test",
        "confidence": 0.81,
        "lines": [{"start": 1.0, "end": 2.5, "text": "Первая строка"},
                  {"start": 3.0, "end": 4.5, "text": "Вторая строка"}],
        "plain": "Первая строка\nВторая строка",
        "summary_ru": "Краткое описание.", "themes": ["тема1", "тема2"],
        "explicit": False,
    }
    lyrics.save_lyrics(conn, 7, data, out_dir=out_dir)
    got = lyrics.load_lyrics(conn, 7)
    assert got["plain"] == data["plain"] and got["summary_ru"] == data["summary_ru"]
    assert got["lines"][1]["text"] == "Вторая строка"
    assert got["themes"] == ["тема1", "тема2"] and got["explicit"] is False
    side = json.loads((out_dir / "7.json").read_text(encoding="utf-8"))
    assert side["track_id"] == 7 and side["plain"] == data["plain"]
    assert lyrics.load_lyrics(conn, 999) is None
    cnt = lyrics.count_lyrics(conn)
    assert cnt == {"total": 1, "with_text": 1, "with_summary": 1}
    conn.close()
