"""Локальное окно программы: список сета и плеер.

Один процесс, один порт, только 127.0.0.1. Никакого Electron: на выездном
ноуте с 8 ГБ лишний браузерный движок — это лишние гигабайты.
"""

from __future__ import annotations

import json
import math
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import db as dbmod
from . import feedback as fbmod
from . import show as showmod
from .live_set import render_set_live
from .planner import plan_set

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "web" / "index.html"
APP = ROOT / "web" / "app.html"
RATE = ROOT / "web" / "rate.html"
FIND = ROOT / "web" / "find.html"

DB_PATH = "library.db"
OUT_DIR = Path("out")
JOURNAL = Path("library.feedback.jsonl")
ONLINE = None
ONLINE_LOCK = threading.Lock()
CLIP = None
CLIP_LOCK = threading.Lock()
EMB_PATH: Path | None = Path("embeddings.npz")
AUDIO_NAME = "web_set.flac"

PEAKS_CACHE: dict[int, list] = {}
LAST_PAIRS: dict[str, dict] = {}
SCAN: dict = {
    "status": "idle",   # idle | scanning | done | error
    "path": "",
    "total": 0,
    "done": 0,
    "ok": 0,
    "skipped": 0,
    "failed": 0,
    "current": "",
    "error": None,
    "started": 0.0,
}
SCAN_LOCK = threading.Lock()


def _scan_update(**kw) -> None:
    with SCAN_LOCK:
        SCAN.update(**kw)


def _scan_worker(root: str, force: bool) -> None:
    from .analyze import analyze_file
    from .audio import is_audio

    try:
        rp = Path(root)
        if not rp.exists():
            raise FileNotFoundError(root)
        files = sorted(
            p for p in (rp.rglob("*") if rp.is_dir() else [rp])
            if p.is_file() and is_audio(p)
        )
    except Exception as e:  # noqa: BLE001
        _scan_update(status="error", error=str(e), current="")
        return

    _scan_update(status="scanning", total=len(files), done=0, ok=0,
                 skipped=0, failed=0, error=None, started=time.time())
    if not files:
        _scan_update(status="done")
        return

    conn = dbmod.connect(DB_PATH)
    for i, p in enumerate(files, 1):
        _scan_update(done=i - 1, current=p.name)
        try:
            st = p.stat()
            if not force and dbmod.is_fresh(conn, str(p), st.st_mtime):
                _scan_update(skipped=SCAN["skipped"] + 1)
                continue
            rec = analyze_file(p)
            dbmod.upsert(conn, rec)
            _scan_update(ok=SCAN["ok"] + 1)
        except Exception as e:  # noqa: BLE001
            try:
                st = p.stat()
                dbmod.upsert(conn, {
                    "path": str(p), "size": int(st.st_size),
                    "mtime": float(st.st_mtime),
                    "error": f"{type(e).__name__}: {e}",
                    "analyzer_version": __import__(
                        "autodj", fromlist=["ANALYZER_VERSION"]
                    ).ANALYZER_VERSION,
                })
            except Exception:  # noqa: BLE001
                pass
            _scan_update(failed=SCAN["failed"] + 1)
    _scan_update(status="done", done=len(files), current="")

_MIME = {
    ".mp3": "audio/mpeg", ".flac": "audio/flac", ".wav": "audio/wav",
    ".ogg": "audio/ogg", ".opus": "audio/ogg", ".m4a": "audio/mp4",
    ".aac": "audio/aac", ".aiff": "audio/aiff", ".aif": "audio/aiff",
}

STATE: dict = {
    "status": "idle",       # idle | rendering | ready | error
    "message": "",
    "error": None,
    "set": None,
}
LOCK = threading.Lock()
SHOW = showmod.ShowController()


def _update(**kw) -> None:
    with LOCK:
        STATE.update(**kw)


def _build(tracks: int, seed, bpm, xfade: int, minutes) -> None:
    _update(status="rendering", message="планирую сет", error=None)
    try:
        conn = dbmod.connect(DB_PATH)
        target, slots = plan_set(
            conn, n_tracks=tracks, target_bpm=bpm,
            seed=seed, max_minutes=minutes,
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / AUDIO_NAME
        res = render_set_live(
            slots, out_path, xfade_bars=xfade,
            progress=lambda m: _update(message=m),
        )

        trs = res.get("transitions") or []
        plan_tracks = []
        for i, slot in enumerate(slots):
            start = trs[i - 1]["at"] if i > 0 and i - 1 < len(trs) else 0.0
            end = trs[i]["at"] if i < len(trs) else res["duration"]
            style = trs[i - 1].get("style") if i > 0 and i - 1 < len(trs) else "старт"
            plan_tracks.append({
                "i": i + 1,
                "start": round(float(start), 2),
                "end": round(float(end), 2),
                "style": style,
                "why": (trs[i - 1].get("why") if i > 0 and i - 1 < len(trs) else []),
                "bpm": round(float(slot["bpm"]), 1),
                "camelot": slot["camelot"],
                "name": Path(slot["path"]).name,
                "duration": round(float(slot["duration"]), 1),
            })

        _update(set={
            "target_bpm": round(target, 1),
            "duration": round(res["duration"], 1),
            "tracks": plan_tracks,
            "audio_url": f"/audio/{AUDIO_NAME}?t={int(time.time())}",
        }, status="ready", message="готово")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _update(status="error", error=str(e), message="ошибка")


def _fetch_json(url: str, timeout: int = 20):
    import json as _j
    from urllib.request import Request, urlopen

    req = Request(url, headers={"User-Agent": "autodj/0.8"})
    with urlopen(req, timeout=timeout) as resp:
        return _j.loads(resp.read().decode("utf-8", "replace"))


def _find_tracks(q: str, country: str = "ru") -> list[dict]:
    from urllib.parse import quote

    url = (f"https://itunes.apple.com/search?term={quote(q)}&entity=song"
           f"&limit=25&country={country}")
    data = _fetch_json(url)
    out = []
    for r in data.get("results", []):
        out.append({
            "title": r.get("trackName") or "",
            "artist": r.get("artistName") or "",
            "album": r.get("collectionName") or "",
            "duration": int(round((r.get("trackTimeMillis") or 0) / 1000)),
            "preview": r.get("previewUrl") or "",
            "url": r.get("trackViewUrl") or "",
            "art": r.get("artworkUrl100") or "",
        })
    return out


def _clean_artist(name: str) -> str:
    import re

    s = re.sub(r"\.(?:mp3|flac|wav|ogg|m4a|aac|opus|aiff?)$", "", name, flags=re.I)
    s = re.sub(r"^\d{1,3}[\.\-\)]\s*", "", s)
    s = s.replace("_", " ")
    s = re.sub(r"\((?:[^)]*)\)|\[[^\]]*\]", " ", s)
    s = re.split(r"\s+-\s+|\s+[—–]\s+", s)[0]
    s = re.split(r"\s+(?:feat\.?|ft\.?|vs\.?)\s+", s, flags=re.I)[0]
    s = re.split(r"\s+(?:&|and)\s+|\s*,\s*", s)[0]
    s = re.sub(r"\s{2,}", " ", s).strip(" -_.")
    if not s or len(s) > 60 or re.search(r"www|http|\.com|discogs", s, re.I):
        return ""
    return s


def _library_artists(limit: int = 12) -> list[dict]:
    """Самые частые исполнители в библиотеке — чтобы искать их новинки."""
    from collections import Counter

    conn = dbmod.connect(DB_PATH)
    cnt: Counter = Counter()
    for (path,) in conn.execute("SELECT path FROM tracks WHERE kind='track'"):
        name = Path(path).name
        artist = _clean_artist(name)
        if artist:
            cnt[artist] += 1

    # Склейка «Armin van Buuren Aly Fila Kazi Jay» → «Armin van Buuren»,
    # если короткое имя уже часто встречается в библиотеке.
    merged: Counter = Counter()
    base = [a for a, n in cnt.items() if n >= 2]
    for artist, n in cnt.items():
        hit = ""
        for b in base:
            if artist != b and artist.lower().startswith(b.lower() + " "):
                if len(b) > len(hit):
                    hit = b
        merged[hit or artist] += n
    return [{"artist": a, "tracks": n} for a, n in merged.most_common(limit)]


def _chart_tracks(country: str = "ru") -> list[dict]:
    """Чарт Apple Music. Российский фид Apple отдаёт 502, поэтому
    пробуем ru → kz (там русская попса) → us, в конце — старый RSS."""
    urls = [
        f"https://rss.applemarketingtools.com/api/v2/{c}"
        f"/music/most-played/50/songs.json"
        for c in (country, "kz", "us")
    ]
    urls.append(f"https://itunes.apple.com/{country}/rss/topsongs/limit=50/json")
    last = None
    for url in urls:
        try:
            data = _fetch_json(url, timeout=15)
        except Exception as e:  # noqa: BLE001
            last = e
            continue
        results = ((data.get("feed") or {}).get("results")
                   or (data.get("feed") or {}).get("entry") or [])
        out = []
        for r in results:
            name = r.get("name") or (r.get("im:name") or {}).get("label") or ""
            artist = (r.get("artistName")
                      or (r.get("im:artist") or {}).get("label") or "")
            images = r.get("artworkUrl100") or ""
            if not images:
                imgs = ((r.get("im:image") or []) or [])
                if imgs:
                    images = imgs[-1].get("label") or ""
            link = r.get("url")
            if not link:
                links = (r.get("link") or {})
                if isinstance(links, list):
                    links = links[0] if links else {}
                link = links.get("attributes", {}).get("href") or ""
            out.append({
                "title": name,
                "artist": artist,
                "album": (r.get("collectionName")
                          or (r.get("im:collection") or {}).get("im:name", {}).get("label")
                          or ""),
                "duration": 0,
                "preview": "",
                "url": link,
                "art": images,
            })
        if out:
            return out
    if last is not None:
        raise last
    return []


def _render_live_pair(a: dict, b: dict, point: float,
                      variant: int = 0,
                      out_name: str = "rate_clip.flac",
                      before: float = 14.0,
                      after: float = 16.0,
                      entry: str | None = None) -> dict:
    """Рендер клипа тем же движком, что играет приложение."""
    import numpy as np
    import soundfile as sf

    from .desktop.engine import BLOCK, Mixer, load_audio
    from .live import schedule_transition

    mixer = Mixer()
    mixer.master = 1.0
    mixer.xfade = 0.0
    sr = mixer.sr
    ya = load_audio(a["path"], sr)
    yb = load_audio(b["path"], sr)
    mixer.A.set_buffer(ya, meta=dict(a))
    mixer.B.set_buffer(yb, meta=dict(b))

    start = max(0.0, point - before)
    mixer.A.seek(start)
    mixer.A.playing = True
    mixer.samples = int(start * sr)
    recipe = schedule_transition(
        mixer, dict(a), dict(b), point,
        at_seconds=point, xfade_bars=8, which="A", variant=variant,
        entry=entry,
    )
    # клип обязан содержать переход ЦЕЛИКОМ: before — до точки, затем весь
    # фейд, затем after. Раньше after считался от точки, и на переходах
    # длиннее after конец сведения физически не попадал в оценку.
    fade_s = float(recipe.get("fade") or 0.0)
    total = max(4.0, before + fade_s + after)
    need = int(total * sr)
    chunks = []
    got = 0
    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    while got < need:
        mixer.callback(buf, BLOCK, None, None)
        take = min(BLOCK, need - got)
        chunks.append(buf[:take].copy())
        got += take
    out = np.concatenate(chunks, axis=0)

    n = min(len(out), int(0.03 * sr))
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.001:
        out *= 0.85 / peak

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(str(OUT_DIR / out_name), out, sr,
             format="FLAC", subtype="PCM_16")
    return {**recipe, "duration": round(len(out) / sr, 2), "peak": peak}


def _features_dict(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            out = json.loads(value or "{}")
            return out if isinstance(out, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _both_bad_stats(conn) -> dict:
    """Сколько «оба плохие» и по какой причине."""
    out = {"pair": 0, "point": 0, "recipe": 0, "point_bad": 0}
    for r in conn.execute(
            "SELECT reasons FROM feedback WHERE reasons LIKE '%both_bad:%'"):
        try:
            items = json.loads(r["reasons"] or "[]")
        except (json.JSONDecodeError, TypeError):
            items = []
        for item in items if isinstance(items, list) else []:
            tag = str(item)
            if tag.startswith("both_bad:"):
                key = tag.split(":", 1)[1]
                if key in out:
                    out[key] += 1
    out["point_bad"] = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE note = 'point_bad'"
    ).fetchone()[0]
    return out


def _model_status() -> dict:
    conn = dbmod.connect(DB_PATH)
    stats = dbmod.feedback_stats(conn)
    compare = conn.execute(
        "SELECT COUNT(*) FROM feedback WHERE note = 'compare'"
    ).fetchone()[0]
    out = {
        "ok": True, "model": "linear", "ranker": False,
        "ratings": stats["total"], "good": stats["good"],
        "compare": int(compare), "windows_tracks": 0, "windows": 0,
        "metrics": {}, "config": {}, "both_bad": _both_bad_stats(conn),
    }
    ranker = getattr(ONLINE, "ranker", None) if ONLINE else None
    if ranker is not None:
        out.update(model="ranker", ranker=True,
                   metrics=ranker.metrics or {}, config=ranker.config or {})
        if ranker.index is not None:
            out["windows_tracks"] = len(ranker.index.paths)
            out["windows"] = int(ranker.index.counts.sum())
    return out


def _model_eval() -> dict:
    """Сравнение ranker и линейки на сохранённых сравнениях пользователя."""
    conn = dbmod.connect(DB_PATH)
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM feedback WHERE note = 'compare' ORDER BY ts, id"
    )]
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row.get("ts"), row.get("track_a"), row.get("track_b"))
        groups.setdefault(key, []).append(row)

    scorer = ONLINE
    ranker = getattr(scorer, "ranker", None) if scorer else None
    out = {"ok": True, "groups": 0, "ranked_groups": 0,
           "linear_ok": 0, "ranker_ok": 0,
           "linear_acc": None, "ranker_acc": None}
    meta: dict[str, dict] = {}

    def track(path):
        if path not in meta:
            r = conn.execute("SELECT * FROM tracks WHERE path = ?",
                             (path,)).fetchone()
            meta[path] = dict(r) if r else {}
        return meta[path]

    for (ts, a_path, b_path), items in groups.items():
        if len(items) < 2:
            continue
        if sum(1 for x in items if int(x.get("vote") or 0) == 1) != 1:
            continue
        a, b = track(a_path), track(b_path)
        if not a or not b:
            continue
        lin, rank = [], []
        for x in items:
            feats = _features_dict(x.get("features"))
            try:
                ctx = json.loads(x.get("context") or "{}")
            except (json.JSONDecodeError, TypeError):
                ctx = {}
            recipe = (ctx or {}).get("recipe") or {}
            try:
                point = float(x.get("point") or 0.0)
            except (TypeError, ValueError):
                point = 0.0
            vote = int(x.get("vote") or 0)
            if scorer is not None:
                lin.append((scorer.score(feats), vote))
            if ranker is not None:
                try:
                    s = ranker.score(a, b, point, recipe, feats)
                except Exception:  # noqa: BLE001
                    s = None
                if s is not None:
                    rank.append((s, vote))
        if len(lin) >= 2:
            out["groups"] += 1
            out["linear_ok"] += int(max(lin, key=lambda z: z[0])[1] == 1)
        if len(rank) >= 2:
            out["ranked_groups"] += 1
            out["ranker_ok"] += int(max(rank, key=lambda z: z[0])[1] == 1)

    if out["groups"]:
        out["linear_acc"] = round(out["linear_ok"] / out["groups"], 3)
    if out["ranked_groups"]:
        out["ranker_acc"] = round(out["ranker_ok"] / out["ranked_groups"], 3)
    return out


def _merge_reason(prev, tag: str) -> str:
    """Добавляет метку к reasons, сохраняя уже выставленные причины."""
    items: list[str] = []
    if isinstance(prev, list):
        items = [str(x) for x in prev]
    elif isinstance(prev, str) and prev.strip():
        try:
            parsed = json.loads(prev)
            items = ([str(x) for x in parsed]
                     if isinstance(parsed, list) else [prev])
        except json.JSONDecodeError:
            items = [prev]
    if tag not in items:
        items.append(tag)
    return json.dumps(items, ensure_ascii=False)


def _save_compare(conn, entries: list[tuple[dict, int]],
                  both_bad: str = "") -> None:
    """Пишет сравнение в базу и обновляет онлайн-модель.

    both_bad: '' | 'pair' | 'point' | 'recipe'.
    'point' означает «пара нормальная, но модель не туда вошла/вышла» —
    такие строки не считаются парным негативом.
    """
    from .online import OnlineScorer

    scorer = ONLINE or OnlineScorer()
    for r, vote in entries:
        rec = dict(r)
        rec["vote"] = int(vote)
        rec.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
        rec["note"] = "compare"
        if vote == 0 and both_bad in ("pair", "point", "recipe"):
            if both_bad == "point":
                rec["note"] = "point_bad"
            rec["reasons"] = _merge_reason(rec.get("reasons"),
                                           f"both_bad:{both_bad}")
        dbmod.add_feedback(conn, rec)
        try:
            fbmod.append(JOURNAL, rec)
        except OSError as e:
            print(f"журнал оценок: не записался ({e})")
        if (isinstance(rec.get("features"), dict)
                and rec["note"] != "point_bad"):
            with ONLINE_LOCK:
                scorer.update(rec["features"], vote)


def _clip_scorer():
    """Энкодер перехода: оценивает уже отрендеренный клип."""
    global CLIP
    if CLIP is None:
        with CLIP_LOCK:
            if CLIP is None:
                import os

                p = Path(os.environ.get("AUTODJ_CLIP_MODEL", "clipmodel.json"))
                if not p.exists():
                    CLIP = False
                else:
                    try:
                        from .clipmodel import ClipScorer

                        CLIP = ClipScorer(p)
                    except Exception as e:  # noqa: BLE001
                        print(f"clipmodel: {type(e).__name__}: {e}")
                        CLIP = False
    return CLIP or None


def _rate_prepare(mode: str = "rate", _attempt: int = 0) -> dict:
    """Предлагает варианты: один для оценки или два для сравнения."""
    import random
    import uuid

    from .candidates import build_candidates
    from .online import OnlineScorer

    conn = dbmod.connect(DB_PATH)
    base = ("SELECT * FROM tracks WHERE error IS NULL AND kind='track' "
            "AND grid_ok=1 AND duration BETWEEN 120 AND 400")
    a = conn.execute(base + " ORDER BY RANDOM() LIMIT 1").fetchone()
    if not a:
        raise ValueError("мало треков для оценки")
    b = conn.execute(
        base + " AND abs(bpm - ?) <= 3 ORDER BY RANDOM() LIMIT 1", (a["bpm"],)
    ).fetchone()
    if not b:
        b = conn.execute(
            base + " AND id != ? ORDER BY RANDOM() LIMIT 1", (a["id"],)
        ).fetchone()
    if not b:
        b = a

    a_row = dict(a)
    scorer = ONLINE or OnlineScorer()
    cands = []
    if mode == "compare":
        rows_b = conn.execute(
            base + " AND abs(bpm - ?) <= 3 AND id != ? "
                   "ORDER BY RANDOM() LIMIT 6",
            (a["bpm"], a["id"]),
        ).fetchall()
        best = None
        batches = []
        for br in rows_b:
            cs = build_candidates(a_row, dict(br), scorer, n=3,
                                  emb_path=EMB_PATH, explore=False)
            if len(cs) < 2:
                continue
            top = float(cs[0]["score"])
            margin = abs(top - float(cs[1]["score"]))
            if top < 0.35:
                continue
            dis = max(float(c.get("disagreement") or 0.0)
                      for c in cs[:3])
            # активный выбор: пары, где линейка и ranker спорят,
            # и где верхние варианты близки по score
            info = (0.65 * min(1.0, dis / 2.0)
                    + 0.35 * max(0.0, 1.0 - margin / 0.15))
            batches.append((info, top, cs, dict(br)))
        if batches:
            if random.random() < 0.85:
                best = max(batches, key=lambda x: x[0])
            else:
                best = random.choice(batches)
        if best is not None:
            cands = best[2]
            b_row = best[3]
            b = b_row
        else:
            b = conn.execute(
                base + " AND id != ? ORDER BY RANDOM() LIMIT 1", (a["id"],)
            ).fetchone() or a
            b_row = dict(b)
    else:
        b = conn.execute(
            base + " AND abs(bpm - ?) <= 3 ORDER BY RANDOM() LIMIT 1",
            (a["bpm"],),
        ).fetchone()
        if not b:
            b = conn.execute(
                base + " AND id != ? ORDER BY RANDOM() LIMIT 1", (a["id"],)
            ).fetchone()
        if not b:
            b = a
        b_row = dict(b)

    if not cands:
        cands = build_candidates(
            a_row, b_row, scorer,
            n=3 if mode in ("compare", "recipe") else 1,
            emb_path=EMB_PATH,
            explore=(mode == "compare"),
        )
    if mode == "recipe":
        pool = build_candidates(a_row, b_row, scorer, n=200,
                                emb_path=EMB_PATH, explore=False)
        groups: dict[tuple, list] = {}
        for c in pool:
            key = (round(float(c["point"]), 2), c.get("entry"))
            groups.setdefault(key, []).append(c)
        pair = None
        for key, items in groups.items():
            styles = {c["style"] for c in items}
            if len(styles) < 2:
                continue
            combos = [c for c in items
                      if float(c.get("features", {}).get("effect_count") or 0) >= 2]
            simples = [c for c in items
                       if float(c.get("features", {}).get("effect_count") or 0) < 2]
            if combos and simples:
                pair = (combos[0], simples[0])
                break
        if pair is None and len(pool) >= 2:
            pair = (pool[0], next((c for c in pool[1:]
                                   if c["style"] != pool[0]["style"]), pool[1]))
        if pair:
            cands = [pair[0], pair[1]]
    if not cands:
        raise ValueError("не удалось предложить варианты")

    variants = []
    _seen_hashes: set[str] = set()
    before, after = ((6.0, 8.0) if mode in ("compare", "recipe")
                     else (8.0, 10.0))
    for i, cand in enumerate(cands):
        pair_id = uuid.uuid4().hex[:12]
        clip_name = f"rate_clip_{pair_id}.flac"
        try:
            res = _render_live_pair(
                a_row, b_row, float(cand["point"]),
                variant=int(cand["variant"]),
                out_name=clip_name,
                before=before, after=after,
                entry=cand.get("entry"),
            )
        except Exception as e:  # noqa: BLE001
            print(f"rate render: {type(e).__name__}: {e}")
            continue
        # одинаковые варианты под разными стилями — бессмысленное сравнение:
        # пропускаем дубликат, если хотя бы один вариант уже сохранён
        try:
            import hashlib

            _h = hashlib.md5(
                (OUT_DIR / clip_name).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001
            _h = ""
        if _h and variants and _h in _seen_hashes:
            print(f"rate render: duplicate clip {_h[:8]} skipped")
            continue
        if _h:
            _seen_hashes.add(_h)
        try:
            from .audit import metrics as audit_metrics

            aud = audit_metrics(str(OUT_DIR / clip_name),
                                split=before)
        except Exception:
            aud = {"dip_db": 0.0, "click": 0.0, "rms_jump": 0.0,
                   "penalty": 0.0}
        cand["audit"] = aud
        base_display = float(cand.get("display", cand["score"]))
        cand["display"] = max(0.0, min(1.0, base_display + aud["penalty"]))
        bpm_a = float(a["bpm"] or 120.0)
        try:
            secs = json.loads(a["sections_json"] or "[]")
        except Exception:
            secs = []
        rec = {
            "pair_id": pair_id,
            "track_a": a["path"],
            "track_b": b["path"],
            "style": res.get("style") or cand["style"],
            "a_bpm": bpm_a,
            "b_bpm": float(b["bpm"] or 120.0),
            "a_key": a["camelot"],
            "b_key": b["camelot"],
            "a_energy": float(a["energy_mean"] or 0.0),
            "b_energy": float(b["energy_mean"] or 0.0),
            "point": round(float(cand["point"]), 2),
            "fade": round(float(res.get("fade") or 0.0), 2),
            "score": round(float(cand.get("display", cand["score"])), 3),
            "features": cand["features"],
            "clip": clip_name,
            "context": json.dumps({
                "engine": "live",
                "recipe": {k: res.get(k) for k in
                           ("style", "why", "start", "entry", "fade",
                            "fade_bars", "rate_b", "filter_a", "filter_b",
                            "low_cut_a", "echo", "roll", "chop", "cut")},
                "a_sections": [
                    {"label": s.get("label"), "bars": s.get("bars"),
                     "start": s.get("start"), "end": s.get("end"),
                     "energy": s.get("energy")} for s in secs
                ],
                "b_mix_in": b["mix_in"],
                "b_drop": b["drop_at"],
                "clip": [before, after],
                "target_bpm": bpm_a,
                "model_score": round(float(cand.get("display", cand["score"])), 3),
                "linear_score": round(float(cand.get("linear", cand["score"])), 3),
                "ranker_score": (None if cand.get("ranker") is None
                                 else round(float(cand["ranker"]), 3)),
                "audit": aud,
            }, ensure_ascii=False),
        }
        if len(LAST_PAIRS) > 120:
            LAST_PAIRS.clear()
        LAST_PAIRS[pair_id] = rec
        variants.append({
            "url": f"/audio/clip/{clip_name}?t={int(time.time())}",
            "pair_id": pair_id,
            "a": Path(a["path"]).name,
            "b": Path(b["path"]).name,
            "a_id": a["id"],
            "b_id": b["id"],
            "style": rec["style"],
            "duration": round(float(res.get("duration") or 30.0), 1),
            "point": round(float(cand["point"]), 1),
            "entry": cand.get("entry") or "mix_in",
            "why": res.get("why") or cand.get("why") or [],
            "effects": cand.get("effects") or [],
            "score": rec["score"],
            "linear": (None if cand.get("linear") is None
                       else round(float(cand["linear"]), 3)),
            "ranker": (None if cand.get("ranker") is None
                       else round(float(cand["ranker"]), 3)),
            "point_score": (None if cand.get("point_score") is None
                            else round(float(cand["point_score"]), 3)),
            "pref": (None if cand.get("pref") is None
                     else round(float(cand["pref"]), 3)),
            "audit": aud,
            "record": rec,
        })

    if not variants:
        if _attempt < 3:
            return _rate_prepare(mode=mode, _attempt=_attempt + 1)
        raise ValueError("не удалось отрендерить ни одного варианта")
    if mode == "compare" and len(variants) < 2 and _attempt < 3:
        return _rate_prepare(mode=mode, _attempt=_attempt + 1)
    variants.sort(key=lambda v: -float(v.get("score") or 0.0))
    cs = _clip_scorer()
    if cs and len(variants) >= 2:
        for v in variants:
            clip = (v.get("record") or {}).get("clip")
            if not clip:
                continue
            try:
                z = cs.logit(str(OUT_DIR / clip))
            except Exception:  # noqa: BLE001
                z = None
            if z is not None:
                v["clip_logit"] = float(z)
                v["clip_score"] = round(
                    1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))), 3)
        have = [v for v in variants if v.get("clip_logit") is not None]
        if len(have) >= 2:
            order = sorted(range(len(have)),
                           key=lambda i: -have[i]["clip_logit"])
            step = max(1, len(have) - 1)
            for k, i in enumerate(order):
                have[i]["clip_rank"] = 1.0 - k / step
            step_m = max(1, len(variants) - 1)
            for k, v in enumerate(variants):
                v["model_rank"] = 1.0 - k / step_m
            # клип решает только близкие случаи: 85% модель, 15% звук клипа
            variants.sort(key=lambda v: -(
                0.85 * v.get("model_rank", 0.0)
                + 0.15 * v.get("clip_rank", v.get("model_rank", 0.0))))

    return {
        **variants[0],
        "variants": variants,
        "mode": mode,
        "model": "ranker" if getattr(scorer, "ranker", None) else "linear",
        "stats": dbmod.feedback_stats(conn),
    }


def _track_json(r) -> dict:    return {
        "id": r["id"],
        "name": Path(r["path"]).name,
        "path": r["path"],
        "bpm": round(float(r["bpm"]), 2) if r["bpm"] else None,
        "camelot": r["camelot"],
        "key_name": r["key_name"],
        "duration": round(float(r["duration"] or 0), 2),
        "energy": round(float(r["energy_mean"] or 0), 4),
        "kind": r["kind"],
        "grid_ok": int(r["grid_ok"] or 0),
        "offset": round(float(r["grid_offset"] or 0), 4),
        "mix_in": round(float(r["mix_in"] or 0), 3),
        "drop": round(float(r["drop_at"] or 0), 3),
        "mix_out": round(float(r["mix_out"] or 0), 3),
    }


def _peaks(tid: int, n: int = 1400) -> list:
    if tid in PEAKS_CACHE:
        return PEAKS_CACHE[tid]
    conn = dbmod.connect(DB_PATH)
    row = conn.execute("SELECT path FROM tracks WHERE id = ?", (tid,)).fetchone()
    if not row:
        raise ValueError("нет такого трека")
    from .audio import load_mono

    y = load_mono(row["path"], 11025)
    step = max(1, y.size // n)
    peaks = []
    for i in range(n):
        seg = y[i * step:(i + 1) * step]
        if seg.size:
            peaks.append([round(float(seg.min()), 3), round(float(seg.max()), 3)])
        else:
            peaks.append([0.0, 0.0])
    PEAKS_CACHE[tid] = peaks
    return peaks


class Handler(BaseHTTPRequestHandler):
    server_version = "autodj"

    def log_message(self, fmt, *args):  # тише в консоли
        pass

    # ---------------------------------------------------------------- utils
    def _json(self, obj, code: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path, ctype: str) -> None:
        size = path.stat().st_size
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            try:
                a, b = rng[6:].split("-", 1)
                start = int(a) if a else 0
                end = int(b) if b else size - 1
            except ValueError:
                start, end = 0, size - 1
            start = max(0, min(start, size - 1))
            end = max(start, min(end, size - 1))
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            try:
                with path.open("rb") as f:
                    f.seek(start)
                    self.wfile.write(f.read(length))
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                pass
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        try:
            with path.open("rb") as f:
                while chunk := f.read(1 << 16):
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    # ---------------------------------------------------------------- GET
    def _api_tracks(self, qs) -> None:
        q = (qs.get("q") or [""])[0].strip()
        kind = (qs.get("kind") or ["track"])[0]
        try:
            limit = min(int((qs.get("limit") or ["400"])[0]), 2000)
        except ValueError:
            limit = 400

        conn = dbmod.connect(DB_PATH)
        sql = ("SELECT id, path, bpm, camelot, key_name, duration, energy_mean, "
               "kind, grid_ok, grid_offset, mix_in, drop_at, mix_out FROM tracks "
               "WHERE error IS NULL AND bpm IS NOT NULL")
        args: list = []
        if kind and kind != "all":
            sql += " AND kind = ?"
            args.append(kind)
        if q:
            sql += " AND (lower(path) LIKE ? OR lower(key_name) LIKE ?)"
            like = f"%{q.lower()}%"
            args += [like, like]
        sql += " ORDER BY bpm LIMIT ?"
        args.append(limit)
        rows = conn.execute(sql, args).fetchall()
        self._json({"tracks": [_track_json(r) for r in rows]})

    def _api_track(self, route: str) -> None:
        try:
            tid = int(route.rsplit("/", 1)[1])
        except ValueError:
            self._json({"error": "bad id"}, 400)
            return
        conn = dbmod.connect(DB_PATH)
        r = conn.execute("SELECT * FROM tracks WHERE id = ?", (tid,)).fetchone()
        if not r:
            self._json({"error": "нет такого трека"}, 404)
            return
        self._json({"track": _track_json(r)})

    def _api_peaks(self, route: str) -> None:
        try:
            tid = int(route.rsplit("/", 1)[1])
            self._json({"peaks": _peaks(tid)})
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 404)

    def _api_plan(self, qs) -> None:
        try:
            n = min(int((qs.get("tracks") or ["8"])[0]), 30)
            bpm = (qs.get("bpm") or [""])[0]
            seed = (qs.get("seed") or [""])[0]
            conn = dbmod.connect(DB_PATH)
            target, slots = plan_set(
                conn, n_tracks=n,
                target_bpm=float(bpm) if bpm else None,
                seed=int(seed) if seed else None,
            )
        except Exception as e:  # noqa: BLE001
            self._json({"error": str(e)}, 400)
            return

        self._json({
            "target_bpm": round(target, 2),
            "tracks": [
                {
                    "id": s.get("id"),
                    "name": Path(s["path"]).name,
                    "bpm": round(float(s["bpm"]), 2),
                    "camelot": s.get("camelot"),
                    "style": s.get("style", "blend"),
                    "mix_in": round(float(s.get("mix_in") or 0), 2),
                    "mix_out": round(float(s.get("mix_out") or 0), 2),
                    "duration": round(float(s.get("duration") or 0), 2),
                    "energy": round(float(s.get("energy_mean") or 0), 4),
                }
                for s in slots
            ],
        })

    def _audio_id(self, route: str) -> None:
        try:
            tid = int(route.rsplit("/", 1)[1])
        except ValueError:
            self._json({"error": "bad id"}, 400)
            return
        conn = dbmod.connect(DB_PATH)
        r = conn.execute("SELECT path FROM tracks WHERE id = ?", (tid,)).fetchone()
        if not r:
            self._json({"error": "нет такого трека"}, 404)
            return
        path = Path(r["path"])
        if not path.exists():
            self._json({"error": "файл не найден"}, 404)
            return
        self._file(path, _MIME.get(path.suffix.lower(), "application/octet-stream"))

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path
        qs = parse_qs(parsed.query)

        page = None
        if route in ("/", "/index.html"):
            page = APP
        elif route in ("/rate", "/rate.html"):
            page = RATE
        elif route in ("/find", "/find.html"):
            page = FIND
        elif route in ("/set", "/set.html"):
            page = INDEX
        if page is not None:
            if not page.exists():
                self._json({"error": f"нет {page.name}"}, 500)
                return
            data = page.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if route == "/api/scan":
            with SCAN_LOCK:
                data = dict(SCAN)
            try:
                conn = dbmod.connect(DB_PATH)
                data["tracks"] = int(conn.execute(
                    "SELECT count(*) FROM tracks").fetchone()[0])
            except Exception:  # noqa: BLE001
                data["tracks"] = 0
            self._json(data)
            return

        if route == "/api/find/artists":
            self._json({"results": _library_artists()})
            return

        if route == "/api/feedback/export":
            dest = OUT_DIR / "feedback.csv"
            try:
                conn = dbmod.connect(DB_PATH)
                fbmod.export_csv(conn, dest)
                self._file(dest, "text/csv; charset=utf-8")
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 500)
            return

        if route == "/api/broken":
            conn = dbmod.connect(DB_PATH)
            rows = conn.execute(
                "SELECT path, size, error FROM tracks "
                "WHERE error IS NOT NULL ORDER BY path"
            ).fetchall()
            self._json({"results": [
                {"name": Path(r["path"]).name, "path": r["path"],
                 "size": int(r["size"] or 0), "error": r["error"] or ""}
                for r in rows
            ]})
            return

        if route == "/api/find":
            q = (qs.get("q") or [""])[0].strip()
            if not q:
                self._json({"results": []})
                return
            try:
                self._json({"results": _find_tracks(q)})
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 502)
            return

        if route == "/api/find/chart":
            try:
                self._json({"results": _chart_tracks()})
            except Exception as e:  # noqa: BLE001
                self._json({"error": str(e)}, 502)
            return

        if route == "/api/find/wanted":
            conn = dbmod.connect(DB_PATH)
            self._json({"results": dbmod.list_wanted(conn)})
            return

        if route == "/api/tracks":
            self._api_tracks(qs)
            return
        if route.startswith("/api/track/"):
            self._api_track(route)
            return
        if route.startswith("/api/peaks/"):
            self._api_peaks(route)
            return
        if route == "/api/model":
            self._json(_model_status())
            return
        if route == "/api/model/eval":
            try:
                self._json(_model_eval())
            except Exception as e:  # noqa: BLE001
                self._json({"ok": False, "error": str(e)}, 500)
            return
        if route == "/api/plan":
            self._api_plan(qs)
            return

        if route == "/api/show/config":
            self._json(SHOW.describe())
            return

        if route == "/api/lights":
            self._json(SHOW.lights())
            return

        if route == "/api/set":
            with LOCK:
                self._json({"status": STATE["status"], "set": STATE["set"]})
            return

        if route == "/api/status":
            with LOCK:
                self._json({
                    "status": STATE["status"],
                    "message": STATE["message"],
                    "error": STATE["error"],
                })
            return

        if route.startswith("/audio/id/"):
            self._audio_id(route)
            return

        if route.startswith("/audio/clip/"):
            name = route.split("/audio/clip/", 1)[1]
            ok = (name == "rate_clip.flac"
                  or (name.startswith("rate_clip_") and name.endswith(".flac")))
            if not ok or "/" in name or "\\" in name:
                self._json({"error": "not found"}, 404)
                return
            path = OUT_DIR / name
            if not path.exists():
                self._json({"error": "клип ещё не готов"}, 404)
                return
            self._file(path, "audio/flac")
            return

        if route.startswith("/audio/"):
            name = route.split("/audio/", 1)[1]
            if name != AUDIO_NAME:
                self._json({"error": "not found"}, 404)
                return
            path = OUT_DIR / AUDIO_NAME
            if not path.exists():
                self._json({"error": "файл ещё не готов"}, 404)
                return
            self._file(path, "audio/flac")
            return

        self._json({"error": "not found"}, 404)

    # ---------------------------------------------------------------- POST
    def do_POST(self):
        route = urlparse(self.path).path

        if route == "/api/scan/start":
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                payload = {}
            path = str(payload.get("path") or "").strip()
            force = bool(payload.get("force"))
            if not path:
                self._json({"ok": False, "error": "не указан путь"}, 400)
                return
            with SCAN_LOCK:
                busy = SCAN["status"] == "scanning"
            if busy:
                self._json({"ok": False, "error": "скан уже идёт"}, 409)
                return
            _scan_update(status="scanning", path=path, total=0, done=0,
                         ok=0, skipped=0, failed=0, current="",
                         error=None, started=time.time())
            threading.Thread(target=_scan_worker, args=(path, force),
                             daemon=True).start()
            self._json({"ok": True})
            return

        if route == "/api/find/want":
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                payload = {}
            conn = dbmod.connect(DB_PATH)
            dbmod.add_wanted(
                conn, str(payload.get("title", "")), str(payload.get("artist", "")),
                str(payload.get("url", "")),
            )
            self._json({"ok": True})
            return

        if route == "/api/rate/prepare":
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                payload = {}
            mode = str(payload.get("mode") or "rate")
            try:
                self._json({"ok": True, **_rate_prepare(mode=mode)})
            except Exception as e:  # noqa: BLE001
                self._json({"ok": False, "error": str(e)}, 500)
            return

        if route == "/api/rate/vote":
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                payload = {}
            conn = dbmod.connect(DB_PATH)
            winner = payload.get("winner")
            losers = payload.get("losers")
            both_bad = str(payload.get("both_bad") or "").strip()
            if both_bad not in ("pair", "point", "recipe"):
                both_bad = ""
            if isinstance(winner, dict) or isinstance(losers, list):
                entries = []
                if isinstance(winner, dict):
                    entries.append((winner, 1))
                for r in (losers or []):
                    if isinstance(r, dict):
                        entries.append((r, 0))
                _save_compare(conn, entries, both_bad)
                self._json({"ok": True,
                            "stats": dbmod.feedback_stats(conn)})
                return
            pair_id = str(payload.get("pair_id", ""))
            rec = {}
            if isinstance(payload.get("record"), dict):
                rec = dict(payload["record"])
            if not rec:
                rec = dict(LAST_PAIRS.get(pair_id) or {})
            rec["vote"] = 1 if int(payload.get("vote", 0)) > 0 else 0
            if not rec.get("track_a"):
                # клип готовили до перезапуска сервера: восстанавливаем по id
                rec["track_a"] = str(payload.get("a_id", ""))
                rec["track_b"] = str(payload.get("b_id", ""))
                rec["style"] = str(payload.get("style", ""))
                for side, id_key in (("a", "a_id"), ("b", "b_id")):
                    try:
                        tid = int(payload.get(id_key) or 0)
                    except (TypeError, ValueError):
                        continue
                    tr = conn.execute(
                        "SELECT path, bpm, camelot, energy_mean FROM tracks WHERE id = ?",
                        (tid,),
                    ).fetchone()
                    if tr:
                        rec[f"track_{side}"] = tr["path"]
                        rec[f"{side}_bpm"] = float(tr["bpm"] or 0.0)
                        rec[f"{side}_key"] = tr["camelot"]
                        rec[f"{side}_energy"] = float(tr["energy_mean"] or 0.0)
            rec.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
            reasons = payload.get("reasons")
            if isinstance(reasons, list):
                rec["reasons"] = json.dumps(reasons, ensure_ascii=False)
            elif isinstance(reasons, str):
                rec["reasons"] = reasons
            dbmod.add_feedback(conn, rec)
            try:
                fbmod.append(JOURNAL, rec)
            except OSError as e:
                print(f"журнал оценок: не записался ({e})")
            feats = rec.get("features")
            if isinstance(feats, dict):
                from .online import OnlineScorer

                scorer = ONLINE or OnlineScorer()
                with ONLINE_LOCK:
                    scorer.update(feats, int(rec.get("vote") or 0))
            self._json({"ok": True, "stats": dbmod.feedback_stats(conn)})
            return

        if route == "/api/show/event":
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                payload = {}
            SHOW.handle(showmod.ShowEvent(
                type=str(payload.get("type", "unknown")),
                t=float(payload.get("t", 0.0)),
                data=payload.get("data") or {},
            ))
            self._json({"ok": True})
            return

        if route != "/api/render":
            self._json({"error": "not found"}, 404)
            return

        with LOCK:
            if STATE["status"] == "rendering":
                self._json({"ok": False, "error": "уже собирается"})
                return

        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = {}

        tracks = int(payload.get("tracks", 8))
        seed = payload.get("seed")
        bpm = payload.get("bpm")
        xfade = int(payload.get("xfade", 8))
        minutes = payload.get("minutes")

        threading.Thread(
            target=_build,
            args=(tracks, None if seed in (None, "") else int(seed),
                  None if bpm in (None, "") else float(bpm),
                  xfade, None if minutes in (None, "") else float(minutes)),
            daemon=True,
        ).start()
        self._json({"ok": True})


def _lan_ip() -> str:
    """IPv4 для локальной сети: 192.168.* важнее VPN-адресов."""
    import re
    import subprocess

    ips: list[str] = []
    try:
        proc = subprocess.run(["ipconfig"], capture_output=True, timeout=5)
        raw = proc.stdout or b""
        text = ""
        for enc in ("cp866", "cp1251", "utf-8"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if not text:
            text = raw.decode("cp866", errors="replace")
        ips = re.findall(r"IPv4[^:]*:\s*([0-9.]+)", text)
    except Exception:
        ips = []
    if not ips:
        import socket

        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ips = [s.getsockname()[0]]
            s.close()
        except Exception:
            return ""
    good = [ip for ip in ips
            if not ip.startswith("127.") and not ip.startswith("169.254.")]
    for prefix in ("192.168.", "10.", "172."):
        hit = next((ip for ip in good if ip.startswith(prefix)), None)
        if hit:
            return hit
    return good[0] if good else ""


def run(db: str = "library.db", out: str = "out",
        port: int = 8765, host: str = "127.0.0.1") -> None:
    global DB_PATH, OUT_DIR, JOURNAL, ONLINE, EMB_PATH
    DB_PATH = db
    OUT_DIR = Path(out)
    JOURNAL = fbmod.journal_path(db)
    from .online import OnlineScorer

    ONLINE = OnlineScorer(Path(db).with_name(Path(db).stem + ".online.json"))
    try:
        import os

        rp = Path(os.environ.get("AUTODJ_RANKER", "ranker.pt"))
        wp = Path(os.environ.get("AUTODJ_WINDOWS", "windows.npz"))
        have_model = rp.exists() or rp.with_suffix(".onnx").exists()
        if have_model and wp.exists():
            from .ranker import RankerScorer

            ONLINE.attach_ranker(RankerScorer(rp, wp))
            print(f"ranker: {rp} + {wp}")
        else:
            print("ranker: не найден (работает только линейка)")
    except Exception as e:  # noqa: BLE001
        print(f"ranker: не загрузился ({type(e).__name__}: {e})")
    EMB_PATH = Path("embeddings.npz")
    try:
        conn = dbmod.connect(db)
        added = fbmod.sync(conn, JOURNAL)
        seeded = fbmod.seed(conn, JOURNAL)
        if added or seeded:
            print(f"журнал оценок: из базы {seeded}, из журнала {added}")
    except Exception as e:  # noqa: BLE001
        print(f"журнал оценок: не удалось прочитать ({e})")

    SHOW.start()
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"autodj UI: http://{host}:{port}")
    if host in ("0.0.0.0", ""):
        ip = _lan_ip()
        if ip:
            print(f"локальная сеть: http://{ip}:{port}/rate")
        print("доступно всем в этой Wi-Fi/локальной сети; без пароля")
    print(f"база: {db}   вывод: {OUT_DIR.resolve()}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nостановлено")
