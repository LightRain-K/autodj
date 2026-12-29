"""Группы дублей треков (одна песня в разных папках/написаниях).

Без ручной разметки: нормализуем название (транслитерация кириллицы,
чистка мусора/цифр/суффиксов) + BPM/длительность. Два трека считаются
дублями, если совпадают/очень близки токены названия и BPM (<=0.8%) и
длительность (<=4 с). Сохраняет `data/duplicate_groups.json`
({normalized_path: group_id}) и `data/duplicate_groups_meta.json`.
"""
from __future__ import annotations

import json
import os
import math
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_CYR = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}
_JUNK = re.compile(
    r"(zaycev|hitmo|muzmo|muzlome|mp3|hotplayer|galamp3|muztron|vk\.com|"
    r"lightaudio|promodj|radio|zaycev\.net|\.fm|\.mp3|\.flac|www|remix|"
    r"extended|original|cover|mix|radio edit|edit|live|slowed|reverb)", re.I)


def translit(s: str) -> str:
    out = []
    for ch in str(s or "").lower():
        out.append(_CYR.get(ch, ch))
    return "".join(out)


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s)
            if not t.isdigit() and len(t) > 1}


def title_parts(path: str) -> tuple[set[str], set[str]]:
    """(все токены имени файла, токены названия после исполнителя)."""
    stem = Path(str(path or "")).stem.lower()
    s = translit(stem).replace("_", " ")
    s = _JUNK.sub(" ", s)
    full = _tokens(s)
    parts = re.split(r"\s+[-\u2013\u2014]\s+", s, maxsplit=1)
    title = _tokens(parts[1]) if len(parts) == 2 and parts[1].strip() else full
    if not title:
        title = full
    return full, title


def title_tokens(path: str) -> set[str]:
    return title_parts(path)[0]


def similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    # допускаем различия транслитерации (pervyjj/pervyy): префикс 4+ символов
    fuzzy = 0
    used_b = set()
    for x in a - (a & b):
        for y in b - (a & b):
            if y in used_b:
                continue
            if len(x) >= 4 and len(y) >= 4 and (x.startswith(y[:4]) or y.startswith(x[:4])):
                fuzzy += 1
                used_b.add(y)
                break
    union = len(a | b) - fuzzy
    score = (inter + fuzzy) / max(1, union)
    # если одно название — подмножество другого (с длинным хвостом)
    if inter >= 2 and (inter / max(1, min(len(a), len(b)))) >= 0.75:
        score = max(score, 0.72)
    return score


def main() -> int:
    dbp = Path(os.environ.get("AUTODJ_DB_PATH") or (ROOT / "library.db"))
    conn = sqlite3.connect(f"file:{dbp.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT id, path, bpm, duration, camelot, energy_mean FROM tracks "
        "WHERE error IS NULL AND kind='track' AND grid_ok=1 AND duration>45 "
        "ORDER BY id")]
    conn.close()
    for r in rows:
        r["key"] = str(r["path"]).replace("\\", "/").lower()
        full, title = title_parts(r["path"])
        r["toks"] = full
        r["title_toks"] = title

    # кандидаты: похожие токены + близкий BPM/длительность
    parent = {r["key"]: r["key"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n = len(rows)
    pairs = 0

    def _compatible(a, b) -> bool:
        ba, da = float(a.get("bpm") or 0), float(a.get("duration") or 0)
        bb, db = float(b.get("bpm") or 0), float(b.get("duration") or 0)
        if ba > 0 and bb > 0 and abs(bb / ba - 1.0) > 0.015:
            return False
        if da > 0 and db > 0:
            # одна песня, но не бесконечно разные версии/обрезки
            if abs(da - db) > max(4.0, 0.04 * max(da, db)):
                return False
        if similarity(a["toks"], b["toks"]) < 0.74:
            return False
        if similarity(a["title_toks"], b["title_toks"]) < 0.55:
            return False
        return True

    for i in range(n):
        a = rows[i]
        if len(a["toks"]) < 2:
            continue
        for j in range(i + 1, n):
            b = rows[j]
            if b["toks"] and not (a["toks"] & b["toks"]):
                # быстрый отсев: без общих токенов similarity почти всегда 0
                continue
            if _compatible(a, b):
                union(a["key"], b["key"])
                pairs += 1
    by_key = {r["key"]: r for r in rows}
    groups: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        groups[find(r["key"])].append(r["key"])
    mapping = {}
    gid = 0
    group_list = []
    for _root_key, members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(members) < 2:
            continue
        # union-find мог связать цепочкой A~B~C, где A и C не дубли:
        # разбиваем на клики, где каждый совместим с каждым в группе
        cliques: list[list[str]] = []
        for m in sorted(members):
            placed = False
            for cl in cliques:
                if all(_compatible(by_key[m], by_key[x]) for x in cl):
                    cl.append(m)
                    placed = True
                    break
            if not placed:
                cliques.append([m])
        for cl in cliques:
            if len(cl) < 2:
                continue
            ann = [by_key[m] for m in cl]
            for m in cl:
                mapping[m] = f"dup_{gid}"
            group_list.append({
                "id": f"dup_{gid}", "n": len(cl),
                "names": [Path(m).stem[:60] for m in cl[:8]],
                "bpms": [round(float(r.get("bpm") or 0), 1) for r in ann[:8]],
            })
            gid += 1
    out = ROOT / "data" / "duplicate_groups.json"
    meta = ROOT / "data" / "duplicate_groups_meta.json"
    for path, payload in ((out, json.dumps(mapping, ensure_ascii=False, indent=0)),
                          (meta, json.dumps({
                              "groups": gid, "tracks_in_groups": len(mapping),
                              "candidate_pairs": pairs,
                              "examples": group_list[:40]},
                              ensure_ascii=False, indent=1))):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        import os as _os
        for _i in range(5):
            try:
                _os.replace(tmp, path)
                break
            except PermissionError:
                if _i >= 4:
                    raise
                import time as _t
                _t.sleep(0.1 * (_i + 1))
    print(f"groups={gid}, tracks={len(mapping)}, pairs={pairs} -> {out}")
    for g in group_list[:15]:
        print(" ", g["id"], g["n"], g["bpms"][:5], "|", g["names"][:4])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
