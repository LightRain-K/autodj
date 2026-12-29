"""Самопроверка «деления на вайбы» без ручной разметки.

Метрики:
- AUC: насколько оценка фасета отделяет треки с независимыми смысловыми
  свидетельствами (регулярки по названию/смыслу/тексту или звуковые
  ограничения: низкий вокал+высокая энергия для клуба и т.п.) от остальных;
- precision@10: доля топ-10 с валидным свидетельством (где применимо);
- ловушки: конкретные ложные срабатывания (Technotronic в «зиме/детском»,
  «День рождения» в Новом годе, E-Type Russian Lullaby в русской попсе,
  новогодние песни в «детском»/«весне»);
- сравнение с предыдущей версией `data/track_vibes_v1.npz` (если есть).

Запуск: `.venv\\\\Scripts\\\\python.exe -X utf8 tools\\\\eval_vibes.py`
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autodj import vibe_facets as vf  # noqa: E402


def _norm(x) -> str:
    return str(x or "").replace("\\", "/").lower()


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    pos = int(labels.sum())
    neg = int(len(labels) - pos)
    if pos < 3 or neg < 3:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # ties — средний ранг
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    rsum = float(ranks[labels].sum())
    return (rsum - pos * (pos + 1) / 2.0) / (pos * neg)


def _has(rx: str, text: str) -> bool:
    return bool(re.search(rx, text, flags=re.I | re.U))


def main() -> int:
    z = np.load(str(vf.NPZ_PATH), allow_pickle=False)
    keys = [_norm(k) for k in z["keys"]]
    facets = [str(x) for x in z["facets"]]
    scores = np.asarray(z["scores"], np.float64)
    evidence = (np.asarray(z["evidence"], np.float64)
                if "evidence" in z.files else None)
    old = None
    p_old = ROOT / "data" / "track_vibes_v1.npz"
    if p_old.exists():
        zo = np.load(str(p_old), allow_pickle=False)
        old_keys = [_norm(k) for k in zo["keys"]]
        old_map = {k: i for i, k in enumerate(old_keys)}
        old = np.zeros_like(scores)
        for j, f in enumerate(facets):
            if f in zo["facets"]:
                fj = int(list(zo["facets"]).index(f))
                for i, k in enumerate(keys):
                    if k in old_map:
                        old[i, j] = float(zo["scores"][old_map[k], fj])
            else:
                old[:, j] = np.nan
    n = len(keys)

    conn = sqlite3.connect(f"file:{(ROOT / 'library.db').as_posix()}?mode=ro",
                           uri=True)
    docs = {}
    lang = {}
    for path, l, sm, th, plain in conn.execute(
        "SELECT t.path, l.lang, l.summary_ru, l.themes_json, l.plain "
        "FROM tracks t LEFT JOIN track_lyrics l ON l.track_id=t.id "
        "WHERE t.error IS NULL AND t.kind='track' AND t.grid_ok=1 "
        "AND t.duration>45"
    ):
        k = _norm(path)
        lang[k] = str(l or "")
        docs[k] = " ".join(str(x or "") for x in (
            path, sm, th, str(plain or "")[:2500])).lower()
    conn.close()
    sc = json.load(open(ROOT / "data" / "sound_cards.json", encoding="utf-8"))
    cards = {_norm(k): v for k, v in sc.items()}

    def feat(k: str, name: str, default: float = 0.0) -> float:
        try:
            return float((cards.get(k) or {}).get(name) or default)
        except (TypeError, ValueError):
            return default

    texts = [docs.get(k, k) for k in keys]
    bpm = np.array([feat(k, "bpm") for k in keys])
    voc = np.array([feat(k, "vocal_index") for k in keys])
    en = np.array([feat(k, "energy_index") for k in keys])
    dance = np.array([feat(k, "dance_proxy") for k in keys])
    ist = np.array([1.0 if k in cards and (cards[k] or {}).get("audio_ok") else 0.0
                    for k in keys])

    # независимые проверочные признаки (не те же regex, что в билдере)
    evals: dict[str, tuple[np.ndarray, str | None]] = {}
    masks: dict[str, np.ndarray] = {
        "winter_newyear": np.array([_has(r"снег|снеж|зим|новогод|рождеств|ёлк|елк|январ|мороз|снегур", t) and not _has(r"день\s+рожден", t) for t in texts]),
        "summer_sea": np.array([_has(r"(?<![а-я])лет(?:о|ом|а|у|ний|няя|ние|них)|мор[еяю]|пляж|солнц|отпуск|каникул|парус|яхт|прибой", t) and not _has(r"новогод|рождеств|снег|снеж|зим", t) for t in texts]),
        "kids": np.array([_has(r"детский\s+сад|для\s+детей|мультфильм|мультик|колобок|чебураш|малыш|детская\s+песн|зверят|утренник", t) for t in texts]),
        "wedding": np.array([_has(r"свадьб|невест|жених|венчан|бракосочет", t) for t in texts]),
        "autumn_rain": np.array([_has(r"осен|листопад|дожд|слякот|зонт", t) and not _has(r"новогод|рождеств|снег|снеж|зим", t) for t in texts]),
        "spring": np.array([_has(r"весн|капел|подснеж|сирен|черем", t) and not _has(r"новогод|рождеств", t) for t in texts]),
        "fanfare_theatre": np.array([_has(r"фанфар|награжд|заставк|церемон|увертюр|оркестр", t) for t in texts]),
        "military_patriotic": np.array([_has(r"9\s*мая|день\s+победы|солдат|ветеран|родин|арми|отечеств", t) for t in texts]),
        "romance": np.array([_has(r"любов|романт|нежн|поцелу|свидан|сердц|объят|влюб", t) for t in texts]),
        "sadness": np.array([_has(r"груст|печал|расставан|тоск|слез|слёз|одинок|потер|разлук|боль", t) for t in texts]),
        "joy_fun": np.array([_has(r"весел|радост|смех|праздник|счасть|дружб|зажига", t) for t in texts]),
        "night_city": np.array([_has(r"ноч|город|огн|дорог|неон|такси|фонар|звёзд", t) for t in texts]),
        "lyrical_soul": np.array([_has(r"душ|судьб|памят|жизн|смысл|искрен|прощай|ангел|небо", t) for t in texts]),
        "calm_nature": np.array([_has(r"природ|лес|река|рассвет|тишин|покой|озер|горы|воздух|листв", t) for t in texts]),
        "drive_energy": (en > 0.55) & (dance > 0.78) & (ist > 0),
        "dance_party": (dance > 0.82) & (en > 0.55) & (bpm >= 112) & (bpm <= 142) & (ist > 0),
        "club_techno": (voc < 0.22) & (en > 0.50) & (bpm >= 120) & (bpm <= 146) & (ist > 0),
        "lounge_background": (voc < 0.15) & (en < 0.45) & (ist > 0),
        "retro": np.array([_has(r"paty\s+старое|technotronic|magic\s+affair|scooter|e-?type|maxx|2\s+unlimited|backstreet|ice\s*m|imperio|mr\.?\s*president|la\s+bouche|\bklf\b|scatman|masterboy|2\s+brothers|culture\s+beat|dr\.?\s*alban|\bgala\b|modern\s+talking", t) for t in texts]),
        "rock": np.array([_has(r"рок[-\s]|рок-н-ролл|рок-групп|панк|металл|гитар|nirvana|scorpions|evanescence|queen|sektor\s+gaza|король\s+и\s+шут|zveri|звери|кино|алиса|сплин|наутилус|би-2|ария|кипелов|metallica|nickelback|linkin\s+park", t) for t in texts]),
        "chanson": np.array([_has(r"шансон|блатн|дворов|застольн|лагер|колым|сидел|sektor\s+gaza|сектор\s+газа|король\s+и\s+шут|бутырка|михаил\s+круг|высоцк", t) for t in texts]),
        "russian_pop": np.array([lang.get(k) == "ru" for k in keys]),
        "friends_family": np.array([_has(r"друз|дружб|семь|семейн|родн|близк|поддержк|вместе|брат|сестр|мам|пап", t) for t in texts]),
        "slow_dance": (bpm <= 126) & (voc > 0.20) & (en < 0.70) & (ist > 0),
    }

    out = {}
    rows = []
    for j, f in enumerate(facets):
        lbl = masks.get(f)
        if lbl is None:
            continue
        s2 = scores[:, j]
        a2 = _auc(s2, lbl)
        a1 = _auc(old[:, j], lbl) if old is not None and not np.isnan(old[:, j]).any() else None
        top = np.argsort(-s2)[:10]
        p2 = float(lbl[top].mean())
        p1 = None
        if old is not None and not np.isnan(old[:, j]).any():
            top1 = np.argsort(-old[:, j])[:10]
            p1 = float(lbl[top1].mean())
        # доля в топ-10 с положительным evidence (для гейтовых)
        ev = float((evidence[top, j] >= 0.5).mean()) if evidence is not None else None
        out[f] = {
            "positives": int(lbl.sum()), "auc_v2": None if a2 is None else round(a2, 3),
            "auc_v1": None if a1 is None else round(a1, 3),
            "p10_v2": round(p2, 3), "p10_v1": None if p1 is None else round(p1, 3),
            "top10_evidence": None if ev is None else round(ev, 3),
            "top10": [Path(keys[int(i)]).stem[:34] for i in top],
        }
        rows.append((f, int(lbl.sum()), a1, a2, p1, p2))
        print(f"{f:18s} pos={int(lbl.sum()):3d} "
              f"AUC v1={('%.2f' % a1) if a1 is not None else ' -- '} "
              f"v2={('%.2f' % a2) if a2 is not None else ' -- '} "
              f"P@10 v1={('%.2f' % p1) if p1 is not None else ' -- '} "
              f"v2={p2:.2f}", flush=True)

    # ловушки
    name_of = {k: Path(k).stem for k in keys}

    def find(pred):
        return [i for i, k in enumerate(keys) if pred(k.lower())]

    traps = {}
    for label, pred, facet in (
        ("technotronic_get_up_winter", lambda s: "technotronic - get up" in s, "winter_newyear"),
        ("technotronic_get_up_kids", lambda s: "technotronic - get up" in s, "kids"),
        ("baskov_den_rozhdeniya_winter", lambda s: "басков - день рождения" in s, "winter_newyear"),
        ("e_type_russian_lullaby_ru_pop", lambda s: "russian lullaby" in s, "russian_pop"),
        ("ny_song_kids", lambda s: ("novogodn" in s or "новогод" in s) and "детск" not in s, "kids"),
    ):
        if facet not in facets:
            continue
        fj = facets.index(facet)
        sc2 = scores[:, fj]
        order = np.argsort(-sc2)
        rank_of = {int(i): int(r) for r, i in enumerate(order)}
        ii = find(pred)
        ranks = sorted(rank_of[i] for i in ii)
        traps[label] = {
            "facet": facet, "n_matches": len(ii),
            "best_rank": None if not ranks else min(ranks) + 1,
            "best_score": None if not ii else round(float(sc2[max(ii, key=lambda i: sc2[i])]), 3),
            "top1": Path(keys[int(order[0])]).stem[:36],
        }
        print(f"TRAP {label:30s} facet={facet:16s} best_rank={traps[label]['best_rank']} "
              f"score={traps[label]['best_score']} top1={traps[label]['top1']}", flush=True)

    aucs2 = [v["auc_v2"] for v in out.values() if v["auc_v2"] is not None]
    aucs1 = [v["auc_v1"] for v in out.values() if v["auc_v1"] is not None]
    p2s = [v["p10_v2"] for v in out.values() if v["auc_v2"] is not None]
    p1s = [v["p10_v1"] for v in out.values() if v["auc_v1"] is not None]
    summary = {
        "mean_auc_v1": round(float(np.mean(aucs1)), 3) if aucs1 else None,
        "mean_auc_v2": round(float(np.mean(aucs2)), 3) if aucs2 else None,
        "mean_p10_v1": round(float(np.mean(p1s)), 3) if p1s else None,
        "mean_p10_v2": round(float(np.mean(p2s)), 3) if p2s else None,
        "n_facets": len(aucs2),
    }
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)
    (ROOT / "data" / "vibe_eval.json").write_text(
        json.dumps({"summary": summary, "facets": out, "traps": traps},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
