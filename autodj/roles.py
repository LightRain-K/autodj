"""Роли треков для шаблонов сетов (папки — мягкий приор, не жёсткая стена).

Смысловые папки: !PrePaty → preparty, PATY → main, POSTPATY → postparty,
тематические → thematic, Фанфры модерновые → fanfare.
Системные/общие папки (`_auto`, general и т.п.) роль не задают (None):
такие треки не отсекаются по папке и выбираются по энергии/вайбу/смыслу.
"""
from __future__ import annotations

from pathlib import Path

ROLE_LABELS = {
    "preparty": "Препати",
    "main": "Основа",
    "postparty": "Постпати",
    "thematic": "Тематические",
    "fanfare": "Фанфары",
    "general": "Общие",
}

_FOLDER_MAP = {
    "!prepaty": "preparty", "prepaty": "preparty", "preparty": "preparty",
    "pre-party": "preparty", "pre_party": "preparty", "warmup": "preparty",
    "warm_up": "preparty", "разогрев": "preparty", "препати": "preparty",
    "paty": "main", "party": "main", "main": "main", "основа": "main",
    "основной": "main",
    "postpaty": "postparty", "postparty": "postparty",
    "post-party": "postparty", "post_party": "postparty",
    "afterparty": "postparty", "постпати": "postparty", "закрытие": "postparty",
    "тематические": "thematic", "тематика": "thematic",
    "thematic": "thematic", "themes": "thematic",
    "фанфры модерновые": "fanfare", "фанфары модерновые": "fanfare",
    "фанфары": "fanfare", "фанфры": "fanfare",
    "fanfare": "fanfare", "fanfares": "fanfare", "stingers": "fanfare",
}


def folder_role(path: str | None) -> str | None:
    """Роль по смысловой папке; None для системных/общих папок."""
    p = str(path or "").replace("\\", "/")
    parts = [x for x in p.split("/") if x]
    if not parts:
        return None
    # имя файла — не папка
    segs = parts[:-1] if "." in parts[-1] and len(parts) > 1 else parts
    names = []
    if "music" in [x.lower() for x in segs]:
        i = [x.lower() for x in segs].index("music")
        if i + 1 < len(segs):
            names.append(segs[i + 1])
    names += segs
    for name in reversed(names):
        low = name.strip().lower()
        if low in _FOLDER_MAP:
            return _FOLDER_MAP[low]
        if low in ("_auto", "_incoming", "general", "общее", "system",
                   "системные", "other", "разное"):
            return None
    return None


_CLF_CACHE: dict = {}
_EMB_CACHE: dict = {}


def _load_prediction_data():
    if "loaded" in _CLF_CACHE:
        return _CLF_CACHE if _CLF_CACHE.get("model") is not None else None
    _CLF_CACHE["loaded"] = True
    try:
        import joblib
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        p = root / "data" / "role_classifier.joblib"
        if not p.exists():
            _CLF_CACHE["model"] = None
            return None
        bundle = joblib.load(p)
        _CLF_CACHE.update(bundle)
        idx_raw = {}
        ip = root / "data" / "library_index.json"
        if ip.exists():
            import json

            idx_raw = {str(k).replace("\\", "/").lower(): v
                       for k, v in json.loads(ip.read_text(encoding="utf-8")).items()}
        _CLF_CACHE["library_index"] = idx_raw
        for nm, fn in (("clap", "vibe_audio.npz"), ("text", "text_index.npz")):
            mp = root / "data" / fn
            arr = {}
            if mp.exists():
                import numpy as np

                z = np.load(str(mp), allow_pickle=False)
                arr = {str(k).replace("\\", "/").lower():
                       np.asarray(v, np.float32)
                       for k, v in zip(z["keys"], z["emb"])}
            _CLF_CACHE[nm] = arr
        # MERT (по звуку) для новых моделей ролей
        mp = root / "data" / "library_mert.npz"
        arr = {}
        if mp.exists():
            import numpy as np

            z = np.load(str(mp), allow_pickle=False)
            for k, v in zip(z["ids"], z["vec"]):
                vv = np.asarray(v, np.float32)
                n = float(np.linalg.norm(vv))
                arr[str(k).replace("\\", "/").lower()] = (
                    vv / n if n > 0 else vv)
        _CLF_CACHE["mert"] = arr
        return _CLF_CACHE
    except Exception:  # noqa: BLE001
        _CLF_CACHE["model"] = None
        return None


def predict_role(row: dict) -> tuple[str | None, float]:
    """Предсказать роль для трека без смысловой папки; (role, confidence)."""
    data = _load_prediction_data()
    if not data or data.get("model") is None:
        return None, 0.0
    try:
        import numpy as np

        key = str(row.get("path") or "").replace("\\", "/").lower()
        li = (data.get("library_index") or {}).get(key) or {}
        bpm = float(row.get("bpm") or 0.0)
        energy = float(li.get("energy") if li.get("energy") is not None
                       else row.get("energy_mean") or 0.0)
        dur = float(row.get("duration") or 0.0)
        vocal = float(li.get("vocal") if li.get("vocal") is not None else 0.0)
        num = np.array([[np.log2(max(bpm, 1.0) / 120.0), energy,
                         np.log2(max(dur, 10.0) / 180.0), vocal]],
                       np.float32)
        dim_c = int(data.get("dim_clap") or 512)
        dim_t = int(data.get("dim_text") or 1024)
        dim_m = int(data.get("dim_mert") or 768)
        cv = (data.get("clap") or {}).get(key)
        tv = (data.get("text") or {}).get(key)
        cv = cv if cv is not None else np.zeros(dim_c, np.float32)
        tv = tv if tv is not None else np.zeros(dim_t, np.float32)
        layout = data.get("feature_layout")
        if not layout:
            fs = str(data.get("feature_set") or "all")
            layout = ["num"]
            if fs == "all" or "clap" in fs:
                layout.append("clap")
            if fs == "all" or "text" in fs:
                layout.append("text")
        parts = []
        for part in layout:
            if part == "num":
                parts.append(num)
            elif part == "card":
                from . import sound_cards as _sc

                parts.append(np.array([_sc.features_for_model(row)], np.float32))
            elif part == "clap":
                parts.append(cv.reshape(1, -1))
            elif part == "text":
                parts.append(tv.reshape(1, -1))
            elif part == "mert":
                mv = (data.get("mert") or {}).get(key)
                mv = mv if mv is not None else np.zeros(dim_m, np.float32)
                parts.append(mv.reshape(1, -1))
        X = np.hstack(parts) if parts else num
        model = data["model"]
        proba = model.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        cls = data.get("classes") or []
        role = cls[idx] if idx < len(cls) else None
        return role, float(proba[idx])
    except Exception:  # noqa: BLE001
        return None, 0.0


def role_map_for_rows(rows: list[dict], key_fn=None,
                      predict_general: bool = True,
                      min_confidence: float = 0.40) -> dict[str, str]:
    """{ключ трека: роль}.

    Смысловые папки — роль из папки; системные/общие треки — роль по
    содержимому (role_classifier), если уверенность >= min_confidence.
    """
    out: dict[str, str] = {}
    need_predict = False
    for r in rows:
        k = (key_fn(r) if key_fn is not None
             else str(r.get("path") or "").replace("\\", "/").lower())
        role = folder_role(str(r.get("path") or ""))
        if role:
            out[k] = role
        elif predict_general:
            need_predict = True
    if not need_predict:
        return out
    for r in rows:
        k = (key_fn(r) if key_fn is not None
             else str(r.get("path") or "").replace("\\", "/").lower())
        if k in out or folder_role(str(r.get("path") or "")):
            continue
        role, conf = predict_role(r)
        if role and conf >= min_confidence:
            out[k] = role
    return out
