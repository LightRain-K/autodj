"""Вайб-подбор сета: семантика, а не словарь тегов.

Пайплайн (zero-shot, без ручной разметки):
1. Локальная LLM (LM Studio, OpenAI-совместимый `/v1`) читает русское/английское
   описание мероприятия и понимает суть: три английских аудио-описания
   (старт / пик / финал), что избегать, форму энергетической дуги, политику
   вокала, BPM (если явно задан) и оценку длины сета.
2. CLAP (`laion/clap-htsat-unfused`, cached) кодирует эти описания в 512-d
   текстовые эмбеддинги; аудио-эмбеддинги всех треков собраны offline
   (`tools/build_vibe_index.py` → `data/vibe_audio.npz`).
3. Косинус «текст ↔ аудио» даёт семантическое сходство каждого трека с каждой
   фазой; z-оценки по библиотеке и вычитание avoid-эмбеддинга дают бонусы
   трекам ПО СЛОТАМ сета (старт/пик/финал).
4. `autodj.planner.plan_set(..., track_bonus=[...], arc={...})` собирает
   beam-search'ом совместимый сет (BPM/ключ/энергия/вокал остаются главными,
   вайб мягко направляет выбор и старт).

В приложении CLAP text-энкодер работает на CPU (быстро и не конфликтует с
GPU LM Studio); тяжёлые веса модели не скачиваются — всё берётся из кэшей.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

LM_URL_DEFAULT = "http://localhost:1234/v1"
LM_MODEL_DEFAULT = "google/gemma-3-12b"
CLAP_MODEL = "laion/clap-htsat-unfused"

DEFAULT_ARC = {"start": 0.35, "peak": 0.85, "peak_pos": 0.6, "end": 0.4}
VIBE_BONUS_SCALE = 0.30
VOCAL_BONUS_SCALE = 0.55
AVOID_WEIGHT = 0.50
# вес энергетической дуги при явной arc (вайб-сет): дуга важнее вайба
ARC_WEIGHT = 5.0

PHASES = ("warmup", "peak", "closing")


class VibeError(RuntimeError):
    """Понятная пользователю ошибка вайб-подбора."""


# --- 1. LLM: понимание описания --------------------------------------------

SYSTEM_PROMPT = """Ты — музыкальный эксперт и опытный DJ. Пользователь описывает мероприятие или желаемый вайб сета.
Пойми СУТЬ запроса (повод, аудиторию, время, настроение, что должно быть и чего быть не должно),
а не просто пересказывай слова. Верни СТРОГО один JSON-объект без Markdown и без пояснений:
{
  "warmup_en": "английское описание звучания для НАЧАЛА сета (1-2 предложения)",
  "peak_en": "английское описание звучания для ПИКА сета",
  "closing_en": "английское описание звучания для ФИНАЛА сета",
  "avoid_en": "английское описание нежелательного звучания или пустая строка",
  "arc": {"start": 0.0, "peak": 0.0, "peak_pos": 0.5, "end": 0.0},
  "vocal": "any" | "instrumental" | "vocal",
  "bpm_min": число или null,
  "bpm_max": число или null,
  "tracks_hint": целое или null,
  "summary_ru": "краткое понимание запроса на русском (1 предложение)"
}
Правила:
- arc: энергия 0.0 (очень спокойно/фон) .. 1.0 (максимальный танцпол); start — первые треки, peak — пик, peak_pos — доля сета, когда наступает пик (0.1..0.9), end — последние треки.
- peak_pos: если в описании есть время начала и конца мероприятия и время пика — вычисли точно: (пик − начало) / (конец − начало). Пример: 22:00–02:00 и «к 23:30 танцпол» → 1.5 ч / 4 ч = 0.375. Если времени нет — оцени по смыслу.
- bpm_min/bpm_max: указывай ТОЛЬКО если темп явно назван числом/диапазоном BPM или словами «быстрый темп»/«медленный темп»; по жанру не угадывай (иначе null).
- tracks_hint: если указана длительность/время мероприятия — минуты / 4.3, ограничь 2..40; иначе null.
- vocal: instrumental — если просят без вокала/минус/инструментал; vocal — если вокал важен; иначе any.
- warmup_en/peak_en/closing_en пиши ПО-АНГЛИЙСКИ как описание звучания для аудио-текстовой модели (CLAP): жанр/стиль, настроение, энергия, темп, тембр, инструменты, вокал, эпоха. Передавай смысл и контекст, не список тегов. Если запрос про единый вайб без фаз — все три могут быть близки, но передай нюансы.
- avoid_en: только конкретные нежелательные звуковые качества/жанры/вокал, если пользователь просил избегать; иначе "".
- summary_ru: одно предложение на русском."""


def _extract_json(text: str) -> dict:
    s = str(text or "").strip()
    if not s:
        raise VibeError("LLM вернула пустой ответ")
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise VibeError("LLM вернула ответ без JSON")
    frag = s[i:j + 1]
    try:
        data = json.loads(frag)
    except Exception:
        frag2 = re.sub(r",\s*([}\]])", r"\1", frag)
        try:
            data = json.loads(frag2)
        except Exception as e:
            raise VibeError(f"не удалось разобрать JSON от LLM: {e}") from e
    if not isinstance(data, dict):
        raise VibeError("LLM вернула не JSON-объект")
    return data


def _fnum(v, default: float) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float(default)
    return x if math.isfinite(x) else float(default)


def _norm_arc(raw: dict | None) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    start = min(1.0, max(0.0, _fnum(raw.get("start"), DEFAULT_ARC["start"])))
    peak = min(1.0, max(0.0, _fnum(raw.get("peak"), DEFAULT_ARC["peak"])))
    end = min(1.0, max(0.0, _fnum(raw.get("end"), DEFAULT_ARC["end"])))
    peak_pos = min(0.92, max(0.08, _fnum(raw.get("peak_pos"),
                                        DEFAULT_ARC["peak_pos"])))
    peak = max(peak, start, end)
    return {"start": round(start, 3), "peak": round(peak, 3),
            "peak_pos": round(peak_pos, 3), "end": round(end, 3)}


@dataclass
class VibeIntent:
    warmup_en: str
    peak_en: str
    closing_en: str
    avoid_en: str = ""
    arc: dict = field(default_factory=lambda: dict(DEFAULT_ARC))
    vocal: str = "any"
    bpm_range: tuple[float, float] | None = None
    tracks_hint: int | None = None
    summary_ru: str = ""
    model: str = ""
    prompt_ru: str = ""

    def captions(self) -> list[str]:
        caps = [str(self.warmup_en or "").strip(),
                str(self.peak_en or "").strip(),
                str(self.closing_en or "").strip()]
        base = next((c for c in caps if c), "")
        if not base:
            base = str(self.summary_ru or "").strip() or "dance music"
        return [c or base for c in caps]

    def to_dict(self) -> dict:
        return {
            "warmup_en": self.warmup_en,
            "peak_en": self.peak_en,
            "closing_en": self.closing_en,
            "avoid_en": self.avoid_en,
            "arc": dict(self.arc),
            "vocal": self.vocal,
            "bpm_range": list(self.bpm_range) if self.bpm_range else None,
            "tracks_hint": self.tracks_hint,
            "summary_ru": self.summary_ru,
            "model": self.model,
        }


def _has_explicit_bpm(text: str) -> bool:
    t = str(text or "")
    return bool(
        re.search(r"\d{2,3}\s*-\s*\d{2,3}\s*(?:bpm|бпм|бмп)", t, re.I)
        or re.search(r"\d{2,3}\s*(?:bpm|бпм|бмп)", t, re.I)
        or re.search(r"быстр\w*\s+темп|медленн\w*\s+темп|побыстрее|"
                     r"помедленнее|темп\w*\s+(?:выше|ниже|побыстрее|"
                     r"помедленнее)|скоростн\w*|fast\s+tempo|slow\s+tempo",
                     t, re.I))


def _explicit_duration_min(text: str) -> float | None:
    """Длительность мероприятия из текста (для tracks_hint), если указана."""
    t = str(text or "")
    m = re.search(r"(?<!\d)(\d{1,2})[:.](\d{2})\s*(?:-|–|—|до)\s*"
                  r"(\d{1,2})[:.](\d{2})(?!\d)", t)
    if m:
        try:
            h1, m1, h2, m2 = (int(m.group(i)) for i in range(1, 5))
            if 0 <= h1 <= 23 and 0 <= h2 <= 23 and 0 <= m1 <= 59 and 0 <= m2 <= 59:
                a, b = h1 * 60 + m1, h2 * 60 + m2
                if b <= a:
                    b += 24 * 60
                if 30 <= b - a <= 12 * 60:
                    return float(b - a)
        except ValueError:
            pass
    mh = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:час|часа|часов|hours?|h\b)", t)
    if mh:
        try:
            h = float(mh.group(1).replace(",", "."))
            if 0.5 <= h <= 12:
                return float(h * 60.0)
        except ValueError:
            pass
    mm = re.search(r"(\d{2,3})\s*(?:мин|минут|minutes?|min\b)", t)
    if mm:
        v = float(mm.group(1))
        if 20 <= v <= 720:
            return v
    return None


def _coerce_intent(data: dict, model: str = "", prompt_ru: str = "") -> VibeIntent:
    caps = [str(data.get(k) or "").strip()
            for k in ("warmup_en", "peak_en", "closing_en")]
    if not any(caps):
        # на случай старого/упрощённого формата
        alt = str(data.get("vibe_en") or data.get("caption_en") or "").strip()
        if alt:
            caps = [alt, alt, alt]
    if not any(caps):
        raise VibeError("LLM не вернула описания звучания (warmup/peak/closing)")
    base = next((c for c in caps if c), "")
    caps = [c or base for c in caps]
    vocal = str(data.get("vocal") or "any").strip().lower()
    if vocal not in ("any", "instrumental", "vocal"):
        vocal = "any"
    lo = data.get("bpm_min")
    hi = data.get("bpm_max")
    bpm_range = None
    try:
        lo_f = float(lo) if lo is not None else None
        hi_f = float(hi) if hi is not None else None
    except (TypeError, ValueError):
        lo_f = hi_f = None
    if lo_f is None and hi_f is not None:
        lo_f = hi_f - 4.0
    if hi_f is None and lo_f is not None:
        hi_f = lo_f + 4.0
    if lo_f is not None and hi_f is not None:
        lo_f, hi_f = min(lo_f, hi_f), max(lo_f, hi_f)
        if 40.0 <= lo_f and hi_f <= 230.0:
            bpm_range = (lo_f, hi_f)
    # LLM иногда угадывает BPM/длительность по жанру — учитываем только если
    # они действительно есть в описании.
    if bpm_range is not None and prompt_ru and not _has_explicit_bpm(prompt_ru):
        bpm_range = None
    hint = data.get("tracks_hint")
    try:
        hint_i = int(hint) if hint is not None else None
    except (TypeError, ValueError):
        hint_i = None
    dur_min = _explicit_duration_min(prompt_ru) if prompt_ru else None
    if dur_min is not None:
        # длительность явно указана — считаем число треков сами (4.3 мин/трек)
        hint_i = int(round(dur_min / 4.3))
    elif prompt_ru:
        mcount = re.search(r"(\d+)\s*(?:трек|песн|tracks?)", prompt_ru, re.I)
        if mcount:
            try:
                hint_i = int(mcount.group(1))
            except ValueError:
                pass
        elif not re.search(r"(\d+\s*(?:час|мин|minutes?|hours?))",
                           prompt_ru, re.I):
            # времени/длительности/числа треков в тексте нет — не доверяем
            # выдуманному LLM числу
            hint_i = None
    if hint_i is not None:
        hint_i = max(2, min(40, hint_i))
    return VibeIntent(
        warmup_en=caps[0], peak_en=caps[1], closing_en=caps[2],
        avoid_en=str(data.get("avoid_en") or "").strip(),
        arc=_norm_arc(data.get("arc")),
        vocal=vocal, bpm_range=bpm_range, tracks_hint=hint_i,
        summary_ru=str(data.get("summary_ru") or "").strip(),
        model=str(model or ""), prompt_ru=str(prompt_ru or ""),
    )


def _lm_base(base_url: str | None = None) -> str:
    return str(base_url or os.environ.get("AUTODJ_LMSTUDIO_URL")
               or LM_URL_DEFAULT).rstrip("/")


def _pick_lm_model(base: str, preferred: str | None = None) -> str:
    import requests

    try:
        r = requests.get(base + "/models", timeout=6)
        r.raise_for_status()
        ids = [str(m.get("id")) for m in (r.json().get("data") or [])
               if m.get("id")]
    except Exception as e:  # noqa: BLE001
        raise VibeError(
            "LM Studio не отвечает на " + base + " — запусти локальный сервер "
            "LM Studio (Developer → Start Server) или укажи AUTODJ_LMSTUDIO_URL") from e
    if not ids:
        raise VibeError("в LM Studio не загружено ни одной модели")
    pref = preferred or os.environ.get("AUTODJ_LMSTUDIO_MODEL") or ""
    if pref and pref in ids:
        return pref
    if LM_MODEL_DEFAULT in ids:
        return LM_MODEL_DEFAULT
    cands = [x for x in ids if "embed" not in x.lower()]
    if not cands:
        cands = ids
    # предпочитаем instruct/chat модели побольше
    cands.sort(key=lambda x: (("gemma" in x.lower() or "qwen" in x.lower()),
                              "-12b" in x.lower() or "12b" in x.lower(),
                              len(x)), reverse=True)
    return cands[0]


def interpret_description(text: str, base_url: str | None = None,
                          model: str | None = None,
                          timeout: float = 180.0) -> VibeIntent:
    """LLM (LM Studio) понимает описание и возвращает VibeIntent."""
    import requests

    prompt = str(text or "").strip()
    if not prompt:
        raise VibeError("пустое описание мероприятия")
    base = _lm_base(base_url)
    chosen = _pick_lm_model(base, model)
    payload = {
        "model": chosen,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 1000,
    }
    try:
        r = requests.post(base + "/chat/completions", json=payload,
                          timeout=(6, float(timeout)))
    except Exception as e:  # noqa: BLE001
        raise VibeError(f"ошибка обращения к LM Studio: {e}") from e
    if r.status_code != 200:
        raise VibeError(f"LM Studio вернула {r.status_code}: {r.text[:200]}")
    try:
        content = r.json()["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise VibeError(f"неожиданный ответ LM Studio: {e}") from e
    raw = _extract_json(content)
    return _coerce_intent(raw, model=chosen, prompt_ru=prompt)


# --- 2. CLAP text encoder (локальный кэш, CPU) -----------------------------

class ClapTextEncoder:
    def __init__(self, model_name: str = CLAP_MODEL, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()
        self._model = None
        self._proc = None
        self._torch = None
        self._cache: dict[str, np.ndarray] = {}
        self.dim: int | None = None

    def _load(self):
        if self._model is not None:
            return
        from .torch_env import ensure_torch

        torch = ensure_torch()
        try:
            from transformers import ClapModel, ClapProcessor
        except Exception as e:  # noqa: BLE001
            raise VibeError(f"transformers/CLAP недоступны: {e}") from e
        try:
            model = ClapModel.from_pretrained(self.model_name,
                                              local_files_only=True)
            proc = ClapProcessor.from_pretrained(self.model_name,
                                                 local_files_only=True)
        except Exception as e:  # noqa: BLE001
            raise VibeError(
                f"CLAP-модель {self.model_name} не найдена в локальном кэше "
                f"({e}); один раз скачай её или проверь HF-кэш") from e
        dev = self.device
        if dev != "cpu" and not torch.cuda.is_available():
            dev = "cpu"
        model = model.to(dev).eval()
        self._model, self._proc, self._torch, self.device = model, proc, torch, dev

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = [str(t or "").strip() for t in texts]
        todo = [t for t in dict.fromkeys(texts)
                if t and t not in self._cache]
        if todo:
            with self._lock:
                self._load()
                torch = self._torch
                proc = self._proc
                model = self._model
                for i in range(0, len(todo), 8):
                    batch = todo[i:i + 8]
                    with torch.no_grad():
                        inp = proc(text=batch, return_tensors="pt",
                                   padding=True)
                        inp = {k: (v.to(self.device) if hasattr(v, "to") else v)
                               for k, v in inp.items()}
                        out = model.get_text_features(**inp)
                        e = (out.pooler_output if hasattr(out, "pooler_output")
                             else out)
                        e = torch.nn.functional.normalize(
                            e, dim=-1).cpu().numpy().astype(np.float32)
                    for j, t in enumerate(batch):
                        self._cache[t] = e[j]
                    if self.dim is None:
                        self.dim = int(e.shape[1])
        dim = self.dim or 512
        if not texts:
            return np.zeros((0, dim), np.float32)
        zero = np.zeros(dim, np.float32)
        return np.stack([self._cache.get(t, zero) for t in texts])


_TEXT_ENCODER: ClapTextEncoder | None = None
_TEXT_LOCK = threading.Lock()


def get_text_encoder() -> ClapTextEncoder:
    global _TEXT_ENCODER
    if _TEXT_ENCODER is None:
        with _TEXT_LOCK:
            if _TEXT_ENCODER is None:
                _TEXT_ENCODER = ClapTextEncoder()
    return _TEXT_ENCODER


# --- 3. Аудио-индекс и вайб-бонусы -----------------------------------------

def _key(row_or_path) -> str:
    p = (str(row_or_path.get("path") or "") if isinstance(row_or_path, dict)
         else str(row_or_path or ""))
    return p.replace("\\", "/").lower()


def _find_data(name: str) -> Path | None:
    for base in (ROOT / "data", Path("data")):
        p = base / name
        if p.exists():
            return p
    return None


class VibeIndex:
    """CLAP-эмбеддинги треков + расчёт бонусов по фазам сета."""

    def __init__(self, audio_path: Path | str | None = None,
                 library_path: Path | str | None = None):
        ap = Path(audio_path) if audio_path else _find_data("vibe_audio.npz")
        if ap is None or not ap.exists():
            raise FileNotFoundError(
                "vibe-индекс не собран: запусти tools/build_vibe_index.py")
        z = np.load(str(ap), allow_pickle=False)
        self.keys = [str(k) for k in z["keys"]]
        emb = np.asarray(z["emb"], np.float32)
        if emb.ndim != 2:
            emb = emb.reshape(len(self.keys), -1)
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        self.emb = (emb / np.maximum(norm, 1e-8)).astype(np.float32)
        self.dim = int(self.emb.shape[1]) if self.emb.size else 512
        self.key_map = {k: i for i, k in enumerate(self.keys)}
        self.name_map: dict[str, int] = {}
        for i, k in enumerate(self.keys):
            self.name_map.setdefault(k.split("/")[-1], i)
        self._vocal: dict[str, float] = {}
        lp = Path(library_path) if library_path else _find_data(
            "library_index.json")
        if lp is not None and lp.exists():
            try:
                idx = json.loads(lp.read_text(encoding="utf-8"))
                for k, v in idx.items():
                    if v.get("vocal") is not None:
                        self._vocal[_key(k)] = float(v["vocal"])
            except Exception:  # noqa: BLE001
                self._vocal = {}
        vals = np.array(list(self._vocal.values()), np.float32)
        self._vocal_mean = float(vals.mean()) if vals.size else 0.0
        self._vocal_std = float(vals.std()) if vals.size else 1.0

    def position(self, row: dict) -> int | None:
        k = _key(row)
        p = self.key_map.get(k)
        if p is not None:
            return p
        return self.name_map.get(k.split("/")[-1])

    def phase_z(self, captions, avoid: str = "",
                encoder: ClapTextEncoder | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """z-оценки сходства треков с фазами: (3×N_lib, raw 3×N_lib)."""
        enc = encoder or get_text_encoder()
        caps = [str(c or "").strip() for c in captions]
        base = next((c for c in caps if c), "")
        if not base:
            raise VibeError("пустые описания фаз")
        caps = [c or base for c in caps]
        avoid_s = str(avoid or "").strip()
        texts = list(caps) + ([avoid_s] if avoid_s else [])
        vecs = np.asarray(enc.encode(texts), np.float32)
        if vecs.ndim != 2 or vecs.shape[0] < len(texts):
            raise VibeError("CLAP text encoder вернул неверную форму")
        if int(vecs.shape[1]) != self.dim:
            raise VibeError(
                f"размерность CLAP text ({vecs.shape[1]}) не совпадает с "
                f"аудио-индексом ({self.dim}) — пересобери vibe_audio.npz")
        raw_all = self.emb @ vecs[:len(caps)].T   # N×3
        z_avoid = None
        if avoid_s:
            sa = (self.emb @ vecs[-1]).astype(np.float64)
            z_avoid = (sa - sa.mean()) / (sa.std() + 1e-8)
        zs = []
        for k in range(len(caps)):
            s = raw_all[:, k].astype(np.float64)
            zp = (s - s.mean()) / (s.std() + 1e-8)
            if z_avoid is not None:
                v = zp - AVOID_WEIGHT * np.clip(z_avoid, -2.5, 2.5)
                v = (v - v.mean()) / (v.std() + 1e-8)
            else:
                v = zp
            zs.append(v.astype(np.float32))
        return np.stack(zs), raw_all.astype(np.float32)

    @staticmethod
    def blend_weights(arc: dict, frac: float) -> tuple[float, float, float]:
        """Веса (warmup, peak, closing) для позиции сета frac 0..1."""
        peak_pos = min(0.92, max(0.08, _fnum(
            (arc or {}).get("peak_pos"), DEFAULT_ARC["peak_pos"])))
        f = min(1.0, max(0.0, float(frac)))
        if f <= peak_pos:
            a = f / peak_pos
            return (1.0 - a, a, 0.0)
        a = (f - peak_pos) / max(1e-6, 1.0 - peak_pos)
        return (0.0, 1.0 - a, a)

    def bonuses_for_intent(self, intent: VibeIntent, rows: list[dict],
                           n_tracks: int,
                           encoder: ClapTextEncoder | None = None
                           ) -> tuple[list[dict[str, float]], dict]:
        """track_bonus по слотам сета (список dict) + отчёт для UI/отладки."""
        arc = _norm_arc(intent.arc)
        caps = intent.captions()
        z, raw = self.phase_z(caps, intent.avoid_en, encoder=encoder)
        n = max(2, int(n_tracks))
        positions = [self.position(r) for r in rows]
        vocal_pref = {"instrumental": -1.0, "vocal": 0.6}.get(
            str(intent.vocal or "any"), 0.0)
        extra: list[float] = []
        for r in rows:
            e = 0.0
            k = _key(r)
            if vocal_pref:
                voc = self._vocal.get(k)
                if voc is None:
                    voc = self._vocal.get(k.split("/")[-1])
                if voc is not None:
                    vz = (voc - self._vocal_mean) / max(1e-6, self._vocal_std)
                    e += (vocal_pref * VOCAL_BONUS_SCALE
                          * float(np.clip(vz, -1.5, 1.5)))
            if intent.bpm_range:
                try:
                    bpm = float(r.get("bpm") or 0.0)
                except (TypeError, ValueError):
                    bpm = 0.0
                if bpm > 0:
                    lo, hi = intent.bpm_range
                    e += 0.3 if (lo - 2.0) <= bpm <= (hi + 2.0) else -0.6
            extra.append(e)

        slots: list[dict[str, float]] = []
        for i in range(n):
            frac = i / max(1, n - 1)
            w = self.blend_weights(arc, frac)
            d: dict[str, float] = {}
            for j, r in enumerate(rows):
                k = _key(r)
                p = positions[j]
                b = 0.0
                if p is not None:
                    zz = w[0] * float(z[0, p]) + w[1] * float(z[1, p]) \
                        + w[2] * float(z[2, p])
                    b = float(np.clip(zz, -2.5, 2.5)) * VIBE_BONUS_SCALE
                b += extra[j]
                d[k] = float(np.clip(b, -2.5, 2.5))
            slots.append(d)

        phase_top: dict[str, list[dict]] = {}
        for k, (phase, cap) in enumerate(zip(PHASES, caps)):
            order = np.argsort(-z[k])[:5]
            phase_top[phase] = [
                {"file": Path(self.keys[int(j)]).name,
                 "z": round(float(z[k, int(j)]), 2),
                 "cos": round(float(raw[int(j), k]), 3)}
                for j in order
            ]
        info = {
            "phase_top": phase_top,
            "bonus_scale": VIBE_BONUS_SCALE,
            "vocal_pref": intent.vocal,
            "bpm_range": list(intent.bpm_range) if intent.bpm_range else None,
            "arc": arc,
        }
        return slots, info


_INDEX: VibeIndex | None = None
_INDEX_TRIED = False
_INDEX_LOCK = threading.Lock()
TEXT_BONUS_SCALE = 0.30
_TEXT_INDEX = None
_TEXT_TRIED = False
_BGE = None


def get_index() -> VibeIndex | None:
    global _INDEX, _INDEX_TRIED
    if _INDEX_TRIED:
        return _INDEX
    with _INDEX_LOCK:
        if not _INDEX_TRIED:
            try:
                _INDEX = VibeIndex()
            except Exception:  # noqa: BLE001
                _INDEX = None
            _INDEX_TRIED = True
    return _INDEX


def _text_bonus_slots(description: str, rows: list[dict], n: int) -> dict:
    """Смысловой бонус bge-m3 по описанию (русский запрос → тексты треков)."""
    global _TEXT_INDEX, _TEXT_TRIED, _BGE
    text = str(description or "").strip()
    if not text:
        return {}
    if not _TEXT_TRIED:
        _TEXT_TRIED = True
        try:
            from .text_embed import INDEX_PATH, TextIndex

            if INDEX_PATH.exists():
                _TEXT_INDEX = TextIndex()
        except Exception:  # noqa: BLE001
            _TEXT_INDEX = None
    if _TEXT_INDEX is None:
        return {}
    keys = [_key(r) for r in rows]
    if not any(k in _TEXT_INDEX.pos for k in keys):
        return {}
    try:
        if _BGE is None:
            from .text_embed import BgeEncoder

            _BGE = BgeEncoder(device="cpu")
        qv = _BGE.encode([text])[0]
        sims = _TEXT_INDEX.emb @ qv
        s = sims.astype("float64")
        z = (s - float(s.mean())) / max(1e-8, float(s.std()))
        return {_TEXT_INDEX.keys[i]: float(z[i])
                for i in range(min(len(_TEXT_INDEX.keys), len(z)))}
    except Exception:  # noqa: BLE001
        return {}


# --- 4. Сборка сета ---------------------------------------------------------

def build_vibe_plan(conn, description: str, n_tracks: int = 0,
                    target_bpm: float | None = None, *,
                    intent: VibeIntent | None = None,
                    index: VibeIndex | None = None,
                    encoder: ClapTextEncoder | None = None,
                    lm_base: str | None = None,
                    lm_model: str | None = None,
                    **kwargs) -> tuple[float, list[dict], dict]:
    """Описание → VibeIntent (LLM) → CLAP-бонусы по слотам → plan_set.

    n_tracks: 0/None — взять tracks_hint от LLM (или 8).
    Возвращает (seed_bpm, tracks, info).
    """
    from . import compat
    from .planner import _rows, plan_set

    if intent is None:
        intent = interpret_description(description, base_url=lm_base,
                                      model=lm_model)
    idx = index if index is not None else get_index()
    if idx is None:
        raise VibeError(
            "vibe-аудиоиндекс не собран: запусти "
            "`python tools/build_vibe_index.py` (CLAP-эмбеддинги треков)")
    n = int(n_tracks or 0)
    if n <= 0:
        n = int(intent.tracks_hint or 8)
    n = max(2, min(40, n))
    rows = _rows(conn)
    if not rows:
        raise VibeError("в библиотеке нет подходящих треков")
    bonus_slots, binfo = idx.bonuses_for_intent(
        intent, rows, n, encoder=encoder)
    # смысловой бонус bge-m3: ловит «про любовь/лето/Новый год» по текстам
    tz = _text_bonus_slots(description, rows, n)
    text_bonus_used = False
    if tz:
        text_bonus_used = True
        for d in bonus_slots:
            for k in list(d.keys()):
                zz = tz.get(k, 0.0)
                d[k] = float(np.clip(d[k] + TEXT_BONUS_SCALE * float(
                    np.clip(zz, -2.5, 2.5)), -2.5, 2.5))
    if "arc_weight" not in kwargs:
        kwargs["arc_weight"] = ARC_WEIGHT
    target, slots = plan_set(
        conn, n_tracks=n, target_bpm=target_bpm,
        track_bonus=bonus_slots, arc=dict(intent.arc), **kwargs)

    lv = {"green": 0, "yellow": 0, "red": 0}
    for a, b in zip(slots, slots[1:]):
        lv[compat.transition_compat(a, b)["level"]] += 1
    info = {
        "intent": intent.to_dict(),
        "summary_ru": intent.summary_ru,
        "captions": dict(zip(PHASES, intent.captions())),
        "phase_top": binfo["phase_top"],
        "compat": lv,
        "n_tracks": n,
        "target_bpm": round(float(target), 2),
        "vibe_index": True,
        "text_bonus": text_bonus_used,
    }
    return float(target), slots, info
