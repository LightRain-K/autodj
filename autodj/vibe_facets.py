"""Вайб-фасеты v2: единая таксономия настроений/стилей для подбора и чата.

Каждый фасет = смысловой запрос для bge-m3 + лексические свидетельства
(регулярки по названию/смыслу/тексту) + звуковой профиль (sound card) +
перенос вайба по звучанию (MERT/CLAP от треков-«якорей»).

Оценки треков считаются офлайн `tools/build_track_vibes.py` в
`data/track_vibes.npz`:
  scores   — итоговая z-оценка (N, F), штраф для не прошедших гейт;
  evidence — лексическое свидетельство (N, F);
  parts    — [text_z, audio_z, sound_z, lex_net] для диагностики;
  facets   — id фасетов.

Строгие/предметные фасеты (Новый год, лето, дети, свадьба, осень, весна,
военная тема, фанфары) имеют лексический гейт: без смыслового свидетельства
трек не может попасть в топ (bge один часто путает «игрушки»/«детский хор»
из новогодних песен с детскими, «русский» в названии — с русской попсой).
Стилевые фасеты (клуб/техно, лаунж, русская попса, ретро, рок, рэп, шансон)
опираются на звук (вокал/энергия/танцевальность/темп), перенос MERT/CLAP и
мягкие приоры папок, а не только на текст.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NPZ_PATH = DATA / "track_vibes.npz"
META_PATH = DATA / "vibe_facets_meta.json"


def _p(pat: str, w: float = 1.0):
    return (pat, float(w))


def _spec(name: str, query: str, kws: tuple[str, ...], *,
          lex: list[tuple[str, float]] | None = None,
          lex_path: list[tuple[str, float]] | None = None,
          anti: list[tuple[str, float]] | None = None,
          gate: str | None = None, gate_min: float = 1.0,
          sgate: list[tuple[str, str, float]] | None = None,
          folder: list[tuple[str, float, str]] | None = None,
          sound: dict[str, float] | None = None,
          weights: dict[str, float] | None = None) -> dict:
    """Описание фасета.

    lex/anti: список (regex, вес) — учитывается факт совпадения паттерна;
    gate: None | "hard" (нужно lex_pos >= gate_min и net > 0.45) |
          "ru" (язык/кириллица) | "sound" (только звуковой гейт);
    sgate: список (признак sound card, оператор, порог) — звуковой гейт;
    folder: список (regex по пути, бонус, regex-исключение);
    sound: веса z-нормированных звуковых признаков;
    weights: веса text/audio/sound/lex (по умолчанию 0.5/0.3/0.2/0.35).
    """
    w = {"text": 0.50, "audio": 0.30, "sound": 0.20, "lex": 0.35}
    if weights:
        w.update(weights)
    return {
        "name": name, "query": query, "kws": tuple(kws),
        "lex": list(lex or []), "lex_path": list(lex_path or []),
        "anti": list(anti or []),
        "gate": gate, "gate_min": float(gate_min),
        "sgate": list(sgate or []),
        "folder": list(folder or []), "sound": dict(sound or {}),
        "weights": w,
    }


_WINTER = r"новогод|нов(?:ый|ого|ом|ому|ым)\s+год|с\s+новым\s+годом|" \
          r"рождеств|ёлк|елк|дед\s*мороз|снегур|снежинк|снег|снеж|" \
          r"январ|зимн|зим[аыуе]|зимой|вьюг|метел[ьи]|christmas|xmas|" \
          r"jingle|santa|happy\s+new\s+year|new\s+year"

SPECS: dict[str, dict] = {
    "winter_newyear": _spec(
        "зима и Новый год",
        "Новый год, новогодняя ночь, ёлка, Дед Мороз, Снегурочка, снежинки, "
        "мандарины, подарки, зимние каникулы, Рождество, Christmas, Happy New Year",
        ("новогод", "новый год", "рождеств", "зим", "снег", "снеж", "ёлк",
         "елк", "дед мороз", "снегур", "январ", "вьюг", "christmas", "xmas"),
        lex=[_p(_WINTER, 1.0), _p(r"подарк|мандарин", 0.35)],
        anti=[_p(r"день\s+рожден|с\s+дн[её]м\s+рожден|юбилей", 1.0)],
        gate="hard", gate_min=1.0,
        sound={"energy_index": 0.10, "vocal_index": 0.20, "major": 0.15},
    ),
    "summer_sea": _spec(
        "лето и море",
        "лето, море, пляж, солнце, отпуск, юг, тепло, каникулы, путешествие, "
        "яхта, парус, прибой, летняя любовь",
        ("лет", "лето", "летн", "мор", "пляж", "солнц", "отпуск", "каникул",
         "путешеств", "яхт", "парус", "прибой", "юг"),
        lex=[_p(r"лет[оауе]|летом|летн", 1.0), _p(r"мор[еяю]|морск", 0.9),
             _p(r"пляж", 1.0), _p(r"солнц", 0.8), _p(r"отпуск", 1.0),
             _p(r"каникул", 1.0), _p(r"путешеств", 0.8),
             _p(r"яхт|парус", 1.0), _p(r"прибой|волн[аы]", 0.7),
             _p(r"песок|песк|курорт|загар", 0.8), _p(r"жар[аыу]", 0.6),
             _p(r"(?<![а-я])юг(?:е|а)?(?![а-я])", 0.6)],
        anti=[_p(_WINTER, 1.0)],
        gate="hard", gate_min=1.0,
        sound={"major": 0.30, "dance_proxy": 0.25, "energy_index": 0.20,
               "vocal_index": 0.15},
    ),
    "kids": _spec(
        "детское",
        "детские песни для детей, детский сад, утренник, мультфильмы, "
        "зверята, игрушки, сказка, малыши, ребята, детский праздник",
        ("детск", "дети", "детей", "малыш", "мульт", "зверят", "утренник",
         "садик", "ребят"),
        lex=[_p(r"детск(?:ий|ая|ое|ие|ого|ом|ую|их)\s+"
                r"(?:сад|песн|праздник|утренник|сказк|мульт|хор|танец|игр)", 1.0),
             _p(r"для\s+детей|детский\s+сад", 1.0),
             _p(r"малыш|мультфильм|мультик|мульт", 0.9),
             _p(r"колобок|чебурашк|буратино|карлсон|винни", 1.0),
             _p(r"утренник|зверят|детские\s+песни|песенк[аи]\s+для", 1.0),
             _p(r"ребятам|ребята", 0.5)],
        anti=[_p(_WINTER, 1.0), _p(r"взросл|клуб|любов|расстав|постел|"
                                  r"секс|водк|вин[оа]|алкогол|курить|"
                                  r"день\s+рожден", 0.8)],
        gate="hard", gate_min=1.0,
        sound={"major": 0.30, "energy_index": 0.20, "dance_proxy": 0.15},
    ),
    "wedding": _spec(
        "свадьба",
        "свадьба, невеста, жених, свадебный вальс, семья, любовь навсегда, "
        "торжество, банкет, венчание",
        ("свадьб", "невест", "жених", "венчан", "бракосочет", "банкет"),
        lex=[_p(r"свадьб|свадеб", 1.0), _p(r"невест", 0.9),
             _p(r"жених", 0.9), _p(r"венчан|венчальн", 1.0),
             _p(r"бракосочет|банкет", 0.9)],
        anti=[_p(r"расставан|развод|измен[аы]", 0.9)],
        gate="hard", gate_min=1.0,
        sound={"major": 0.25, "vocal_index": 0.15},
    ),
    "military_patriotic": _spec(
        "военная и патриотическая",
        "военные песни, День Победы, 9 мая, Родина, солдаты, армия, марш, "
        "память, герои, ветераны",
        ("военн", "побед", "9 мая", "родин", "солдат", "арми", "марш",
         "патриот", "ветеран"),
        lex=[_p(r"9\s*мая|девятого\s+мая|день\s+победы", 1.2),
             _p(r"родин|отечеств|бессмертн", 1.0),
             _p(r"солдат|арми|армейск|военн|ветеран", 1.0),
             _p(r"побед|марш|памят|геро[йя]|патриот", 0.35)],
        gate="hard", gate_min=1.0,
        sound={"major": 0.30, "crest_db": 0.20, "energy_index": 0.15},
    ),
    "fanfare_theatre": _spec(
        "фанфары и заставки",
        "фанфары, торжественная заставка, выход, награждение, церемония, "
        "оркестр, театр, фанфары модерновые",
        ("фанфар", "заставк", "награжд", "оркестр", "театр", "церемон",
         "гимн", "торжеств"),
        lex=[_p(r"фанфар[аы]\s+модернов", 1.3), _p(r"фанфар", 0.9),
             _p(r"награжд|заставк|церемон", 0.8), _p(r"оркестр|увертюр", 0.7),
             _p(r"гимн|торжеств", 0.6),
             _p(r"fanfare|trophy|winner|victory|champion|anthem|ceremony|"
                r"stinger|brass|orchestra|pomp|majestic|triumph", 0.5)],
        gate="hard", gate_min=0.5,
        folder=[(r"фанфары\s+модерновые", 0.6, "")],
        sound={"energy_index": 0.25, "vocal_index": -0.55,
               "crest_db": 0.20, "major": 0.15},
    ),
    "autumn_rain": _spec(
        "осень и дождь",
        "осень, дождь, листопад, лужи, сентябрь, октябрь, грусть, "
        "дождливая погода, зонт",
        ("осен", "дожд", "листопад", "сентябр", "октябр", "ноябр", "луж"),
        lex=[_p(r"осен", 1.1), _p(r"дожд", 1.0), _p(r"листопад", 1.0),
             _p(r"сентябр|октябр|ноябр", 0.8), _p(r"луж|зонт|слякот", 0.9),
             _p(r"сыр(?:о|ая)|хмур", 0.4)],
        anti=[_p(_WINTER, 0.9)],
        gate="hard", gate_min=1.0,
        sound={"major": -0.30, "bpm_fit_105": 0.30, "vocal_index": 0.25,
               "energy_index": -0.15},
    ),
    "spring": _spec(
        "весна",
        "весна, цветы, капель, обновление, март, апрель, май, тепло, "
        "пробуждение, подснежники",
        ("весн", "цвет", "капел", "март", "апрел", "подснеж"),
        lex=[_p(r"весн", 1.1), _p(r"капел", 1.0), _p(r"подснеж", 1.0),
             _p(r"сирен|черем", 0.8), _p(r"цвет[ыов]|цветут|расцвет", 0.6),
             _p(r"(?<![а-я])март|апрел", 0.7)],
        anti=[_p(_WINTER, 1.3), _p(r"осен", 0.5)],
        gate="hard", gate_min=1.0,
        sound={"major": 0.35, "dance_proxy": 0.20, "energy_index": 0.15,
               "vocal_index": 0.15},
    ),
    "romance": _spec(
        "романтика",
        "романтика, любовь, нежность, свидание, признание в любви, объятия, "
        "поцелуи, вечер для двоих, влюблённость",
        ("романт", "любов", "нежн", "свидан", "поцелу", "объят", "влюб",
         "сердц"),
        lex=[_p(r"романт|любов|влюбл|нежн|поцелу|объят|свидан|сердц|любим",
                0.8), _p(r"тобой|рядом|навсегда|судьб", 0.35)],
        anti=[_p(r"расставан|разлук|потер|ненавиж|измен|одинок", 0.7)],
        sound={"vocal_index": 0.25, "bpm_fit_105": 0.35, "major": 0.15,
               "energy_index": -0.15},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.20, "lex": 0.40},
    ),
    "slow_dance": _spec(
        "медляк",
        "медляк, медленная лирическая песня, медленный танец, первая любовь, "
        "выпускной, нежность, банкет, последний звонок",
        ("медляк", "медленн", "slow", "лиричн"),
        lex=[_p(r"медляк|медленн|slow", 1.0), _p(r"лиричн", 0.5)],
        gate="sound", gate_min=1.0,
        sgate=[("vocal_index", ">=", 0.15), ("bpm", "<=", 128)],
        sound={"bpm_fit_100": 0.60, "vocal_index": 0.40,
               "energy_index": -0.25, "dance_proxy": 0.15, "crest_db": 0.15},
        weights={"text": 0.40, "audio": 0.30, "sound": 0.30, "lex": 0.25},
    ),
    "sadness": _spec(
        "грусть и расставание",
        "грусть, печаль, тоска, расставание, потеря, слёзы, боль, одиночество, "
        "разрыв отношений, драма",
        ("груст", "печаль", "тоск", "расставан", "потер", "слез", "слёз",
         "одинок", "разлук", "боль"),
        lex=[_p(r"груст|печал|тоск|расставан|разлук|потер|слёз|слез|"
                r"одинок|разбит|больно|прощай|не\s+верн|пустот|холодн|"
                r"ушедш|забыт|боль", 0.85),
             _p(r"дожд|осен|ноч|тишин", 0.3)],
        anti=[_p(r"весел|радост|танцуй|зажига|пляс|смех", 0.5)],
        sound={"major": -0.35, "bpm_fit_105": 0.40, "vocal_index": 0.30,
               "energy_index": -0.20, "crest_db": 0.20},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.20, "lex": 0.45},
    ),
    "joy_fun": _spec(
        "радость и веселье",
        "радость, веселье, позитив, смех, дружба, праздник, хорошее настроение, "
        "гулянка, счастье, выходной",
        ("весел", "радост", "позитив", "смех", "праздник", "гулян",
         "настроен", "счасть"),
        lex=[_p(r"весел|радост|смех|улыб|праздник|гулян|зажига|счасть|"
                r"хорошо|отрыв|друз|поздрав|день\s+рожден|новый\s+год", 0.8)],
        anti=[_p(r"груст|печал|тоск|расставан|одинок|слёз|слез", 0.35)],
        sound={"major": 0.35, "energy_index": 0.30, "dance_proxy": 0.30,
               "bpm_fit_125": 0.20},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.20, "lex": 0.35},
    ),
    "dance_party": _spec(
        "танцы и вечеринка",
        "танцы, вечеринка, дискотека, танцевальный хит, ритм, зажигательная "
        "музыка, танцпол, пляски, веселье",
        ("танц", "вечеринк", "дискотек", "диско", "танцпол", "зажига", "пляс"),
        lex=[_p(r"танц|танцпол|дискотек|диско|вечеринк|зажига|пляс|"
                r"party|dance", 0.8)],
        sound={"dance_proxy": 0.50, "pulse_clarity": 0.40,
               "energy_index": 0.50, "bpm_fit_125": 0.35,
               "vocal_index": 0.15, "major": 0.10},
        weights={"text": 0.35, "audio": 0.25, "sound": 0.45, "lex": 0.25},
    ),
    "birthday": _spec(
        "день рождения",
        "день рождения, юбилей, торт со свечами, подарки, поздравления, "
        "happy birthday, день варенья, праздничное застолье",
        ("день рожден", "днём рожден", "юбилей", "торт", "свеч", "birthday"),
        lex=[_p(r"день\s+рожден|с\s+дн[её]м\s+рожден|дн[её]м\s+рожден|"
                r"день\s+варень|happy\s+birthday|birthday|юбилей", 1.0),
             _p(r"торт|свеч|подарк|поздравл", 0.4)],
        gate="hard", gate_min=1.0,
        sound={"major": 0.25, "energy_index": 0.15},
    ),
    "adult_party": _spec(
        "взрослая вечеринка",
        "взрослая вечеринка, алкоголь, пьянка, клуб, флирт, измена, постель, "
        "разврат, сигареты, ночные загулы",
        ("алкогол", "пьян", "водк", "виски", "клуб", "постел", "измен",
         "сигарет", "разврат"),
        lex=[_p(r"водк|виски|коньяк|пиво|пьян|буха|похмел|алкогол|сигарет|"
                r"курить|табак|наркот|кокаин|травк|косяк|секс|постел|"
                r"измен|любовниц|разврат|стриптиз", 0.9),
             _p(r"шампанск|загул|тус|флирт|вечеринк|рейв", 0.4)],
        gate="hard", gate_min=0.8,
        sound={"vocal_index": 0.15, "energy_index": 0.15, "flux_mean": 0.1},
    ),
    "russian_pop": _spec(
        "русская попса",
        "русская попса, отечественная эстрада, русские популярные песни, "
        "поп-хиты, знакомые русские песни, танцевальная попса",
        ("русск", "попс", "эстрад", "отечествен", "наши"),
        gate="ru",
        folder=[(r"music/paty/", 0.22, r"paty\s+старое")],
        sound={"vocal_index": 0.45, "dance_proxy": 0.35,
               "energy_index": 0.25, "bpm_fit_120": 0.20, "major": 0.10,
               "flux_mean": 0.10},
        weights={"text": 0.45, "audio": 0.35, "sound": 0.20, "lex": 0.0},
    ),
    "retro": _spec(
        "ретро 90-х–2000-х",
        "ретро 90-х и 2000-х, ностальгия, старые хиты, евродэнс, дискотека "
        "90-х, попса нулевых, золотые хиты",
        ("ретро", "90", "2000", "нулев", "ностальг", "старые хит", "евродэнс"),
        # артисты/названия ищем только в пути (иначе «стрелки»/«демо» из
        # текста песен дают ложные срабатывания), общие слова — в тексте
        lex=[_p(r"ретро|90-?х|2000-?х|нулевых|золотые\s+хиты", 0.6)],
        lex_path=[_p(r"paty\s+старое", 1.2),
                  _p(r"technotronic|magic\s+affair|scooter|e-?type|maxx|"
                     r"2\s+unlimited|backstreet\s+boys|ice\s*m\.?c|imperio|"
                     r"mr\.?\s*president|la\s+bouche|klf|scatman|masterboy|"
                     r"2\s+brothers|culture\s+beat|dr\.?\s*alban|gala|"
                     r"modern\s+talking|bad\s+boys\s+blue|ace\s+of\s+base|"
                     r"vengaboys|brooklyn\s+bounce", 1.0),
                  _p(r"ruki[\s_-]*vverkh|ivanushk|blestyash|strelki|reflex|"
                     r"natali|propaganda|diskoteka[\s_-]*avariya|vasyuta|"
                     r"turbomoda|virus|gosti[\s_-]*iz[\s_-]*budushhego|"
                     r"karmeh|\blaskovyy[\s_-]*may|\bmirazh|tehnolog|"
                     r"duna|balagan|licejj|kraski|shou", 0.8)],
        sound={"energy_index": 0.35, "dance_proxy": 0.35,
               "pulse_clarity": 0.25, "bpm_fit_135": 0.25,
               "vocal_index": 0.10},
        weights={"text": 0.35, "audio": 0.35, "sound": 0.20, "lex": 0.50},
    ),
    "club_techno": _spec(
        "клуб и техно",
        "клубная электроника, техно, хаус, транс, рейв, мощный бас, "
        "инструментальный бит, танцпол, ночной клуб, EDM",
        ("клуб", "техно", "электрон", "хаус", "транс", "рейв", "edm",
         "club", "techno"),
        lex=[_p(r"armin|tiesto|atb|hardwell|afrojack|steve\s+aoki|"
                r"david\s+guetta|avicii|klaas|r3hab|mahmut\s+orhan|"
                r"mount\s+noize|ppk|перезагрузк|dj\s+polkovnik|bad\s+style|"
                r"lindsey\s+stirling|enigma|trance|techno|club\s+mix", 0.7)],
        folder=[(r"music/!prepaty/", 0.20, ""),
                (r"фанфары\s+модерновые", -2.0, "")],
        gate="sound", gate_min=1.0,
        sgate=[("vocal_index", "<", 0.24), ("energy_index", ">=", 0.50),
               ("bpm", ">=", 118), ("bpm", "<=", 148)],
        sound={"energy_index": 0.70, "vocal_index": -1.00,
               "low_share": 0.25, "pulse_clarity": 0.25,
               "dance_proxy": 0.25, "bpm_fit_132": 0.50, "flux_mean": 0.20},
        weights={"text": 0.28, "audio": 0.30, "sound": 0.48, "lex": 0.25},
    ),
    "rap_hiphop": _spec(
        "рэп и хип-хоп",
        "рэп, хип-хоп, речитатив, бит, баттл, улица, флоу, агрессивная подача, "
        "трэп",
        ("рэп", "хип-хоп", "хип хоп", "речитатив", "баттл", "трэп", "рэпер"),
        lex=[_p(r"рэп|хип-?хоп|речитатив|баттл|трэп|рэпер|флоу", 0.8)],
        gate="hard", gate_min=0.5,
        sound={"vocal_index": 0.30, "flux_mean": 0.30, "crest_db": 0.10,
               "dance_proxy": 0.15, "low_share": 0.15},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.15, "lex": 0.35},
    ),
    "rock": _spec(
        "рок",
        "рок, рок-н-ролл, гитара, панк, метал, драйв, рок-группа, мощный саунд, "
        "бунтарство",
        ("рок", "рок-н-ролл", "гитар", "панк", "метал", "rock"),
        lex=[_p(r"рок-?н-?ролл|рок-?групп|рокер|панк|металл|гитар", 0.4)],
        lex_path=[_p(r"nirvana|scorpions|evanescence|no[\s_-]*doubt|queen|"
                     r"sektor[\s_-]*gaza|korol[\s_-]*i[\s_-]*shut|zveri|"
                     r"kino|alisa|ddt|splin|nautilus|mumijj[\s_-]*troll|"
                     r"b-?2|linda|arija|kipelov|metallica|nickelback|"
                     r"linkin[\s_-]*park|three[\s_-]*days[\s_-]*grace", 1.0)],
        gate="hard", gate_min=0.8,
        sound={"energy_index": 0.45, "crest_db": 0.35, "flux_mean": 0.30,
               "pulse_clarity": -0.10, "vocal_index": 0.15,
               "bpm_fit_125": 0.15},
        weights={"text": 0.35, "audio": 0.30, "sound": 0.20, "lex": 0.45},
    ),
    "chanson": _spec(
        "шансон",
        "шансон, блатная песня, двор, лагерь, душа, мужская лирика, "
        "застольная, зона, воровская романтика",
        ("шансон", "блатн", "дворов", "застольн", "лагерн", "зона"),
        lex=[_p(r"шансон|блатн|воровск|застольн|лагер|колым|сидел|зона|"
                r"урка", 0.6)],
        lex_path=[_p(r"sektor[\s_-]*gaza|korol[\s_-]*i[\s_-]*shut|"
                     r"mikhail[\s_-]*krug|belyjj[\s_-]*orel|butyrka|"
                     r"mister[\s_-]*kredo|lyube|vysock", 1.0)],
        gate="hard", gate_min=1.0,
        sound={"vocal_index": 0.40, "crest_db": 0.25, "flux_mean": 0.10,
               "energy_index": -0.10, "dance_proxy": -0.15},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.10, "lex": 0.40},
    ),
    "lounge_background": _spec(
        "лаунж и фон",
        "лаунж, фон, ужин, кафе, ресторан, спокойная инструментальная музыка, "
        "расслабление, ненавязчивый фон, чилл-аут",
        ("лаунж", "фон", "ужин", "кафе", "ресторан", "расслаб", "спокойн",
         "чилл", "lounge"),
        lex=[_p(r"лаунж|lounge|chill|фон(?:овая|овая)?|ужин|кафе|ресторан|"
                r"расслаб", 0.8)],
        anti=[_p(r"brass|blast|horn|stadium|anthem|fanfare|champ|winner|"
                 r"swagger|boss|fight|action|power|sport|rock|metal|dubstep|"
                 r"dancefloor|club|party|trap|funk", 1.5),
              _p(r"techno|trance|electro|eurodance|remix|ppk|armin|atb|"
                 r"scooter|technotronic|magic\s+affair|bad[\s_-]*style|"
                 r"lindsey|stirling|dj_polkovnik|dj\s+polkovnik", 5.0)],
        folder=[(r"фанфары\s+модерновые", -1.0, "")],
        gate="sound", gate_min=1.0,
        sgate=[("vocal_index", "<", 0.20), ("energy_index", "<", 0.40),
               ("bpm", "<=", 130)],
        sound={"vocal_index": -1.00, "energy_index": -0.90,
               "flux_mean": -0.35, "dance_proxy": -0.15,
               "env_range": -0.30, "bpm_fit_110": 0.20, "crest_db": 0.15},
        weights={"text": 0.30, "audio": 0.28, "sound": 0.55, "lex": 0.35},
    ),
    "lyrical_soul": _spec(
        "лирика и душа",
        "лирика, душевные песни, искренность, размышления о жизни, судьба, "
        "глубина, проникновенные слова, память",
        ("лирик", "душевн", "искрен", "судьб", "глубин", "проникнов", "память"),
        lex=[_p(r"душа|душевн|судьб|память|помниш|жизн|смысл|искрен|"
                r"прости|прощай|вечн|ангел|небо|боль|слёз|слез|глубин", 0.8)],
        sound={"major": -0.25, "bpm_fit_105": 0.35, "vocal_index": 0.35,
               "energy_index": -0.15, "crest_db": 0.15},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.20, "lex": 0.35},
    ),
    "night_city": _spec(
        "ночь и город",
        "ночь, город, огни, дорога, неон, ночная поездка, ночной город, "
        "звёзды, такси, фонари",
        ("ноч", "город", "огн", "дорог", "неон", "такси", "фонар", "звёзд"),
        lex=[_p(r"ноч|город|огн|дорог|неон|такси|фонар|звёзд|звезд|лун[аы]|"
                r"проспект|улиц", 0.7)],
        sound={"major": -0.25, "bpm_fit_115": 0.20, "vocal_index": 0.20,
               "flux_mean": 0.10},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.15, "lex": 0.30},
    ),
    "friends_family": _spec(
        "друзья и семья",
        "друзья, дружба, семья, родные, дом, поддержка, вместе, близкие, "
        "тепло, забота",
        ("друз", "дружб", "семь", "родн", "дом", "поддержк", "вместе",
         "близк"),
        lex=[_p(r"друз|дружб|семь|семейн|родн|близк|поддержк|вместе|брат|"
                r"сестр|мам[аы]|пап[аы]|сын|доч|дом", 0.6)],
        sound={"vocal_index": 0.25, "major": 0.15, "bpm_fit_115": 0.15},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.10, "lex": 0.30},
    ),
    "drive_energy": _spec(
        "драйв и энергия",
        "энергия, драйв, спорт, движение, скорость, победа, уверенность, ритм, "
        "мотивация, бодрость",
        ("энерг", "драйв", "спорт", "движен", "скорост", "мотивац", "бодр",
         "заряд"),
        lex=[_p(r"энерг|драйв|спорт|движен|скорост|побед|мотивац|бодр|"
                r"вперёд|вперед|огонь|зажига|сильн|вызов|чемпион|побежда", 0.8)],
        sound={"energy_index": 0.60, "dance_proxy": 0.40,
               "pulse_clarity": 0.35, "bpm_fit_125": 0.30, "major": 0.10},
        weights={"text": 0.45, "audio": 0.30, "sound": 0.35, "lex": 0.30},
    ),
    "calm_nature": _spec(
        "покой и природа",
        "природа, лес, река, рассвет, тишина, покой, умиротворение, медитация, "
        "свежий воздух, озеро, горы",
        ("природ", "лес", "река", "рассвет", "тишин", "покой", "умиротвор",
         "медитац", "озер", "горы"),
        lex=[_p(r"природ|лес|речк|рек[аеу]|рассвет|закат|тишин|покой|"
                r"умиротвор|медитац|озер|горы|воздух|трава|листв|ручей|"
                r"водопад", 0.8)],
        sound={"energy_index": -0.55, "vocal_index": -0.55,
               "flux_mean": -0.30, "crest_db": 0.20, "bpm_fit_100": 0.15},
        weights={"text": 0.50, "audio": 0.30, "sound": 0.30, "lex": 0.40},
    ),
}

# совместимость со старым API: id -> (название, запрос, ключевые стемы)
FACETS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    fid: (sp["name"], sp["query"], sp["kws"]) for fid, sp in SPECS.items()
}
FACET_IDS = list(SPECS.keys())
_IDX = {fid: i for i, fid in enumerate(FACET_IDS)}

# какие фасеты усиливают шаблон (вес)
TEMPLATE_FACETS: dict[str, dict[str, float]] = {
    "new_year": {"winter_newyear": 1.0},
    "kids": {"kids": 1.0, "joy_fun": 0.25},
    "slow_close": {"romance": 0.8, "slow_dance": 1.0, "sadness": 0.3,
                   "lyrical_soul": 0.4},
    "lounge_fon": {"lounge_background": 1.0, "calm_nature": 0.25,
                   "lyrical_soul": 0.15},
    "lounge_final": {"lounge_background": 1.0, "calm_nature": 0.3},
    "club_peak": {"club_techno": 1.0, "drive_energy": 0.35},
    "club_night": {"club_techno": 0.8, "dance_party": 0.55, "night_city": 0.25},
    "russian_pop_disco": {"russian_pop": 0.25, "dance_party": 0.20, "retro": 1.20,
                          "joy_fun": 0.15},
    "hits2000": {"retro": 1.0, "russian_pop": 0.15, "dance_party": 0.10},
    "wedding_dance": {"wedding": 0.55, "romance": 0.5, "joy_fun": 0.6,
                      "dance_party": 0.5},
    "wedding_full": {"wedding": 0.55, "romance": 0.5, "joy_fun": 0.35,
                     "dance_party": 0.35, "slow_dance": 0.25},
    "corporate": {"russian_pop": 0.45, "joy_fun": 0.4, "dance_party": 0.35},
    "corporate_3": {"russian_pop": 0.45, "joy_fun": 0.35, "dance_party": 0.3},
    "base_prime": {"dance_party": 0.55, "joy_fun": 0.35, "russian_pop": 0.25},
    "build_up": {"dance_party": 0.55, "joy_fun": 0.35, "drive_energy": 0.3},
    "postparty_spad": {"lounge_background": 0.55, "lyrical_soul": 0.4,
                       "calm_nature": 0.25},
    "karaoke_evening": {"russian_pop": 0.65, "joy_fun": 0.45, "retro": 0.3,
                        "lyrical_soul": 0.2},
    "welcome_preparty": {"lounge_background": 0.45, "joy_fun": 0.3,
                         "dance_party": 0.2},
    "full_evening": {"russian_pop": 0.25, "dance_party": 0.25},
    # «детских» песен в библиотеке нет: честный светлый семейный фолбэк без
    # взрослой грусти/клуба/рэпа/шансона (реальные детские добавятся авто-библиотекой)
    "kids": {"joy_fun": 1.0, "russian_pop": 0.45, "dance_party": 0.35,
             "retro": 0.25, "sadness": -0.8, "club_techno": -0.6,
             "rock": -0.4, "rap_hiphop": -0.5, "chanson": -0.6,
             "night_city": -0.25, "lyrical_soul": -0.2},
}

# Якорные вайб-пулы шаблонов: какой вайб считается «своим» для шаблона.
# weights — веса фасетов (можно отрицательные), min_score — минимальная
# суммарная z-оценка, per_track/min_n — сколько треков максимум в пуле.
# Пулы не жёстко выкидывают всё остальное, если пул слишком мал (< n+2).
TEMPLATE_ANCHORS: dict[str, dict] = {
    "club_peak": {"weights": {"club_techno": 1.0, "drive_energy": 0.25},
                  "min_score": -0.6, "per_track": 4, "min_n": 24},
    "club_night": {"weights": {"club_techno": 0.55, "dance_party": 0.50,
                               "drive_energy": 0.25, "night_city": 0.20},
                   "min_score": -0.10, "per_track": 6, "min_n": 48},
    "lounge_fon": {"weights": {"lounge_background": 1.0, "calm_nature": 0.25,
                               "club_techno": -0.9, "dance_party": -0.4,
                               "drive_energy": -0.4},
                   "min_score": 0.25, "per_track": 5, "min_n": 28},
    "lounge_final": {"weights": {"lounge_background": 1.0, "calm_nature": 0.30,
                                 "club_techno": -0.9, "dance_party": -0.4,
                                 "drive_energy": -0.4},
                     "min_score": 0.25, "per_track": 5, "min_n": 28},
    "postparty_spad": {"weights": {"lounge_background": 0.45,
                                   "lyrical_soul": 0.35, "calm_nature": 0.2,
                                   "slow_dance": 0.2},
                       "min_score": 0.35, "per_track": 6, "min_n": 48},
    "russian_pop_disco": {"weights": {"russian_pop": 0.30, "dance_party": 0.25,
                                      "retro": 1.35, "joy_fun": 0.10,
                                      "winter_newyear": -0.80,
                                      "birthday": -0.50,
                                      "club_techno": -0.25, "chanson": -0.40,
                                      "rap_hiphop": -0.40, "rock": -0.30},
                          "require": ["russian_pop"],
                          "ban_evidence": {"winter_newyear": 0.5, "birthday": 0.5},
                          "min_score": 0.55, "per_track": 6, "min_n": 48},
    "hits2000": {"weights": {"retro": 1.0, "russian_pop": 0.15,
                             "winter_newyear": -0.40},
                 "ban_evidence": {"winter_newyear": 0.5},
                 "min_score": 1.40, "per_track": 5, "min_n": 32},
    "slow_close": {"weights": {"slow_dance": 0.55, "romance": 0.35,
                               "sadness": 0.25, "lyrical_soul": 0.20},
                   "min_score": 0.35, "per_track": 5, "min_n": 48},
    "wedding_dance": {"weights": {"wedding": 0.5, "romance": 0.35,
                                  "joy_fun": 0.45, "dance_party": 0.35},
                      "min_score": 0.45, "per_track": 6, "min_n": 48},
    "wedding_full": {"weights": {"wedding": 0.45, "romance": 0.35,
                                 "joy_fun": 0.40, "dance_party": 0.30,
                                 "slow_dance": 0.20, "lounge_background": 0.2},
                     "min_score": 0.40, "per_track": 7, "min_n": 56},
    "corporate": {"weights": {"russian_pop": 0.45, "joy_fun": 0.35,
                              "dance_party": 0.35, "retro": 0.2},
                  "min_score": 0.45, "per_track": 6, "min_n": 54},
    "corporate_3": {"weights": {"russian_pop": 0.45, "joy_fun": 0.32,
                                "dance_party": 0.32, "retro": 0.2,
                                "lounge_background": 0.15},
                    "min_score": 0.40, "per_track": 7, "min_n": 60},
    "base_prime": {"weights": {"dance_party": 0.45, "joy_fun": 0.30,
                               "russian_pop": 0.25, "drive_energy": 0.25},
                   "min_score": 0.45, "per_track": 6, "min_n": 60},
    "build_up": {"weights": {"dance_party": 0.42, "joy_fun": 0.28,
                             "drive_energy": 0.28, "russian_pop": 0.20},
                 "min_score": 0.40, "per_track": 6, "min_n": 60},
    "karaoke_evening": {"weights": {"russian_pop": 0.45, "joy_fun": 0.30,
                                    "retro": 0.25, "lyrical_soul": 0.15},
                        "min_score": 0.45, "per_track": 6, "min_n": 54},
    "welcome_preparty": {"weights": {"lounge_background": 0.35,
                                     "joy_fun": 0.25, "dance_party": 0.20,
                                     "russian_pop": 0.15},
                         "min_score": 0.35, "per_track": 5, "min_n": 50},
    "kids": {"weights": {"joy_fun": 1.0, "russian_pop": 0.80,
                         "dance_party": 0.40, "retro": 0.20,
                         "winter_newyear": -1.30, "birthday": -0.80,
                         "adult_party": -1.20, "sadness": -1.0,
                         "club_techno": -1.0, "rock": -0.6,
                         "rap_hiphop": -0.5, "chanson": -0.7,
                         "night_city": -0.3, "romance": -0.35,
                         "lyrical_soul": -0.25, "military_patriotic": -0.5},
             "ban_evidence": {"winter_newyear": 0.5, "birthday": 0.5,
                              "adult_party": 0.5},
             "min_score": 1.0, "per_track": 5, "min_n": 36},
}

_CACHE: dict = {"mtime": None, "data": None}


def norm_key(x) -> str:
    p = x.get("path") if isinstance(x, dict) else x
    return str(p or "").replace("\\", "/").lower()


def load_vibes() -> dict | None:
    try:
        mt = NPZ_PATH.stat().st_mtime if NPZ_PATH.exists() else None
    except OSError:
        mt = None
    if mt is None:
        return None
    if _CACHE.get("data") is not None and _CACHE.get("mtime") == mt:
        return _CACHE["data"]
    try:
        z = np.load(str(NPZ_PATH), allow_pickle=False)
        keys = [norm_key(k) for k in z["keys"]]
        scores = np.asarray(z["scores"], np.float32)
        facet_ids = ([str(x) for x in z["facets"]] if "facets" in z.files
                     else FACET_IDS)
        facet_emb = (np.asarray(z["facet_emb"], np.float32)
                     if "facet_emb" in z.files else None)
        evidence = (np.asarray(z["evidence"], np.float32)
                    if "evidence" in z.files else None)
        data = {
            "keys": keys, "pos": {k: i for i, k in enumerate(keys)},
            "scores": scores, "facets": facet_ids,
            "fidx": {f: i for i, f in enumerate(facet_ids)},
            "facet_emb": facet_emb, "evidence": evidence,
        }
        _CACHE["data"] = data
        _CACHE["mtime"] = mt
        return data
    except Exception:  # noqa: BLE001
        return None


def track_vibes(row, top: int = 3) -> list[dict]:
    """Топ-вайбы трека: [{"id","name","score"}]."""
    d = load_vibes()
    if not d:
        return []
    k = norm_key(row)
    i = d["pos"].get(k)
    if i is None:
        return []
    sc = d["scores"][i]
    order = np.argsort(-sc)
    out = []
    for j in order:
        fid = d["facets"][int(j)]
        info = FACETS.get(fid)
        if not info:
            continue
        val = float(sc[int(j)])
        if val < 0.6:
            break
        out.append({"id": fid, "name": info[0], "score": round(val, 3)})
        if len(out) >= int(top):
            break
    return out


def vibe_names(row, top: int = 2) -> list[str]:
    return [v["name"] for v in track_vibes(row, top=top)
            if float(v.get("score") or 0.0) >= 0.7]


def _kw_regex(kw: str) -> re.Pattern:
    return re.compile(r"(?<![а-яёa-z])" + re.escape(kw), flags=re.U)


_KW_RE = {fid: [(kw, _kw_regex(kw)) for kw in sp["kws"]]
          for fid, sp in SPECS.items()}


def _negation_ranges(q: str) -> list[tuple[int, int]]:
    """Диапазоны текста после «без / не ставь / убери …» до знака препинания."""
    rx = re.compile(
        r"(?:^|[,\s;])(?:без|не\s+(?:надо|нужно|хочу|хотим|хотите|ставь|"
        r"включай|люблю|любим|играй|играть|ставьте|включайте)|"
        r"убери(?:те)?|исключи(?:те)?|кроме)\s+", flags=re.U)
    out: list[tuple[int, int]] = []
    for m in rx.finditer(q):
        start = m.end()
        m_end = re.search(r"[.!?;]", q[start:])
        end = start + m_end.start() if m_end else len(q)
        out.append((start, end))
    return out


def _facet_hits(q: str, negated: bool = False) -> dict[str, float]:
    ranges = _negation_ranges(q)
    hits: dict[str, float] = {}
    for fid, _sp in SPECS.items():
        n = 0
        for kw, rx in _KW_RE[fid]:
            found_pos = False
            for m in rx.finditer(q):
                inside = any(a <= m.start() < b for a, b in ranges)
                if inside == negated:
                    found_pos = True
                    break
            if found_pos:
                n += 1
                if kw in ("романт", "любов", "лет", "лето", "летн", "новогод", "зим",
                          "груст", "тоск", "расставан", "клуб", "техно",
                          "танц", "вечеринк", "детск", "свадьб", "шансон",
                          "рэп", "рок", "ретро", "лаунж", "дожд", "осен"):
                    n += 1
        if n:
            hits[fid] = round(min(1.0, 0.55 + 0.15 * n), 3)
    return hits


def match_negated_facets(text: str) -> dict[str, float]:
    """Фасеты, которые пользователь просит исключить («без шансона» и т.п.)."""
    q = str(text or "").lower().strip()
    if not q:
        return {}
    return _facet_hits(q, negated=True)


def match_query_facets(text: str, top: int = 3) -> list[tuple[str, float]]:
    """Сопоставить свободный запрос с вайб-фасетами (стемы + bge-fallback)."""
    q = str(text or "").lower().strip()
    if not q:
        return []
    hits = _facet_hits(q, negated=False)
    # если стемов не хватило — сравниваем с описаниями фасетов через bge
    if not hits and not _negation_ranges(q):
        d = load_vibes()
        if d is not None and d.get("facet_emb") is not None:
            try:
                from .vibe import _BGE

                if _BGE is not None:
                    qv = _BGE.encode([q])[0]
                    embs = d["facet_emb"]
                    sims = (embs @ qv) / np.maximum(
                        1e-9, np.linalg.norm(embs, axis=1) * np.linalg.norm(qv))
                    order = np.argsort(-sims)
                    for j in order[:2]:
                        if float(sims[int(j)]) >= 0.48:
                            hits[d["facets"][int(j)]] = float(sims[int(j)])
            except Exception:  # noqa: BLE001
                pass
    items = sorted(hits.items(), key=lambda kv: -kv[1])
    return items[:int(top)]


def template_pool(template_key: str, rows: list[dict],
                  n_tracks: int = 10) -> set[str] | None:
    """Вернуть набор ключей «якорного» вайб-пула шаблона (или None).

    Трек в пуле, если его суммарная оценка по фасетам шаблона >= min_score;
    пул ограничен per_track*n + min_n. Если валидных меньше n+2, возвращаем
    None (не ограничиваем — честный fallback по бонусам/ролям).
    """
    spec = TEMPLATE_ANCHORS.get(str(template_key or ""))
    if not spec or not rows:
        return None
    d = load_vibes()
    if not d:
        return None
    weights = {f: float(w) for f, w in (spec.get("weights") or {}).items()
               if f in d["fidx"] and w}
    if not weights:
        return None
    sc = d["scores"]
    require = [f for f in (spec.get("require") or []) if f in d["fidx"]]
    ev = d.get("evidence")
    ban = [(d["fidx"][f], float(thr)) for f, thr in
           (spec.get("ban_evidence") or {}).items()
           if f in d["fidx"] and ev is not None]
    scored: list[tuple[float, str]] = []
    for r in rows:
        k = norm_key(r)
        i = d["pos"].get(k)
        if i is None:
            continue
        if any(float(sc[i, d["fidx"][f]]) <= -1.0 for f in require):
            continue
        if any(float(ev[i, fi]) >= thr for fi, thr in ban):
            continue
        val = 0.0
        for f, w in weights.items():
            s = float(sc[i, d["fidx"][f]])
            # отрицательные веса только штрафуют «чужой» вайб, но не дают
            # искусственного бонуса трекам, не прошедшим гейт фасета
            val += w * s if w > 0 else w * max(0.0, s)
        scored.append((val, k))
    if not scored:
        return None
    min_score = float(spec.get("min_score", 0.0))
    cap = max(int(spec.get("min_n", 48)),
              int(n_tracks) * int(spec.get("per_track", 5)))
    good = [(v, k) for v, k in scored if v >= min_score]
    good.sort(key=lambda x: (-x[0], x[1]))
    good = good[:cap]
    if len(good) < max(4, min(int(n_tracks) + 2, 8)):
        return None
    return {k for _, k in good}


def facet_bonus_map(template_key: str, text: str = "",
                    extra_query: str = "", rows: list[dict] | None = None
                    ) -> dict[str, float]:
    """Бонусы трекам по вайб-фасетам шаблона и свободного запроса."""
    if not rows:
        return {}
    d = load_vibes()
    if not d:
        return {}
    raw_w: dict[str, float] = {}
    anch = TEMPLATE_ANCHORS.get(str(template_key or ""))
    if anch:
        raw_w = dict(anch.get("weights") or {})
        require = [f for f in (anch.get("require") or []) if f in d["fidx"]]
    else:
        raw_w = dict(TEMPLATE_FACETS.get(str(template_key or "")) or {})
        require = []
    weights: dict[str, float] = {}
    for fid, w in raw_w.items():
        if fid in d["fidx"] and w:
            weights[fid] = 0.75 * float(w)
    tpl_fids = set(weights)
    q = " ".join(x for x in (extra_query, text) if str(x or "").strip())
    if q:
        for fid, w in match_query_facets(q, top=3):
            if fid in d["fidx"]:
                # фасет уже есть в шаблоне — лишь слегка усиливаем его запросом,
                # чтобы описание не перебивало и не насыщало шкалу
                ww = (0.25 if fid in tpl_fids else 0.90) * float(w)
                weights[fid] = weights.get(fid, 0.0) + ww
        for fid, w in match_negated_facets(q).items():
            if fid in d["fidx"]:
                # «без шансона / без рэпа / без медляков» — штрафуем фасет
                weights[fid] = weights.get(fid, 0.0) - 1.15 * float(w)
    if not weights:
        return {}
    sc = d["scores"]
    req_idx = [d["fidx"][f] for f in require]
    out: dict[str, float] = {}
    for r in rows:
        k = norm_key(r)
        i = d["pos"].get(k)
        if i is None:
            continue
        if req_idx and any(float(sc[i, fi]) <= -1.0 for fi in req_idx):
            continue
        s = 0.0
        for fid, w in weights.items():
            v = float(sc[i, d["fidx"][fid]])
            s += w * v if w > 0 else w * max(0.0, v)
        if s:
            out[k] = round(max(-2.4, min(2.4, 0.60 * s)), 4)
    return out
