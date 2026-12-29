# DJ Tool Policy / Transition World Model

Это рабочая формулировка архитектуры. Она фиксирует:
- что именно предсказывает модель;
- каким контекстом она пользуется;
- какие инструменты ей доступны;
- как обучать без ручной разметки;
- что уже есть в проекте и чего не хватает.

---

## 1. Цель

Не генератор аудио, а **диджей-политика управления инструментами**.

Модель:
1. понимает музыкальный контекст сета;
2. выбирает следующий трек;
3. выбирает точку выхода A и точку входа B;
4. выбирает макро-переход;
5. раскладывает его в последовательность действий инструментами;
6. отдаёт действия в DSP-рендерер;
7. оценивает результат дискриминатором и world model;
8. при необходимости перепланирует.

Звук всегда рендерит фиксированный DSP + стемы. Генеративной является только **политика действий**, не аудио.

---

## 2. Иерархия

```
Уровень 0. Состояние сета
  последние 16–32 трека, энергия, тональность, вокал, время, зал
        ↓
Уровень 1. Set planner
  какой трек B, грубая зона перехода, вход B
        ↓
Уровень 2. Transition planner
  макро-действия: бас-своп, фильтр, эхо, луп, стемы, сэмплер
        ↓
Уровень 3. Control policy
  кривые фейдеров/EQ/фильтра/FX на такт/бит
        ↓
Уровень 4. Renderer
  дифференцируемый микшер для обучения
  и реальный DSP `live.py` для приложения
        ↓
Уровень 5. Critic
  discriminator + world model + seamlessness
        ↓
Уровень 6. Planner
  beam search / MPC по макро-действиям
```

Иерархия обязательна: один плоский policy на сэмплах не сойдётся.

---

## 3. Контекст

Контекст должен быть большим, но сжатым. Не сырой аудиоряд на 3 трека.

### 3.1. Долгий контекст сета

- последние **16–32 трека**;
- **60 минут** сета;
- один токен на **4 такта** (фраза) → ~60–120 токенов;
- на трек: BPM, key/Camelot, энергия, вокал, жанр, секции, длительность;
- глобальная энергетическая дуга: разогрев → пик → спад;
- история переходов: какие макро-рецепты уже были, чтобы не повторяться.

### 3.2. Контекст текущего трека

- 16–32 MERT/CLAP-окна по 10 с;
- секции: intro / buildup / drop / breakdown / outro;
- вокал по времени;
- бас/середина/верх по времени;
- cue points, `mix_in`, `mix_out`, `drop_at`;
- стемы: vocals / drums / bass / other.

### 3.3. Локальный контекст

- 10–30 секунд вокруг плейхеда;
- отдельно 2–4 секунды в 44.1 кГц для фазы/бита;
- текущие значения всех ручек;
- состояние дек, кроссфейдера, лупов, FX.

### 3.4. Память и retrieval

- сжатое recurrent-состояние сета;
- retrieval похожих реальных переходов из Raveform по эмбеддингу A/B;
- retrieval понравившихся пользователю переходов.

### 3.5. Бюджет

Ориентир: **512–1024 токена** на решение.
- 60–120 — история сета;
- 64–128 — текущий A;
- 64–128 — кандидат B;
- 32–64 — локальное аудио;
- 32–64 — состояние ручек;
- остальное — retrieval и служебное.

---

## 4. Инструменты

Модель не «знает эффекты по названиям». Она знает **параметры инструментов**.

### 4.1. Транспорт деки

| Инструмент | Параметры |
|---|---|
| play / pause | target A/B |
| cue | позиция |
| sync | BPM/фаза |
| rate | -50%…+50% |
| keylock | on/off |
| key shift | -12…+12 полутонов |
| reverse | on/off |
| scratch | скорость, длина |
| backspin | длина, кривая |
| tape stop | длина, кривая |

### 4.2. Микшер

| Инструмент | Параметры |
|---|---|
| crossfader | 0…1, кривая |
| channel fader | 0…1 |
| trim / gain | -24…+12 dB |
| master | 0…1 |
| cue mix | 0…1 |
| crossfader curve | sharp / linear / smooth |

### 4.3. EQ и фильтры

| Инструмент | Параметры |
|---|---|
| low / mid / high | -24…+12 dB, kill |
| isolator | 3 полосы |
| LPF | 20 Гц…20 кГц, resonance |
| HPF | 20 Гц…20 кГц, resonance |
| comb filter | частота, feedback |
| formant filter | гласная, morph |

### 4.4. FX

Базовые:
- echo / delay: time, feedback, mix, ping-pong;
- reverb: size, decay, mix;
- flanger / phaser / chorus: rate, depth, feedback;
- beat repeat / roll: length, grid, chance;
- gate / stutter / slicer: rate, pattern;
- crush / bitcrush: bits, rate;
- tremolo / auto-pan: rate, depth;
- ring mod: frequency, mix;
- distortion / saturation: drive, tone;
- sidechain: depth, rate;
- tape stop / backspin: length, curve;
- reverb freeze / delay freeze.

Экзотика:
- resonator;
- frequency shifter;
- pitch shifter;
- granular freeze;
- vocoder;
- harmonizer;
- loop slicer;
- scratch emulation;
- 3D pan / spatial.

Модель может выбирать любой инструмент, но рендерер ограничивает физику и качество.

### 4.5. Лупы

| Инструмент | Параметры |
|---|---|
| loop in / out | позиция, длина |
| loop half / double | — |
| roll | 1/1…1/32 |
| slip loop | on/off |
| loop + cut | длина, кривая |

### 4.6. Стемы

| Инструмент | Параметры |
|---|---|
| vocal gain | 0…1 |
| drum gain | 0…1 |
| bass gain | 0…1 |
| other gain | 0…1 |
| vocal swap | A→B |
| bass swap | A→B |
| drum loop | A/B |
| acapella over | A/B |
| stem solo / mute | маска |

### 4.7. Сэмплер

| Инструмент | Параметры |
|---|---|
| one-shot | слот, gain, pan |
| loop | слот, длина |
| acapella | слот |
| FX hit | слот |
| riser / downlifter | слот |

### 4.8. Макро-действия

| Макро | Смысл |
|---|---|
| `bass_swap` | увести бас A, ввести бас B |
| `filter_out` | LPF/HPF на A за N тактов |
| `echo_out` | эхо на A, затем пауза |
| `loop_cut` | луп A и резкая рубка |
| `start_at_drop` | B входит с дропа |
| `vocal_over` | акапелла B поверх A |
| `drum_loop` | drum-луп A, затем B |
| `double_drop` | оба дропа вместе |
| `backspin` | бэкспин A |
| `tape_stop` | остановка A |
| `filter_in` | B входит через фильтр |
| `stem_swap` | своп вокала/баса |
| `build_up` | райзер + фильтр + снятие |
| `breakdown_blend` | длинный бленд в брейкдауне |

---

## 5. Действие и последовательность

Одно действие:

```json
{
  "at_bar": 64.0,
  "tool": "filter_a",
  "target": "A",
  "params": {"cutoff": 0.35, "resonance": 0.2},
  "duration_bars": 4,
  "curve": "exponential",
  "quantize": "1/4"
}
```

Макро-действие разворачивается в набор таких действий рендерером.

Ограничения:
- нельзя одновременно `cut` и длинный фейд;
- `bass_swap` требует стемы;
- `echo_out` требует свободный FX-слот;
- `loop` не длиннее 4 тактов;
- параметры в физических диапазонах;
- действия квантуются по сетке.

---

## 6. Рендерер

Два рендерера:

1. **Differentiable mixer (PyTorch)** — для обучения.
   - фейдеры, EQ, фильтр, эхо, луп, стемы;
   - градиенты от аудио-критика к параметрам действий;
   - упрощённая, но физически похожая модель.

2. **Real DSP (`live.py`)** — для приложения.
   - тот же action schema;
   - sample-accurate;
   - keylock, лимитер, реальные устройства.

Разрыв между ними калибруется на реальных переходах и контролируется аудитом.

---

## 7. Модели

### 7.1. Context Encoder
MERT/CLAP + bar features + track embeddings → токены.

### 7.2. Set Planner
Выбирает B, зону перехода, вход. Дискретные головы + beam search.

### 7.3. Transition Policy
Выбирает макро-действия и параметры. Авторегрессия по макро-токенам.

### 7.4. Control Policy
Раскладывает макро в кривые на такт/бит. MLP/transformer с головой параметров.

### 7.5. World Model
Предсказывает через 1–4 такта:
- эмбеддинг,
- энергию,
- вокал,
- бас,
- фазовую ошибку,
- вероятность клиппинга/провала.

### 7.6. Discriminator
Real vs rendered. Оценивает реалистичность и музыкальность.

### 7.7. Planner
Beam search / MPC по макро-действиям:
- discriminatorscore,
- world model score,
- energy arc,
- key/BPM,
- tail B,
- novelty/diversity.

---

## 8. Обучение без ручной разметки

### 8.1. Symbolic
31 751 переход Raveform → точка, вход, overlap, BPM.
Уже используется как prior.

### 8.2. Audio pairs
A/B MERT-окна + point/entry. Позитивы — реальные переходы, негативы — shuffled B, сдвиг точки, другой вход.

### 8.3. Mix audio
Реальные миксы — positives; случайные/сдвинутые окна — negatives. Transition detector.

### 8.4. Inverse actions
Если есть стемы A/B и микс:
- выровнять;
- подобрать кривые фейдеров/EQ/фильтра, которые reconstructят микс;
- получить слабые action-метки.

### 8.5. Adversarial
Policy генерирует действия → differentiable mixer → discriminator.
Генеративен только policy.

### 8.6. World model
Self-supervised предсказание следующего состояния по действиям.

### 8.7. Offline RL
Только после imitation/adversarial. Reward = discriminator + seamlessness + diversity.

---

## 9. Что уже есть и чего не хватает

Есть:
- 31 751 символический переход;
- 112 аудиопереходов из 6 сетов;
- 600 негативных окон;
- 191 MERT-окно;
- 166 исходных треков качаются;
- prior точки, AUC 0.643 / blend 0.855;
- каркас `transitionmodel.py`.

Не хватает:
- 1000+ аудиопереходов с A/B;
- стемы;
- action trajectories;
- differentiable mixer;
- discriminator;
- 100+ чистых пар для первого pair model.

Вывод: **данных хватает на prior/planner, но не на полную tool policy**.

---

## 10. Метрики

- real-vs-fake AUC;
- point error (сек/такты);
- entry error;
- overlap error;
- seamlessness: dip, click, phase, vocal clash, key clash, tail;
- diversity: уникальные макро, spread эмбеддингов, repeat rate;
- planner: energy arc error, dead air, trainwreck;
- human A/B.

---

## 11. Дорожная карта

1. Action schema + differentiable mixer + stems.
2. 1000+ аудиопереходов (downloads + Raveform).
3. Pair model A→B.
4. Inverse actions из стемов.
5. Transition policy (imitation + adversarial).
6. World model + planner.
7. Интеграция в `live.py` через action interpreter.

## 11a. Реализованный мост (v0.19)

- `autodj/anchor_align.py` — Anchor Alignment: совместный выбор
  `(point A, start_b, bars)`; явная стоимость по вокалу, басу, энергии,
  ключу/BPM и фразе на `vocals.npz`/`bands.npz`. Нейросетевой критик
  в контуре решения не участвует.
- `autodj/archetypes.py` — 4 параметрических архетипа:
  `smooth_bass_swap`, `filter_blend`, `vocal_safe_short`, `echo_drop_cut`.
- `autodj/desktop/engine.py` — `schedule_channel`: независимые gain-кривые
  дек; EQ-рампы уже были. `schedule_start` сбрасывает channel/EQ/filter.
- `autodj/live.py` — `schedule_anchor_transition`: B входит с прибранным
  низом, A уходит, bass swap двусторонний; исполняются кривые, а не флаги.
- AUTO в `desktop/ui.py` и offline `live_set.py` используют anchor-стык;
  старый `schedule_transition` оставлен как fallback.
- `autodj/planner.py` — восстановлен оригинальный API приложения
  (`key_score`, `transition_point`, `plan_set`, `plan_chain`).
  ML-планировщик переименован в `autodj/transition_policy.py`, чтобы не
  затенять модуль приложения.
- ML используется там, где он работает: set-ranker (recall@5 0.49),
  pair-stem (hard AUC 0.689), recipe ranker. Control policy и critic
  остановлены до появления 500+ реальных переходов.
- Оценка на 20 парах библиотеки: старый вход давал vocal-risk **0.45**
  (данных нет/край), anchor — **0.0157**; anchor лучше по cost в **100%**
  пар. Демо: `data/anchor_demo.flac` (2 трека, 5.25 мин).
- `tools/build_library_index.py` — 503 трека библиотеки (BPM, key,
  energy, vocal, MERT). Set-ranker перенесён на библиотеку: anchor-cost
  **−0.353** против **−0.262** у эвристики, лучше в **70%** пар,
  vocal 0.011 vs 0.034. В `plan_set/_pick` добавлен жёсткий фильтр
  Camelot ≤2, поэтому ключи не прыгают.
- `rf_prior` в кандидатах снижен с 0.15 до 0.05: для попсы/мероприятий
  трансовый приор больше не доминирует.
- A/B-демо: `data/old_demo.flac` (старый путь) и `data/anchor_demo.flac`
  (anchor) на одной паре.
- После фидбека «лучше, но скучнее»: добавлен музыкальный приор длины
  (2 такта только при vocal ≥0.15), 4–8 тактов стали основным выбором;
  архетипы теперь 11 smooth / 8 filter / 1 vocal на 20 парах; добавлен
  `avoid` — один и тот же архетип не повторяется подряд.
  Новое демо: `data/anchor_demo_v2.flac` (`anchor_smooth_bass_swap`).

---

## 12. Связь с репозиторием

- `autodj/dj_tools.py` — action schema и реестр инструментов.
- `autodj/raveform.py` — реальные переходы.
- `autodj/transitionmodel.py` — audio world model baseline.
- `raveform_prior.json` — prior точки.
- `live.py` — реальный DSP.
- `candidates.py` — планировщик кандидатов.
- `tools/download_tracks.py` — автоматическая загрузка.
- `tools/build_pair_windows.py` — пары A/B.
- `tools/build_negatives.py` — negatives.
- `tools/train_detector.py` — detector.
