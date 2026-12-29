# ML: данные и модели без ручной разметки

Цель — не генератор аудио, а **transition world model + DJ tool policy**:
модель понимает сет, выбирает трек, точку, вход и действия, а звук рендерит
DSP/стемы.

## 1. Символические данные

### Raveform

Открытый датасет: 4 911 сетов, 63 232 кандидата на стык.
После фильтра overlap/порядка:

- **31 751 реальный переход** из **4 758 сетов**;
- `data/raveform_transitions.jsonl`;
- поля: A/B, `mix_time`, `a_out_mix`, `overlap`, `bars`,
  `a_pos_at_b`, `b_in_pos`, `a_frac_at_b`, `b_frac_in`, BPM, жанр.

```powershell
python -m autodj.raveform --src data/raveform_extract/raveform `
  --out data/raveform_transitions.jsonl --stats
```

Статистика живых диджеев:

- медиана overlap: **32.1 с / ~17.5 такта**;
- A уходит на **74.5%** трека (p90 90%);
- B входит на **9.5%** (p90 29%);
- медианный BPM — **127**.

### Prior точки

`raveform_prior.json` — распределение `a_frac_at_b`.
На 359 группах сравнения (830 пар):

- prior: **AUC 0.643**;
- текущий `model_score`: 0.828;
- смесь 75/25: **0.855**.

Prior добавлен в `candidates.py` (~15% ранжирования) и копируется в exe.

## 2. Аудио-датасет

### Манифест

```powershell
python tools/select_transitions.py --n 1000 --per-mix 6
```

Результат: `data/audio_manifest.jsonl` — **1000 переходов, 565 миксов,
1847 уникальных треков**.

### Загрузка исходных треков

```powershell
python tools/download_tracks.py --manifest data/audio_manifest.jsonl `
  --workers 2 --limit 300
```

Скачанное пропускается, ошибки — `data/tracks/_failed.jsonl`.

### Стемы

```powershell
python tools/build_stems.py --limit 200
```

Demucs из `robot/.venv`, 4 стема:

`data/stems/htdemucs/<track_id>/{vocals,drums,bass,other}.flac`

FLAC 24 кГц mono — примерно **30 МБ/трек** вместо 250 МБ WAV.

### Пары A/B

```powershell
python tools/build_pair_windows.py
```

`data/pair_windows.npz` — 3 MERT-окна A + 3 окна B на реальный переход.

### Негативы

```powershell
python tools/build_negatives.py --per-mix 100
```

`data/negative_windows.npz` — случайные 6-окна из тех же миксов.

## 3. Траектории действий

### Черновая инверсия

```powershell
python tools/infer_actions.py
```

Для каждого перехода:

- микс и A/B выравниваются по времени и темпу;
- STFT по кадрам;
- `mix ≈ gA*A + gB*B` по полосам low/mid/high;
- получаются кривые канальных фейдеров и EQ;
- макро: `bass_swap`, `filter_out`, `filter_in`, `cut`, `blend`.

Результат: `data/action_trajectories.jsonl`.

Первый прогон: **17 переходов**, после докачки миксов — **80 траекторий
из 26 миксов** (8–272 действия).

### Уточнение weak-меток

```powershell
python tools/refine_actions.py --limit 17 --iters 120
```

Берёт черновые действия, `SpectralMixer` и оптимизирует кривые под реальный
микс (multi-resolution STFT). Первый пример: loss **5.82 → 2.17**,
confidence **0.63**.

```
weak actions → SpectralMixer → сравнение с миксом → градиенты
             → уточнённые actions + confidence
```

## 4. Модели

- `autodj/transitionmodel.py` — baseline pre→post (ridge/retrieval).
  На 191 переходе линейная модель хуже identity; нужен contrastive encoder
  и больше данных.
- `tools/train_detector.py` — real transition vs random window.
  AUC **0.575** — слабо, нужны лучшие признаки/данные.
- `tools/train_pair_model.py` — первая A→B модель.
  Random-negative AUC **0.718–0.746**, но на **hard negatives** (похожий BPM/жанр)
  AUC падает до ~**0.50**. Это значит: модель пока ловит жанр/BPM, а не
  музыкальную совместимость. В приложение не интегрируем.
- `tools/build_stem_features.py` — 10-сек окна vocals/drums/bass/other
  вокруг точки A и входа B.
- `tools/train_pair_stem.py` — pair-модель на стемах.
  Random AUC **0.756**, hard-negative AUC **0.689** — впервые есть сигнал
  сверх жанра/BPM. Лучший вариант — GradientBoosting.
- `tools/train_symbolic_prior.py` — prior точки/входа/overlap на 31 740
  переходах. Групповая CV: MAE a_frac **0.137**, b_frac **0.096**,
  log_overlap **0.746**; R² 0.14 / 0.07 / 0.11. Лучше базовой медианы,
  но сигнал умеренный.

- `tools/train_control_policy.py` — control policy. После исправления
  bar-ramp: synthetic MAE **0.018**, real zero-shot **0.728** на 80
  траекториях (доменный разрыв).
- `tools/compare_control_pretrain.py` — честное сравнение LOMO по миксам:
  real-only MAE **0.186**, synthetic-pretrain+tune **0.792**. Но baseline
  «среднее по train-миксам» даёт **0.189** — то есть политика пока
  предсказывает среднюю кривую, а не форму перехода. Synthetic pretrain
  в текущем виде **вредит** (его метки — в основном identity-кривые).
- `tools/finetune_control.py` — LOMO fine-tune: **0.783**.
- `tools/compare_control_local.py` — 6 локальных MERT-окон вместо среднего:
  LOMO **0.183** при baseline **0.190** (сигнала почти нет).
- `tools/compare_control_plan.py` — план из 5 точек: **0.192/0.194** при
  baseline **0.186** — хуже среднего. Imitation по weak-меткам исчерпан:
  `macro` и `confidence` в признаках были утечкой, и даже с ней модель
  не выучила форму перехода.
- `tools/build_transition_cache.py` — 76 выровненных клипов A/B/mix
  (≤30 с, 44.1 кГц) для self-supervised обучения.
- `tools/train_policy_render.py` — политика → кривые → `SpectralMixer`
  → реальный микс. Без меток; контроль — перемешанные признаки.
  MERT-версия: +2.8% к baseline, shuffled почти не отличается.
- `tools/compare_control_refined.py` — refined-метки (свободный refine)
  хуже weak для MAE-policy: LOMO 0.352 против baseline 0.297. Причина —
  вырождение в «оба канала громко». Refined как imitation-таргет не годятся.
- `tools/fingerprint_align.py` — landmark-fingerprint проверка A/B в миксе.
  Подтверждает позиции независимо от EQ/лимитера.
- `tools/eval_mean_plan.py` — средняя реальная кривая на holdout: **+6.8%**.
- `tools/eval_full_transitions.py` — weak-траектории на полной длине:
  **+12.4%**, win rate **94.7%** против equal-power.
- `autodj/dj_render.py` — исправлен `curves_from_actions`: действия с
  `duration_bars=0` теперь применяются и держатся до следующего бара.
- `tools/calibrate_actions.py` — калибровка отключена (`--identity`):
  RMS-масштаб ухудшал raw-loss; refined = weak.
- `tools/cluster_archetypes.py` — 3 макро-архетипа из реальных кривых:
  blend (41), filter_in (16), double_up (23), silhouette 0.247.
- `tools/train_macro_classifier.py` — предсказание архетипа по аудио:
  accuracy **0.438** против majority **0.512** — не работает на 80 примерах.
- `tools/build_critic_data.py` + `train_discriminator.py` — критик
  real-vs-rendered. AUC **0.953**, но одинаковый для всех типов негативов
  (curve/equal-power/shift/wrong_b) → это доменный детектор, а не оценка
  качества перехода.
- `autodj/seamlessness.py` — физические метрики: dip, click, phase, clip.
- `autodj/planner.py` + `tools/plan_transition.py` — планировщик:
  кандидаты (learned/equal-power/архетипы/mean_real), critic + seam.
- `tools/eval_planner.py` — LOMO-оценка планировщика: mean_real **2.515**,
  learned 2.564, equal-power 2.643, oracle 2.489. Выбор по критику/seam
  хуже mean_real (Spearman −0.03 / 0.22), поэтому дефолт — mean_real.
- `tools/build_detector_data.py` — transition detector в одном домене
  (реальный переход vs случайное окно микса). AUC **0.55** на 8-секундных
  окнах: переходы слабо отличимы от случайных фрагментов, нужен более
  длинный контекст/структурные признаки.
- `tools/train_critic_v2.py` — critic v2 на 20 с, негативы в одном домене.
  AUC **0.678**, но `shift_real` (сдвинутое реальное окно) **0.478** —
  переход неотличим от сдвинутого окна того же микса. Как ранкер качества
  не годится; использовать только как доменный детектор.
- `autodj/action_interpreter.py` — валидация actions по `dj_tools.TOOLS`
  и сводка в рецепт `live.schedule_transition`.
- `autodj/mpc.py` — MPC v0: архетипы × сдвиг входа ±1 такт, score =
  critic + seamlessness.
- `autodj/set_planner.py` + `tools/eval_set_planner.py` — set planner v1
  (BPM/Camelot/energy/MERT/diversity) и next-track retrieval.
  Честный результат: recall@1 BPM 0.13–0.17, key 0.16, MERT 0.15,
  combined не лучше; random 0.06. Нужны track-level признаки.
- `tools/train_pair_windows.py` — pair-модель на локальных MERT-окнах:
  AUC 0.999, но это **утечка** (A/B окна из одного перехода), отклонено.
- `tools/build_track_index.py` — 594 трека: BPM, harmonic key, energy,
  vocal, MERT. Sidecar, `library.db` не трогается.
- `tools/build_track_mert_audio.py` — track-level MERT из аудио (3×10 с),
  без контекста перехода (убирает утечку).
- `tools/train_set_ranker.py` + `autodj/set_ranker.py` — обученный
  ranker следующего трека: recall@1 **0.30**, recall@5 **0.49**,
  MRR **0.41** (grouped CV по A); лучше BPM 0.15 / key 0.16.
- `tools/demo_set.py` — гибрид ranker + energy arc + BPM ±6%:
  arc_mae 0.068, BPM jump 4%, key distance 0, diversity 0.8.
- `autodj/context.py` — иерархия контекста: local 30 с, recent 2 трека,
  past 3–8, set_state 8–32.
- `tests/test_planner.py` — валидация actions, set planner, context,
  seamlessness (6 тестов).
- **Планировщик по умолчанию:** `mean_real` (средняя реальная кривая).
- `tools/fit_global_param.py` — фазозависимая кривая A↓/B↑/bass swap:
  **+6.2%**, сохраняется в `data/global_param_curve.json`.
- `autodj/transition_plan.py` — планировщик: кривые → actions.
- `tools/demo_transition.py` — рендер демо-перехода в WAV.
- `tools/calibrate_actions.py` — калибровка weak-траекторий по уровню
  микса без изменения формы (заменяет вырожденный refine).
- `tools/fit_global_curve.py` — универсальная выученная кривая (8×12),
  сохраняется в `data/global_transition_curve.json`.
- `tools/ablate_render_ceiling.py` — потолок: per-clip подгонка 96
  параметров даёт **+17.9%** render-loss (до +65%), значит renderer/loss
  рабочие и место для policy есть.
- `tools/train_policy_cnn.py` — CNN на локальных mel A/B. 3 фолда:
  learned **2.393**, baseline **2.639** (+9.1%), shuffled **2.401**.
  Вывод: модель выучила хорошую **универсальную** кривую, но зависимость
  от конкретной музыки пока **~0.4%** — данных мало (76 клипов).

- `autodj/dj_render.py` — differentiable spectral mixer.
  Градиенты по фейдерам/EQ проверены.
- `autodj/dj_tools.py` — 74 инструмента, включая экзотику.
- `data/dj_tools_schema.json` — машинная схема действий.

## 5. Как обходим слабую разметку

1. Weak labels — только инициализация.
2. Analysis-by-synthesis через differentiable mixer.
3. Стемы снимают неоднозначность bass/vocal swap.
4. Multi-hypothesis: несколько макро, выбираем лучший reconstruction loss.
5. Confidence weighting / uncertainty head.
6. Adversarial: discriminатор real vs rendered; policy учится без меток.
7. Self-training: policy → render → compare → refine labels → retrain.
8. Sim-to-real: rule-based DJ simulator для экзотических инструментов.

## 6. Следующие шаги

1. 300–1000 треков, 100+ пар A/B.
2. 500+ action trajectories + refine.
3. Pair model A→B (leave-one-mix-out).
4. Behavior cloning с confidence weighting.
5. Adversarial fine-tune + world model.
6. Планировщик с energy arc и diversity.
7. Интеграция в `live.py` через action interpreter.

## 7. Текущее состояние

- символические переходы: **31 751**;
- треки: **858**, стемы: **858** (24k FLAC);
- пары A/B: **291**;
- pair model на стемах: AUC **0.756** random-negative, **0.689**
  hard-negative (GradientBoosting);
- action trajectories: **80** из 26 миксов (аудио-выровнены: ~27);
- synthetic trajectories: **2000** (`data/synthetic_actions.jsonl`);
- transition cache для self-supervision: **76** клипов;
- differentiable mixer: готов;
- exe: **0.18.0** с prior.

**Честный статус:** imitation control policy не выучила форму кривых —
её LOMO MAE равен baseline среднего (0.186 против 0.189). Причина —
шумные weak-метки. Основной путь теперь self-supervised:
policy → render → сравнение с реальным миксом.

**Аудит и исправление (11:05):** fingerprint (landmark hashes) подтвердил,
что A/B реально присутствуют в миксе на своих позициях (A 305 голосов,
B 783 у ожидаемого сдвига). Низкая корреляция огибающих была ложным
сигналом из-за EQ/лимитера и наложения второго трека.

Главная ошибка была в **loss без нормализации громкости** и в рендере
`curves_from_actions` (при `duration_bars=0` действия не применялись).
После обоих исправлений:

- weak-действия выигрывают у equal-power на **94.7%** полных переходов;
- средний loss weak **2.325** против baseline **2.654** (**+12.4%**);
- средняя реальная кривая на holdout-миксах: **+6.8%**;
- глобальная фазовая кривая (A 0.65→0.32, B 0.33→0.74): **+6.2%**;
- CNN на локальных mel: **+11.1%**, но лишь ~0.1% над shuffled —
  зависимость от конкретного трека пока слабая.

**Вывод:** weak-траектории валидны и пригодны. Refine и RMS-калибровка
ухудшают raw-loss, поэтому `refined_actions.jsonl` теперь identity-копия
weak (refinement disabled).

**Мост в приложение (v0.19):** AUTO использует Anchor Alignment
(`anchor_align.py`) и реальные gain/EQ-кривые через
`live.schedule_anchor_transition` + `engine.schedule_channel`. Старый
`schedule_transition` остался fallback. Control policy и critic
остановлены: на 122 переходах они не дают сигнала. ML оставлен для
set-ranker, pair-stem и recipe ranker.

### Synthetic pretrain

`tools/gen_synthetic_actions.py` генерирует корректные макро-траектории из
библиотеки: bass_swap, filter_out, echo_out, loop_cut, drum_loop,
vocal_over, start_at_drop, double_drop, filter_in, build_up,
breakdown_blend, backspin, tape_stop. Это не вкус диджея, а покрытие
инструментов для pretrain control policy.
