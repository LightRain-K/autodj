"""Командная строка: скан папки, статистика, список."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import db as dbmod
from .audio import is_audio


def _iter_files(root: Path, recursive: bool):
    if root.is_file():
        yield root
        return
    it = root.rglob("*") if recursive else root.glob("*")
    for p in it:
        if p.is_file() and is_audio(p):
            yield p


def _fmt_time(t: float | None) -> str:
    if t is None:
        return "--:--"
    t = max(0.0, float(t))
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _analyze_job(path_str: str):
    """Обёртка для пула процессов: анализ одного файла без падений."""
    from .analyze import analyze_file

    try:
        return path_str, analyze_file(path_str), None
    except Exception as e:  # noqa: BLE001
        return path_str, None, f"{type(e).__name__}: {e}"


def cmd_scan(args) -> int:
    root = Path(args.path)
    if not root.exists():
        print(f"нет такого пути: {root}", file=sys.stderr)
        return 2

    files = sorted(_iter_files(root, not args.no_recursive))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print("аудиофайлов не найдено")
        return 1

    conn = dbmod.connect(args.db)
    n = len(files)

    pending: list[Path] = []
    skipped = 0
    for p in files:
        try:
            st = p.stat()
        except OSError:
            continue
        if not args.force and dbmod.is_fresh(conn, str(p), st.st_mtime):
            skipped += 1
            continue
        pending.append(p)

    jobs = args.jobs
    if jobs <= 0:
        import os

        jobs = max(1, min(6, (os.cpu_count() or 4) // 2))

    ok = failed = 0
    total = len(pending)
    if not total:
        print(f"Готово: всё уже разобрано (пропущено {skipped}, всего {n})")
        return 0

    print(f"К анализу: {total} из {n}, потоков: {jobs}", flush=True)

    def handle(i: int, p: Path, rec: dict | None, err: str | None) -> None:
        nonlocal ok, failed
        if rec is not None:
            dbmod.upsert(conn, rec)
            ok += 1
            mark = " " if rec.get("grid_ok") else "!"
            print(
                f"[{i}/{total}]{mark} {rec.get('bpm') or 0:6.1f} BPM  "
                f"{rec.get('key_name') or '-':<9} {rec.get('camelot') or '-':<3} "
                f"grid ±{rec.get('grid_stability_ms') or 0:4.1f}ms  "
                f"in {_fmt_time(rec.get('mix_in'))}  "
                f"drop {_fmt_time(rec.get('drop_at'))}  "
                f"out {_fmt_time(rec.get('mix_out'))}  {p.name}",
                flush=True,
            )
        else:
            failed += 1
            try:
                st = p.stat()
                dbmod.upsert(conn, {
                    "path": str(p), "size": int(st.st_size),
                    "mtime": float(st.st_mtime), "error": err,
                    "analyzer_version": __import__(
                        "autodj", fromlist=["ANALYZER_VERSION"]
                    ).ANALYZER_VERSION,
                })
            except Exception:  # noqa: BLE001
                pass
            print(f"[{i}/{total}] ОШИБКА {p.name}: {err}", file=sys.stderr,
                  flush=True)

    if jobs > 1:
        import multiprocessing as mp

        with mp.Pool(jobs) as pool:
            for i, (path_str, rec, err) in enumerate(
                pool.imap_unordered(_analyze_job, [str(p) for p in pending]), 1
            ):
                handle(i, Path(path_str), rec, err)
    else:
        for i, p in enumerate(pending, 1):
            path_str, rec, err = _analyze_job(str(p))
            handle(i, Path(path_str), rec, err)

    print(f"\nГотово: обработано {ok}, пропущено {skipped}, ошибок {failed}, "
          f"всего {n}")
    print(f"База: {Path(args.db).resolve()}")
    return 0


def cmd_stats(args) -> int:
    conn = dbmod.connect(args.db)
    s = dbmod.stats(conn)
    print(f"треков в базе: {s['total']}  (успешно: {s['ok']})")
    if s["ok"]:
        print(f"надёжная сетка: {s['grid_ok']} из {s['ok']} "
              f"({100.0 * s['grid_ok'] / max(1, s['ok']):.0f}%)")

    if s["bpm"]:
        b = np.array(s["bpm"], dtype=float)
        print(f"BPM: min {b.min():.1f}  медиана {np.median(b):.1f}  max {b.max():.1f}")

    if s["keys"]:
        print("тональности (Camelot):")
        for k, c in list(s["keys"].items())[:12]:
            print(f"  {k:<4} {c:>5}")
    return 0


def cmd_list(args) -> int:
    conn = dbmod.connect(args.db)
    rows = conn.execute(
        "SELECT bpm, camelot, key_name, mix_in, drop_at, mix_out, grid_ok, path, error "
        "FROM tracks ORDER BY bpm"
    ).fetchall()
    for r in rows:
        if r["error"]:
            print(f"  {'—':>7}  {'—':<10} {'—':<3}  ОШИБКА  {Path(r['path']).name}")
            continue
        mark = " " if r["grid_ok"] else "!"
        print(
            f"{mark} {r['bpm']:7.1f}  {r['key_name']:<10} {r['camelot']:<3}  "
            f"in {_fmt_time(r['mix_in'])}  drop {_fmt_time(r['drop_at'])}  "
            f"out {_fmt_time(r['mix_out'])}  {Path(r['path']).name}"
        )
    return 0


def _device(arg: str) -> str:
    if arg and arg != "auto":
        return arg
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def cmd_stems(args) -> int:
    from .stems import instrumental_windows, separate_window

    dev = _device(args.device)
    print(f"разделяю {args.start:.0f}-{args.end:.0f} с на {dev}...")
    paths = separate_window(args.path, args.start, args.end, args.out, device=dev)
    for name, p in paths.items():
        print(f"  {name:<7} {p}")
    if "vocals" in paths:
        wins = instrumental_windows(paths["vocals"])
        print("окна без вокала:")
        for a, b in wins:
            print(f"  {a:6.1f} - {b:6.1f} с   ({b - a:.1f} с)")
        if not wins:
            print("  нет")
    return 0


def cmd_embed(args) -> int:
    from .audio import is_audio
    from .embed import index_folder, save_index

    root = Path(args.path)
    if root.is_file():
        paths = [root]
    else:
        paths = sorted(p for p in root.rglob("*") if p.is_file() and is_audio(p))
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print("аудиофайлов не найдено")
        return 1

    idx = index_folder(paths, device=_device(args.device),
                       progress=lambda s: print(s, flush=True))
    save_index(idx, args.out)
    print(f"\nготово: {len(idx['paths'])} векторов -> {args.out}")
    return 0


def cmd_similar(args) -> int:
    from .embed import embed_file, load_index, similar

    idx = load_index(args.index)
    vec = embed_file(args.path, device=_device(args.device))
    for p, s in similar(vec, idx, k=args.k):
        print(f"  {s:5.3f}  {Path(p).name}")
    return 0


def _print_set(target: float, slots: list[dict]) -> None:
    print(f"темп {target:.1f} BPM, треков {len(slots)}")
    total = 0.0
    for i, s in enumerate(slots, 1):
        total += float(s["duration"])
        print(f"{i:2}. {s['bpm']:6.1f}  {s['camelot']:<3}  "
              f"in {_fmt_time(s['mix_in'])}  out {_fmt_time(s['mix_out'])}  "
              f"{Path(s['path']).name}")
    print(f"суммарно {total / 60:.0f} мин аудио")


def cmd_plan(args) -> int:
    from .planner import plan_set

    conn = dbmod.connect(args.db)
    target, slots = plan_set(
        conn, n_tracks=args.tracks, target_bpm=args.target_bpm,
        bpm_tol=args.bpm_tol / 100.0, seed=args.seed, max_minutes=args.minutes,
        allow_vocal=getattr(args, "vocal", False),
    )
    _print_set(target, slots)
    return 0


def cmd_render(args) -> int:
    from .live_set import render_set_live
    from .mix import write_m3u
    from .planner import plan_set

    conn = dbmod.connect(args.db)
    target, slots = plan_set(
        conn, n_tracks=args.tracks, target_bpm=args.target_bpm,
        bpm_tol=args.bpm_tol / 100.0, seed=args.seed, max_minutes=args.minutes,
        allow_vocal=getattr(args, "vocal", False),
    )
    _print_set(target, slots)
    if getattr(args, "vocal", False):
        print("вокальные переходы в живом рендере пока не поддержаны — играю без demucs")
    print(f"\nрендер в {args.out} ...")
    res = render_set_live(
        slots, args.out, xfade_bars=args.xfade_bars,
        progress=lambda m: print("  " + m),
    )
    print(f"готово: {res['duration'] / 60:.1f} мин, пик {res['peak']:.2f}, "
          f"переходов {len(res['transitions'])}")
    if args.m3u:
        write_m3u(slots, args.m3u)
        print(f"плейлист: {args.m3u}")
    return 0


def cmd_classify(args) -> int:
    from .classify import classify_existing

    conn = dbmod.connect(args.db)
    counts = classify_existing(conn)
    print("роли треков:")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:<12} {v}")
    return 0


def cmd_serve(args) -> int:
    from . import db as dbmod
    from .server import run

    dbmod.backup_if_due(args.db)
    host = "0.0.0.0" if getattr(args, "lan", False) else args.host
    run(db=args.db, out=args.out, port=args.port, host=host)
    return 0


def cmd_dmx(args) -> int:
    from .dmx import OpenDmxSender, list_ports

    for dev, desc in list_ports():
        print(f"{dev:<8} {desc}")
    if not args.port:
        return 0
    sender = OpenDmxSender(args.port)
    import time

    for level in (0, 255, 0):
        for _ in range(10):
            sender.send([level] * 512)
            time.sleep(0.04)
    sender.close()
    print(f"отправлено в {args.port}: 0 → 255 → 0")
    return 0


def cmd_app(args) -> int:
    from . import db as dbmod
    from .desktop.ui import main

    dbmod.backup_if_due(args.db)
    return main(db_path=args.db, screenshot=args.screenshot, tab=args.tab)


def cmd_feedback_export(args) -> int:
    from . import db as dbmod
    from . import feedback as fbmod

    conn = dbmod.connect(args.db)
    dest = fbmod.export_csv(conn, args.out)
    stats = dbmod.feedback_stats(conn)
    print(f"оценок: {stats['total']} (👍 {stats['good']}) → {dest}")
    return 0


def cmd_dataset(args) -> int:
    from . import db as dbmod
    from . import dataset as dsmod

    conn = dbmod.connect(args.db)
    rows = dsmod.collect(conn)
    out = dsmod.write_jsonl(conn, args.out)
    s = dsmod.summary(rows)
    print(f"записей: {s['n']}  👍 {s['good']}  👎 {s['bad']}")
    print(f"стили: {s['styles']}")
    print(f"причины: {s['reasons']}")
    print(f"датасет: {out}")
    return 0


def cmd_train(args) -> int:
    from .model import train

    res = train(args.data, args.out)
    if res.get("kind") == "regressor":
        print(f"записей: {res['n']}  (регрессия качества)")
        if res.get("r2") is not None:
            print(f"CV R2: {res['r2']:.3f}  MAE: {res['mae']:.3f}")
    else:
        print(f"записей: {res['n']}  👍 {res['good']}  👎 {res['bad']}")
        if res["accuracy"] is not None:
            print(f"CV accuracy: {res['accuracy']:.3f}"
                  + (f"  AUC: {res['auc']:.3f}" if res["auc"] else ""))
    print("важные признаки:")
    for name, value in res["importances"]:
        print(f"  {name:<16} {value:.3f}")
    print(f"модель: {res['path']}")
    return 0


def cmd_synth(args) -> int:
    from . import db as dbmod
    from .synth import generate

    conn = dbmod.connect(args.db)
    res = generate(conn, pairs=args.pairs, out=args.out,
                   variants=args.variants, emb_path=args.embeddings,
                   vocals_path=args.vocals, seed=args.seed)
    print(f"пар: {res['pairs']}  записей: {res['records']}  "
          f"эмбеддинги: {'да' if res['embeddings'] else 'нет'}")
    print(f"датасет: {res['path']}")
    return 0


def cmd_windows(args) -> int:
    from .windows import build_index

    res = build_index(
        args.db, args.out, window=args.window, uniform=args.uniform,
        device=_device(args.device), limit=args.limit, force=args.force,
        progress=lambda s: print(s, flush=True),
    )
    print(f"\nтреков: {res['tracks']}  окон: {res['windows']}  "
          f"размерность: {res['dim']} -> {res['path']}")
    return 0


def cmd_vocals(args) -> int:
    from .vocals import build_index

    res = build_index(
        args.db, args.out, device=_device(args.device), limit=args.limit,
        force=args.force, hop=args.hop,
        progress=lambda s: print(s, flush=True),
    )
    print(f"\nтреков: {res['tracks']}  кривых: {res['seconds'] / 60:.0f} мин  "
          f"шаг {res['hop']} с -> {res['path']}")
    return 0


def cmd_mixes(args) -> int:
    from .mixes import load_mixes, rank_mixes, write_csv

    rows = load_mixes(args.raveform)
    ranked = rank_mixes(rows, min_transitions=args.min_transitions,
                        source=args.source or "", genre=args.genre or "",
                        limit=args.limit)
    out = write_csv(ranked, args.out)
    print(f"миксов в каталоге: {len(rows)}  отобрано: {len(ranked)}")
    for r in ranked[:10]:
        print(f"  {r['transitions']:3} переходов · "
              f"{r['duration_min']:5.0f} мин · {r['audio_source']:<10} "
              f"{r['genres'][:35]:<35} {r['title'][:60]}")
    print(f"каталог: {out}")
    return 0


def cmd_mixmine(args) -> int:
    from .mixmine import extract

    res = extract(
        args.mix, args.tracklist, db_path=args.db, out=args.out,
        clips_dir=args.clips, before=args.before, after=args.after,
        raveform=args.raveform, mix_id=args.mix_id or "",
    )
    print(f"треков в треклисте: {res['tracks']}  переходов: {res['transitions']}  "
          f"сопоставлено треков: {res['matched']}  клипов: {res['clips']}")
    print(f"датасет: {res['out']}")
    if res["clips_dir"]:
        print(f"клипы: {res['clips_dir']}")
    return 0


def cmd_real(args) -> int:
    from .realdata import build_index

    res = build_index(args.real_dir, args.out, device=_device(args.device),
                      limit=args.limit,
                      progress=lambda s: print(s, flush=True))
    print(f"\nреальных переходов: {res['transitions']}  "
          f"размерность: {res['dim']} -> {res['path']}")
    return 0


def cmd_bands(args) -> int:
    from .bands import build_index

    res = build_index(args.db, args.out, limit=args.limit,
                      force=args.force, hop=args.hop,
                      progress=lambda s: print(s, flush=True))
    print(f"\nтреков: {res['tracks']}  кривых: {res['seconds'] / 60:.0f} мин  "
          f"-> {res['path']}")
    return 0


def cmd_entry4(args) -> int:
    from .entry4 import build, merge

    res = build(args.db, args.entry_out, device=_device(args.device),
                limit=args.limit, progress=lambda s: print(s, flush=True))
    print(f"коротких окон: {res['windows']} из {res['tracks']} треков")
    merged = merge(args.base, args.entry_out, args.out)
    print(f"объединено: {merged['windows']} окон -> {merged['path']}")
    return 0


def cmd_ranker(args) -> int:
    from .ranker import train

    res = train(
        synth_path=args.synth, human_path=args.human, db_path=args.db,
        windows_path=args.windows, out_path=args.out, epochs=args.epochs,
        batch_size=args.batch, device=_device(args.device), limit=args.limit,
        human_weight=args.human_weight,
        human_pair_weight=args.human_pair_weight,
        feature_set=args.features,
        synth_weight=args.synth_weight,
        real_path=args.real,
        real_weight=args.real_weight,
    )
    print(f"\nсинтетики: {res['n_synth']}  человеческих: {res['n_human']}")
    print(f"лучшая эпоха {res['best_epoch']}: "
          f"pair acc {res['pair_acc']:.3f}  AUC {res['auc']:.3f}")
    print(f"модель: {res['path']}")
    return 0


def cmd_pointmodel(args) -> int:
    from . import db as dbmod
    from .pointmodel import train, train_pairwise

    conn = dbmod.connect(args.db)
    if args.kind == "pair":
        res = train_pairwise(conn, out=args.out, until=args.until or None)
        print(f"сравнений с разным таймингом: {res['n']}")
        print(f"CV точность пары: {res['acc']}  ({res['folds']} фолдов)")
    else:
        res = train(conn, out=args.out, since=args.since or None)
        print(f"точек/входов: {res['n']}  (+{res['pos']} / -{res['neg']})")
        print(f"CV AUC: {res['auc']}  ({res['folds']} фолдов)")
    print(f"модель: {res['path']}")
    return 0


def cmd_clips(args) -> int:
    from .clips import backfill

    res = backfill(db=args.db, out_dir=args.out, limit=args.limit,
                   since=args.since, force=args.force)
    print(f"клипов: {res['rendered']}  пропущено: {res['skipped']}  "
          f"ошибок: {res['failed']}  из {res['total']}")
    return 0


def cmd_clipmodel(args) -> int:
    from .clipmodel import build_embeddings, train

    if args.build:
        res = build_embeddings(db=args.db, clips=args.clips,
                               out=args.emb, limit=args.limit)
        print(f"эмбеддинги: {res['embedded']} из {res['clips']} → {res['path']}")
    res = train(db=args.db, emb=args.emb, out=args.out, since=args.since)
    print(f"пар с клипами: {res['n']}")
    print(f"CV точность: {res['acc']}  ({res['folds']} фолдов)")
    print(f"модель: {res['path']}")
    return 0


def cmd_relpaths(args) -> int:
    from . import db as dbmod
    from .paths import to_rel

    conn = dbmod.connect(args.db)
    changed = 0
    for row in conn.execute("SELECT id, path FROM tracks"):
        rel = to_rel(row["path"])
        if rel != row["path"]:
            conn.execute("UPDATE tracks SET path = ? WHERE id = ?",
                         (rel, row["id"]))
            changed += 1
    for row in conn.execute("SELECT id, track_a, track_b FROM feedback"):
        a = to_rel(row["track_a"]) if row["track_a"] else row["track_a"]
        b = to_rel(row["track_b"]) if row["track_b"] else row["track_b"]
        if a != row["track_a"] or b != row["track_b"]:
            conn.execute("UPDATE feedback SET track_a = ?, track_b = ? "
                         "WHERE id = ?", (a, b, row["id"]))
            changed += 1
    for row in conn.execute("SELECT id, path FROM history"):
        rel = to_rel(row["path"])
        if rel != row["path"]:
            conn.execute("UPDATE history SET path = ? WHERE id = ?",
                         (rel, row["id"]))
            changed += 1
    conn.commit()
    print(f"путей переписано: {changed}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(prog="autodj", description="Анализ музыкальной библиотеки")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="проанализировать папку")
    p.add_argument("path")
    p.add_argument("--db", default="library.db")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true", help="пересчитать даже неизменённые")
    p.add_argument("--no-recursive", action="store_true")
    p.add_argument("--jobs", type=int, default=0,
                   help="потоков анализа (0 = авто)")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("stats", help="статистика по базе")
    p.add_argument("--db", default="library.db")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("list", help="список треков")
    p.add_argument("--db", default="library.db")
    p.set_defaults(func=cmd_list)

    for name, func, helptext in (("plan", cmd_plan, "построить сет"),
                                 ("render", cmd_render, "свести сет в файл")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--db", default="library.db")
        p.add_argument("--tracks", type=int, default=10)
        p.add_argument("--target-bpm", type=float, default=None)
        p.add_argument("--bpm-tol", type=float, default=3.5,
                       help="допуск по темпу, %%")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--minutes", type=float, default=None)
        p.add_argument("--vocal", action="store_true",
                       help="вокальные переходы (нужен torch)")
        p.add_argument("--device", default="auto")
        if name == "render":
            p.add_argument("--out", default="set.flac")
            p.add_argument("--xfade-bars", type=int, default=8)
            p.add_argument("--m3u", default=None)
        p.set_defaults(func=func)

    p = sub.add_parser("classify", help="разметить роли треков")
    p.add_argument("--db", default="library.db")
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("app", help="десктопное приложение (Qt)")
    p.add_argument("--db", default="library.db")
    p.add_argument("--screenshot", default=None)
    p.add_argument("--tab", default="queue")
    p.set_defaults(func=cmd_app)

    p = sub.add_parser("dmx", help="список портов и тест DMX")
    p.add_argument("--port", default=None)
    p.set_defaults(func=cmd_dmx)

    p = sub.add_parser("serve", help="браузерный интерфейс (запасной)")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="out")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--lan", action="store_true",
                   help="слушать всю локальную сеть (0.0.0.0)")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("feedback-export", help="выгрузить оценки в CSV")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="feedback.csv")
    p.set_defaults(func=cmd_feedback_export)

    p = sub.add_parser("dataset", help="собрать датасет из оценок (JSONL)")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="dataset.jsonl")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("train", help="обучить модель по датасету")
    p.add_argument("--data", default="dataset.jsonl")
    p.add_argument("--out", default="model.pkl")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("synth", help="сгенерировать синтетические переходы")
    p.add_argument("--db", default="library.db")
    p.add_argument("--pairs", type=int, default=2000)
    p.add_argument("--variants", type=int, default=12)
    p.add_argument("--out", default="synth.jsonl")
    p.add_argument("--embeddings", default=None)
    p.add_argument("--vocals", default="vocals.npz")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("windows", help="оконные MERT-эмбеддинги вокруг переходов")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="windows.npz")
    p.add_argument("--window", type=float, default=10.0)
    p.add_argument("--uniform", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_windows)

    p = sub.add_parser("vocals", help="кривые вокальной активности (demucs)")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="vocals.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--hop", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_vocals)

    p = sub.add_parser("mixes", help="каталог реальных миксов Raveform")
    p.add_argument("--raveform", default="raveform.zip")
    p.add_argument("--out", default="mixes_to_mine.csv")
    p.add_argument("--min-transitions", type=int, default=8)
    p.add_argument("--source", default="")
    p.add_argument("--genre", default="")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_mixes)

    p = sub.add_parser("mixmine", help="разобрать реальный микс по треклисту")
    p.add_argument("--mix", required=True)
    p.add_argument("--tracklist", default=None)
    p.add_argument("--raveform", default=None)
    p.add_argument("--mix-id", default="")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="real_mixes.jsonl")
    p.add_argument("--clips", default="real_clips")
    p.add_argument("--before", type=float, default=8.0)
    p.add_argument("--after", type=float, default=12.0)
    p.set_defaults(func=cmd_mixmine)

    p = sub.add_parser("real", help="MERT-окна из реальных переходов")
    p.add_argument("--real-dir", default="real_mixes")
    p.add_argument("--out", default="real_windows.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_real)

    p = sub.add_parser("bands", help="бас/верх/onset кривые по трекам")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="bands.npz")
    p.add_argument("--hop", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_bands)

    p = sub.add_parser("entry4", help="короткие 4-с окна в точках входа B")
    p.add_argument("--db", default="library.db")
    p.add_argument("--base", default="windows_entry.npz")
    p.add_argument("--entry-out", default="entry4.npz")
    p.add_argument("--out", default="windows_fine.npz")
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=cmd_entry4)

    p = sub.add_parser("ranker", help="обучить cross-attention ranker на окнах")
    p.add_argument("--synth", default="synth.jsonl")
    p.add_argument("--human", default="dataset.jsonl")
    p.add_argument("--db", default="library.db")
    p.add_argument("--windows", default="windows.npz")
    p.add_argument("--out", default="ranker.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--human-weight", type=float, default=2.0)
    p.add_argument("--human-pair-weight", type=float, default=0.0,
                   help="pairwise-лосс на сравнениях (0 = выкл.)")
    p.add_argument("--synth-weight", type=float, default=1.0)
    p.add_argument("--real", default="real_windows.npz",
                   help="MERT-окна реальных переходов")
    p.add_argument("--real-weight", type=float, default=5.0)
    p.add_argument("--features", choices=("full", "legacy", "v1"), default="full",
                   help="full = вокал/next_in_rel, legacy = без вокала, "
                        "v1 = 27 признаков production")
    p.set_defaults(func=cmd_ranker)

    p = sub.add_parser("pointmodel",
                       help="модель точки/входа (point_bad + победители)")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="pointmodel.json")
    p.add_argument("--kind", choices=("pair", "point_bad"), default="pair",
                   help="pair = победитель против проигравшего по таймингу; "
                        "point_bad = плюсы против «не та точка/вход»")
    p.add_argument("--since", default="",
                   help="для point_bad: учить только с этой даты (YYYY-MM-DD)")
    p.add_argument("--until", default="",
                   help="для pair: учить только до этой даты (YYYY-MM-DD)")
    p.set_defaults(func=cmd_pointmodel)

    p = sub.add_parser("clips",
                       help="бэкфилл аудиоклипов для сохранённых оценок")
    p.add_argument("--db", default="library.db")
    p.add_argument("--out", default="clips")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--since", default="")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_clips)

    p = sub.add_parser("clipmodel",
                       help="энкодер перехода по готовым клипам")
    p.add_argument("--db", default="library.db")
    p.add_argument("--clips", default="clips")
    p.add_argument("--emb", default="clip_emb.npz")
    p.add_argument("--out", default="clipmodel.json")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--build", action="store_true",
                   help="сначала посчитать MERT-эмбеддинги клипов")
    p.add_argument("--since", default="",
                   help="учить только клипы с этой даты (движок должен совпадать)")
    p.set_defaults(func=cmd_clipmodel)

    p = sub.add_parser("relpaths",
                       help="переписать пути музыки относительно папки приложения")
    p.add_argument("--db", default="library.db")
    p.set_defaults(func=cmd_relpaths)

    p = sub.add_parser("stems", help="разделить окно трека на стемы")
    p.add_argument("path")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=90.0)
    p.add_argument("--out", default="stems")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.set_defaults(func=cmd_stems)

    p = sub.add_parser("embed", help="посчитать эмбеддинги папки")
    p.add_argument("path")
    p.add_argument("--out", default="embeddings.npz")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("similar", help="похожие треки по индексу")
    p.add_argument("path")
    p.add_argument("--index", default="embeddings.npz")
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_similar)

    args = ap.parse_args(argv)
    return args.func(args)
