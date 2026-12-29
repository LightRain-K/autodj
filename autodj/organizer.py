"""Авто-коллекции: раскладывает библиотеку по папкам/плейлистам по желанию.

Три режима (без изменения исходных файлов):
- `m3u8` (рекомендуется): создаёт дерево папок с плейлистами `.m3u8`
  по ролям, вайбам, звуковым архетипам + «Вся библиотека»;
- `hardlink`: создаёт папки и жёсткие ссылки на аудио (0 доп. места на том же
  диске, fallback на копию);
- `copy`: копирует файлы в папки-коллекции.

Повторный запуск перезаписывает только созданные приложением файлы
(список хранится в `_autodj_collections.json` внутри папки коллекций).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

from . import db as dbmod
from . import paths

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MARKER = "_autodj_collections.json"


class OrganizeCancelled(RuntimeError):
    pass


def _emit(progress, detail: str, pct: float = -1.0) -> None:
    if progress:
        try:
            progress(str(detail), float(pct))
        except Exception:  # noqa: BLE001
            pass


def _cancelled(cancel) -> bool:
    return bool(cancel is not None and cancel.is_set())


def safe_name(s: str, maxlen: int = 64) -> str:
    s = str(s or "").strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return (s or "Разное")[:maxlen]


def _track_title(row: dict) -> str:
    p = str(row.get("path") or "")
    return Path(p).stem or p


def _abs_audio(row: dict) -> Path:
    try:
        return Path(paths.to_abs(row.get("path") or ""))
    except Exception:  # noqa: BLE001
        return Path(str(row.get("path") or ""))


def _m3u8_path_line(abs_file: Path, playlist_dir: Path) -> str:
    try:
        rel = os.path.relpath(str(abs_file), str(playlist_dir))
    except Exception:  # noqa: BLE001
        rel = str(abs_file)
    return rel.replace("\\", "/")


def _write_m3u8(path: Path, rows: list[dict], missing: list[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#EXTM3U"]
    count = 0
    for r in rows:
        af = _abs_audio(r)
        if not af.exists():
            missing.append(str(r.get("path") or ""))
            continue
        title = _track_title(r)
        dur = -1
        try:
            dur = int(round(float(r.get("duration") or 0.0)))
        except (TypeError, ValueError):
            dur = -1
        lines.append(f"#EXTINF:{max(-1, dur)},{title}")
        lines.append(_m3u8_path_line(af, path.parent))
        count += 1
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    except Exception:  # noqa: BLE001
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return count


def _cleanup_previous(out_dir: Path) -> None:
    marker = out_dir / MARKER
    if not marker.exists():
        return
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    root = out_dir.resolve()
    for rel in meta.get("files") or []:
        try:
            p = (out_dir / rel).resolve()
            p.relative_to(root)
            # удаляем только то, что сами записали в marker (плейлисты,
            # копии/хардлинки прошлых сборок), не чужие файлы
            if p.is_file() and p.name != MARKER:
                p.unlink()
        except Exception:  # noqa: BLE001
            pass


def _remove_empty_dirs(out_dir: Path, dirs: set[Path] | None = None) -> None:
    try:
        if dirs is not None:
            items = sorted(dirs, key=lambda x: -len(str(x)))
        else:
            items = sorted((x for x in out_dir.rglob("*") if x.is_dir()),
                           key=lambda x: -len(str(x)))
        for p in items:
            try:
                p.rmdir()
            except OSError:
                pass
    except Exception:  # noqa: BLE001
        pass


def _load_tracks(db_path: str | Path):
    from . import planner

    conn = dbmod.connect(str(db_path))
    try:
        rows = planner._rows(conn)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    return rows


def _role_groups(rows: list[dict]) -> dict[str, list[dict]]:
    from . import planner, roles

    try:
        rm = roles.role_map_for_rows(rows, key_fn=planner._track_key)
    except Exception:  # noqa: BLE001
        rm = {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        key = planner._track_key(r)
        role = rm.get(key)
        if role is None:
            try:
                role = roles.folder_role(r.get("path")) or "general"
            except Exception:  # noqa: BLE001
                role = "general"
        label = roles.ROLE_LABELS.get(role, "Общие")
        groups[safe_name(label)].append(r)
    return dict(groups)


def _vibe_groups(rows: list[dict]) -> dict[str, list[dict]]:
    from . import vibe_facets as vf

    d = vf.load_vibes()
    groups: dict[str, list[dict]] = defaultdict(list)
    if not d:
        return {}
    for r in rows:
        i = d["pos"].get(vf.norm_key(r))
        if i is None:
            continue
        sc = d["scores"][i]
        order = sorted(range(len(sc)), key=lambda j: -float(sc[j]))
        added = 0
        for j in order:
            val = float(sc[j])
            if val < 0.75:
                break
            fid = d["facets"][int(j)]
            name = (vf.FACETS.get(fid) or (fid,))[0]
            groups[safe_name(name)].append(r)
            added += 1
            if added >= 2:
                break
    return dict(groups)


def _archetype_groups(rows: list[dict]) -> dict[str, list[dict]]:
    try:
        from . import music_archetypes as ma

        ai = ma.get_archetype_index()
    except Exception:  # noqa: BLE001
        ai = None
    groups: dict[str, list[dict]] = defaultdict(list)
    if ai is None:
        return {}
    for r in rows:
        try:
            name = ai.name(r) or "Без архетипа"
        except Exception:  # noqa: BLE001
            name = "Без архетипа"
        # «энергичный танцпол · 130 BPM · Основа · темы: …» → короткое имя
        parts = [x.strip() for x in str(name).split("·") if x.strip()]
        short = ", ".join(parts[:2]) if parts else "Без архетипа"
        groups[safe_name(short, 72)].append(r)
    return dict(groups)


def _playlist_groups(db_path: str | Path, rows_by_path: dict[str, dict]
                     ) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    try:
        conn = dbmod.connect(str(db_path))
        names = dbmod.list_playlists(conn)
        for nm in names:
            tids = dbmod.playlist_ids(conn, nm)
            items = []
            # playlist_ids возвращает id треков; подтянем пути
            if tids:
                q = ("SELECT * FROM tracks WHERE id IN (%s)"
                     % ",".join("?" for _ in tids))
                for r in conn.execute(q, list(tids)):
                    items.append(dict(r))
            if items:
                out[safe_name(nm)] = items
        conn.close()
    except Exception:  # noqa: BLE001
        pass
    return out


def _copy_or_link(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.exists():
            ss, ds = src.stat(), dst.stat()
            if (ds.st_size == ss.st_size
                    and abs(ds.st_mtime - ss.st_mtime) < 1.5):
                return "skip"
    except OSError:
        pass
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    try:
        if mode == "hardlink":
            try:
                if tmp.exists():
                    tmp.unlink()
                os.link(str(src), str(tmp))
                os.replace(tmp, dst)
                return "linked"
            except Exception:  # noqa: BLE001
                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass
        shutil.copy2(str(src), str(tmp))
        os.replace(tmp, dst)
        return "copied"
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _unique_dst(folder: Path, name: str) -> Path:
    base = folder / name
    if not base.exists():
        return base
    stem, suf = base.stem, base.suffix
    for i in range(2, 1000):
        cand = folder / f"{stem} ({i}){suf}"
        if not cand.exists():
            return cand
    return folder / f"{stem}_{int(time.time())}{suf}"


def build_collections(db_path: str | Path, output_dir: str | Path,
                      kinds=("roles", "vibes"), mode: str = "m3u8",
                      include_all: bool = True, progress=None, cancel=None
                      ) -> dict:
    """Построить коллекции. kinds: roles, vibes, archetypes, playlists."""
    out_dir = Path(output_dir).expanduser().resolve()
    mode = str(mode or "m3u8").lower()
    if mode not in ("m3u8", "copy", "hardlink"):
        mode = "m3u8"
    kinds_set = {str(k).lower() for k in (kinds or [])}
    if "all" in kinds_set:
        kinds_set.update(("roles", "vibes", "archetypes"))
    kinds_set.discard("all")
    _emit(progress, "Читаю библиотеку…", -1.0)
    rows = _load_tracks(db_path)
    res: dict = {
        "output": str(out_dir), "mode": mode, "tracks": len(rows),
        "files": [], "playlists": 0, "playlist_tracks": 0,
        "copied": 0, "linked": 0, "skipped": 0, "missing": 0,
        "cancelled": False, "kinds": sorted(kinds_set),
        "groups": {},
    }
    if not rows:
        _emit(progress, "Библиотека пуста — нечего раскладывать", 100.0)
        return res
    out_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_previous(out_dir)
    generated: list[str] = []
    touched_dirs: set[Path] = set()

    group_sets: list[tuple[str, dict[str, list[dict]], str]] = []
    if "roles" in kinds_set:
        group_sets.append(("roles", _role_groups(rows), "01_Роли"))
    if "vibes" in kinds_set:
        group_sets.append(("vibes", _vibe_groups(rows), "02_Вайбы"))
    if "archetypes" in kinds_set:
        group_sets.append(("archetypes", _archetype_groups(rows),
                           "03_Звуковые_архетипы"))
    if "playlists" in kinds_set:
        pg = _playlist_groups(db_path, {})
        if pg:
            group_sets.append(("playlists", pg, "04_Плейлисты"))

    if mode == "m3u8":
        total_groups = max(1, sum(len(gs[1]) for gs in group_sets)
                           + (1 if include_all else 0))
        done = 0
        for kind, groups, folder in group_sets:
            for gname in sorted(groups):
                if _cancelled(cancel):
                    res["cancelled"] = True
                    break
                items = groups[gname]
                m3u = out_dir / folder / f"{safe_name(gname)}.m3u8"
                touched_dirs.add(m3u.parent)
                missing: list[str] = []
                cnt = _write_m3u8(m3u, items, missing)
                if cnt > 0:
                    generated.append(str(m3u.relative_to(out_dir)).replace("\\", "/"))
                    res["playlists"] += 1
                    res["playlist_tracks"] += cnt
                    res["groups"].setdefault(kind, []).append(
                        {"name": gname, "tracks": cnt})
                res["missing"] += len(missing)
                done += 1
                _emit(progress, f"Плейлисты: {gname} ({cnt})",
                      done * 100.0 / total_groups)
            if res["cancelled"]:
                break
        if include_all and not res["cancelled"]:
            m3u = out_dir / "Вся_библиотека.m3u8"
            sorted_rows = sorted(
                rows, key=lambda r: (float(r.get("bpm") or 0.0),
                                     _track_title(r).lower()))
            missing = []
            cnt = _write_m3u8(m3u, sorted_rows, missing)
            if cnt > 0:
                generated.append("Вся_библиотека.m3u8")
                res["playlists"] += 1
                res["playlist_tracks"] += cnt
            res["missing"] += len(missing)
            _emit(progress, "Плейлисты готовы", 100.0)
    else:
        # physically copy/link files into group folders
        jobs: list[tuple[str, str, Path, dict, str]] = []
        seen_dst: set[str] = set()
        for kind, groups, folder in group_sets:
            for gname in sorted(groups):
                for r in groups[gname]:
                    af = _abs_audio(r)
                    if not af.exists():
                        continue
                    nm = f"{safe_name(_track_title(r), 120)}{af.suffix.lower()}"
                    jobs.append((folder, gname, af, r, nm))
        total_jobs = max(1, len(jobs))
        if not jobs:
            _emit(progress, "Нет файлов для копирования", 100.0)
        used_dst: dict[str, str] = {}
        for idx, (folder, gname, af, r, nm) in enumerate(jobs, 1):
            if _cancelled(cancel):
                res["cancelled"] = True
                break
            # дедуп по источнику внутри одной папки-группы
            sig = f"{folder}/{gname}/{str(af).lower()}"
            if sig in seen_dst:
                continue
            seen_dst.add(sig)
            group_dir = out_dir / folder / gname
            touched_dirs.add(group_dir)
            src_sig = str(af).lower()
            dst = group_dir / nm
            if str(dst).lower() in used_dst \
                    and used_dst[str(dst).lower()] != src_sig:
                dst = _unique_dst(group_dir, nm)
            used_dst[str(dst).lower()] = src_sig
            try:
                st = _copy_or_link(af, dst, mode)
                if st == "linked":
                    res["linked"] += 1
                elif st == "copied":
                    res["copied"] += 1
                else:
                    res["skipped"] += 1
                if st != "skip":
                    generated.append(str(dst.relative_to(out_dir)).replace("\\", "/"))
            except Exception:  # noqa: BLE001
                res["missing"] += 1
            res["groups"].setdefault(kind, []).append(
                {"name": gname, "tracks": len(groups.get(gname) or [])})
            if idx % 3 == 0 or idx == len(jobs):
                _emit(progress, f"{folder}/{gname}: {nm[:36]}",
                      idx * 100.0 / total_jobs)
        _emit(progress, "Коллекции готовы", 100.0)

    if res["cancelled"]:
        _remove_empty_dirs(out_dir, touched_dirs)
    try:
        mpath = out_dir / MARKER
        all_files = sorted(set(generated))
        payload = json.dumps({
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "mode": mode, "kinds": sorted(kinds_set),
            "tracks": len(rows), "files": all_files,
        }, ensure_ascii=False, indent=1)
        tmp = mpath.with_name(mpath.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, mpath)
    except Exception:  # noqa: BLE001
        pass
    res["files"] = generated
    return res


def default_output_dir(cfg: dict | None = None) -> Path:
    from .paths import app_dir

    cfg = cfg or {}
    chosen = str(cfg.get("collections_dir") or "").strip()
    if chosen:
        p = Path(chosen).expanduser()
        return p if p.is_absolute() else (app_dir() / p)
    return app_dir() / "collections"
