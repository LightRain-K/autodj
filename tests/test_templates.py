"""Роли из папок и шаблоны фазовых сетов."""

import json

from autodj import planner, roles, set_templates as st


def _row(i, folder, bpm, energy, key="8A"):
    return {
        "id": i, "path": f"music/{folder}/t{i}.mp3", "bpm": bpm,
        "duration": 190.0, "camelot": key, "energy_mean": energy,
        "grid_ok": 1, "kind": "track", "error": None,
        "mix_in": 8.0, "mix_out": 170.0, "grid_offset": 0.0,
        "sections_json": json.dumps([{"label": "body", "start": 0,
                                      "end": 190}]),
    }


def test_folder_roles_semantic_and_general():
    assert roles.folder_role("music/!PrePaty/01.mp3") == "preparty"
    assert roles.folder_role("music/PATY/01.mp3") == "main"
    assert roles.folder_role("music/POSTPATY/01.mp3") == "postparty"
    assert roles.folder_role("music/тематические/01.mp3") == "thematic"
    assert roles.folder_role("music/Фанфары модерновые/01.mp3") == "fanfare"
    # системные/общие папки роль не задают
    assert roles.folder_role("music/_auto/jamendo/x/01.mp3") is None
    assert roles.folder_role("music/general/01.mp3") is None
    assert roles.folder_role("music/Artist/01.mp3") is None


def test_templates_structure():
    keys = [k for k, _, _ in st.template_list()]
    for need in ("welcome_preparty", "base_prime", "postparty_spad",
                 "full_evening", "wedding_full", "corporate_3", "kids"):
        assert need in keys
    for key, tmpl in st.TEMPLATES.items():
        assert tmpl["phases"], key
        for ph in tmpl["phases"]:
            arc = ph["arc"]
            assert 0 <= arc["start"] <= 1 and 0 <= arc["peak"] <= 1
            assert 0.08 <= arc["peak_pos"] <= 0.92
            assert 0 <= arc["end"] <= 1
            assert ph["roles"] and all(r in roles.ROLE_LABELS for r in ph["roles"])
            assert ph["bpm_min"] < ph["bpm_max"]
    for _, tmpl in st.TEMPLATES.items():
        for n in (2, 8, 12, 20):
            counts = st.phase_counts(tmpl, n)
            assert sum(counts) == n, (tmpl["name"], n, counts)


def test_planner_role_restriction(monkeypatch):
    rows = ([_row(1 + i, "PATY", 120.0 + i, 0.35) for i in range(6)]
            + [_row(100 + i, "!PrePaty", 100.0, 0.15) for i in range(3)])
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    role_of = roles.role_map_for_rows(rows, key_fn=planner._track_key)
    _t, slots = planner.plan_set(
        None, n_tracks=4, target_bpm=120.0, shuffle=False,
        role_of=role_of, allow_roles=["main"], max_offrole=0)
    assert len(slots) == 4
    assert all(roles.folder_role(r["path"]) == "main" for r in slots)


def test_plan_template_full_evening(monkeypatch):
    rows = []
    i = 1
    for _ in range(8):
        rows.append(_row(i, "!PrePaty", 95.0 + i * 0.5, 0.12 + 0.01 * i))
        i += 1
    for _ in range(14):
        rows.append(_row(i, "PATY", 118.0 + (i % 10), 0.32 + 0.01 * (i % 7)))
        i += 1
    for _ in range(6):
        rows.append(_row(i, "POSTPATY", 92.0 + (i % 6), 0.18 + 0.01 * (i % 5)))
        i += 1
    monkeypatch.setattr(planner, "_rows", lambda conn: rows)
    monkeypatch.setattr(planner, "_set_ranker", lambda: None)
    monkeypatch.setattr(planner, "_vocal_pair", lambda a, b: 0.0)
    target, slots, info = st.plan_template(
        None, "full_evening", n_tracks=10, target_bpm=120.0, shuffle=False)
    assert len(slots) == 10 and len({r["id"] for r in slots}) == 10
    labels = [r.get("phase") for r in slots]
    assert labels[0] == "Препати" and labels[-1] == "Постпати"
    assert "Основа" in labels
    role_by_id = {r["id"]: roles.folder_role(r["path"]) for r in rows}
    # без пересечений (overlap=0.10, фазы по 2-6 треков) роли фаз совпадают
    for phase in info["phases"]:
        ph_rows = [r for r in slots if r.get("phase") == phase["label"]]
        assert len(ph_rows) == phase["planned"]
        allowed = set(phase["roles"])
        assert all(role_by_id[r["id"]] in allowed for r in ph_rows)
    assert info["template"] == "full_evening" and "compat" in info
    assert target > 0
