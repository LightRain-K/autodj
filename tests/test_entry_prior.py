"""Prior входа B: инференс на библиотечных огибающих."""

import json

import numpy as np

from autodj import entry_prior as ep
from autodj.anchor_align import cost_of


def test_grid_prior_normalized():
    ep.reset_cache()
    assert ep.load_env(), "нет data/library_env.npz"
    idx = json.loads(open("data/library_index.json", encoding="utf-8").read())
    found = False
    for _k, meta in idx.items():
        if ep.prior_z("entry", meta, 5.0) is None:
            continue
        gp = ep.grid_prior("entry", meta)
        assert gp is not None
        times, z = gp
        assert len(times) >= 4 and z.shape == times.shape
        assert np.all(np.isfinite(z))
        assert abs(float(np.mean(z))) < 1e-6
        assert abs(float(np.std(z)) - 1.0) < 1e-3
        # prior_z в точке сетки совпадает с соответствующим z
        j = len(times) // 2
        z_at = ep.prior_z("entry", meta, float(times[j]))
        assert abs(z_at - float(z[j])) < 1e-4
        found = True
        break
    assert found, "нет библиотечного трека с env"


def test_unknown_track_returns_none():
    ep.reset_cache()
    assert ep.entry_prior({"bpm": 120, "duration": 200},
                          {"bpm": 120, "duration": 200, "id": 999999999,
                           "path": "no/such/file.mp3"}, 10.0) is None
    assert ep.prior_summary({"bpm": 120}, {"bpm": 120}, 10.0) is None


def test_cost_of_has_entry_prior_field():
    a = {"bpm": 128.0, "duration": 300.0, "drop_at": 60.0, "mix_in": 5.0,
         "grid_offset": 0.0, "camelot": "8A", "energy_mean": 0.6,
         "sections_json": json.dumps([{"label": "drop", "start": 30.0,
                                       "end": 90.0}])}
    b = dict(a)
    c = cost_of(a, b, 150.0, 20.0, 8)
    assert "entry_prior" in c and "entry_bonus" in c
    assert c["entry_prior"] is None or isinstance(c["entry_prior"], float)
