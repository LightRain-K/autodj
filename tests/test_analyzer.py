"""Проверка анализатора на синтетике с известными параметрами."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from autodj.analyze import analyze_file  # noqa: E402
from tests.synth import build  # noqa: E402


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"  {'OK  ' if ok else 'FAIL'}  {name}: {detail}")
    return ok


def main() -> int:
    wav = ROOT / "tests" / "_synth_124_Am.wav"
    gt = build(wav)
    rec = analyze_file(wav)

    print(f"\nфайл: {wav.name}")
    print(f"  BPM        {rec['bpm']:.2f}   (ждали {gt['bpm']})")
    print(f"  тональность {rec['key_name']} / {rec['camelot']}   (ждали {gt['key_name']} / {gt['camelot']})")
    print(f"  offset      {rec['grid_offset']:.3f}s  (ждали {gt['offset']})")
    print(f"  стабильность±{rec['grid_stability_ms']:.1f} ms, fit {rec['bpm_conf']:.2f}")
    print(f"  тактов      {rec['n_bars']}   (ждали {gt['n_bars']})")
    print(f"  длительность {rec['duration']:.1f}s")
    print(f"  mix in/out  {rec['mix_in']:.1f}s / {rec['mix_out']:.1f}s  "
          f"drop {rec['drop_at']:.1f}s")
    print(f"  секции:")
    for s in rec["sections_json"]:
        print(f"    {s['label']:<10} баров {s['bars']:>3}  "
              f"{s['start']:6.1f}s -> {s['end']:6.1f}s  энергия {s['energy']:.4f}")

    res = [
        check("BPM", abs(rec["bpm"] - gt["bpm"]) < 0.5, f"{rec['bpm']:.2f}"),
        check("тональность", rec["camelot"] == gt["camelot"], rec["key_name"]),
        check("offset", abs(rec["grid_offset"] - gt["offset"]) < 0.03,
              f"{rec['grid_offset']:.3f}s"),
        check("постоянная сетка", bool(rec["grid_constant"]), str(rec["grid_constant"])),
        check("стабильность < 20ms", rec["grid_stability_ms"] < 20,
              f"{rec['grid_stability_ms']:.1f}ms"),
        check("размер такта 4/4", rec["time_signature"] == 4, str(rec["time_signature"])),
        check("число тактов", abs(rec["n_bars"] - gt["n_bars"]) <= 4, str(rec["n_bars"])),
        check("секций >= 4", len(rec["sections_json"]) >= 4,
              str(len(rec["sections_json"]))),
        check("первая секция intro",
              rec["sections_json"][0]["label"] == "intro",
              rec["sections_json"][0]["label"]),
        check("последняя секция outro",
              rec["sections_json"][-1]["label"] == "outro",
              rec["sections_json"][-1]["label"]),
        check("есть секция с высокой энергией",
              any(s["label"] == "high" for s in rec["sections_json"]), ""),
        check("mix_in с начала или после интро",
              rec["mix_in"] <= rec["intro_end"] + 0.05 or rec["intro_end"] == 0,
              f"{rec['mix_in']:.1f}s"),
        check("drop позже mix_in", rec["drop_at"] > rec["mix_in"] + 1.0,
              f"{rec['drop_at']:.1f}s"),
        check("mix_out > mix_in", rec["mix_out"] > rec["mix_in"],
              f"{rec['mix_out']:.1f}s"),
    ]

    passed = sum(res)
    print(f"\n{passed}/{len(res)} проверок прошло")
    return 0 if passed == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
