"""Ручная проверка «свести с следующей» и ограничения SYNC.

Запускать только напрямую (не pytest-функция: открывает реальную library.db):
    .venv\\Scripts\\python.exe tests\\test_mix_pair.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    from PySide6.QtWidgets import QApplication  # noqa: E402

    import autodj.desktop.ui as ui  # noqa: E402

    ui.APP_DB = os.environ.get("AUTODJ_DB", "library.db")
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setStyleSheet(ui.QSS)
    w = ui.MainWindow()
    w.mixer.stop()

    rows = w.library.rows
    assert len(rows) >= 2, "мало треков"
    print("пара:", rows[0]["bpm"], "и", rows[1]["bpm"])

    w._mix_pair(rows[0], rows[1])
    print(f"auto={w.auto} q_idx={w._q_idx} preloaded={w._preloaded} "
          f"A.playing={w.deckA.deck.playing} "
          f"B.loaded={w.deckB.deck.buf is not None}")
    assert w.auto and w._q_idx == 0 and w._preloaded == 1
    assert w.deckA.deck.playing and w.deckB.deck.buf is not None

    # SYNC при играющем A подстраивается под него (темп и фаза), а не под мастер
    w.mixer.master_bpm = 175.0
    w.deckB.do_sync()
    eff_a = w.deckA.deck.meta["bpm"] * w.deckA.deck.rate
    eff_b = w.deckB.deck.meta["bpm"] * w.deckB.deck.rate
    print(f"SYNC по A: rate={w.deckB.deck.rate:.3f} | {eff_a:.2f} vs {eff_b:.2f}")
    assert abs(eff_a - eff_b) < 0.05, "SYNC не попал в темп играющего дека"

    # без играющего дека и при далёком мастере — не разгоняем
    w.deckA.deck.playing = False
    w.deckB.deck.rate = 1.0
    w.deckB.do_sync()
    print(f"SYNC при мастере 175 и треке {w.deckB.deck.meta['bpm']}: "
          f"rate={w.deckB.deck.rate:.3f}")
    assert abs(w.deckB.deck.rate - 1.0) < 1e-6, "SYNC разогнал трек"

    w.mixer.master_bpm = float(w.deckB.deck.meta["bpm"]) * 1.03
    w.deckB.do_sync()
    print(f"SYNC при +3%: rate={w.deckB.deck.rate:.3f}")
    assert 1.02 < w.deckB.deck.rate < 1.04

    print("свести-с-следующей и SYNC в порядке")
    try:
        w.light.shutdown()
    except Exception:  # noqa: BLE001
        pass
    try:
        w.showctl.stop()
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
