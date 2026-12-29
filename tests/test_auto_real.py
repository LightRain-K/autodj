"""Ручная проверка: очередь + AUTO, реальный mix_out, без подмены.

Запускать только напрямую (не pytest-функция: открывает реальную library.db
и крутит Qt-таймеры ~минуту):
    .venv\\Scripts\\python.exe tests\\test_auto_real.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    import numpy as np  # noqa: E402
    from PySide6.QtCore import QTimer  # noqa: E402
    from PySide6.QtWidgets import QApplication  # noqa: E402

    import autodj.desktop.ui as ui  # noqa: E402
    from autodj.desktop.engine import BLOCK  # noqa: E402

    ui.APP_DB = os.environ.get("AUTODJ_DB", "library.db")
    app = QApplication([sys.argv[0]])
    app.setStyleSheet(ui.QSS)
    w = ui.MainWindow()
    w.mixer.stop()

    w._plan(2)
    if len(w.queue_tracks) < 2:
        print("SKIP: очередь не собралась (нет ranker/embedding)")
        return 0
    w.queue_tracks[1]["style"] = "filter"    # проверяем фильтр-переход
    print("трек:", w.queue_tracks[0]["name"][:45], "| стиль перехода: filter")

    w.bauto.setChecked(True)
    w._play_queue(0)

    panel = w._playing_panel()
    meta = panel.deck.meta
    dur = panel.deck.duration()
    print(f"дек {panel.which} | duration={dur:.1f} "
          f"mix_out={float(meta.get('mix_out') or 0):.1f} "
          f"bpm={meta.get('bpm'):.1f}")

    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    state = {"sched": False, "last": -1, "seeked": False}

    def pump():
        for _ in range(2):
            w.mixer.callback(buf, BLOCK, None, None)
        pos = panel.deck.seconds()
        if w._scheduled and not state["sched"]:
            state["sched"] = True
            print(f"  [{pos:6.1f} с] план создан на {w._sched_target:.1f} с "
                  f"(из {dur:.1f})")
            if not state["seeked"]:
                state["seeked"] = True
                panel._on_seek(max(0.0, pos - 25.0))
                print(f"  [{panel.deck.seconds():6.1f} с] перемотали назад")
                assert not w._scheduled, "план не отменился после перемотки"
                state["sched"] = False
        if not w._scheduled and state["sched"]:
            state["sched"] = False
            print(f"  [{pos:6.1f} с] переход завершён, q_idx={w._q_idx}, "
                  f"xfade={w.mixer.xfade:.2f}, B={w.mixer.B.playing}")

    timer = QTimer()
    timer.timeout.connect(pump)
    timer.start(5)

    def report():
        print(f"итог: pos={panel.deck.seconds():.1f}/{dur:.1f} "
              f"preloaded={w._preloaded} scheduled={w._scheduled} "
              f"q_idx={w._q_idx} xfade={w.mixer.xfade:.2f} "
              f"B={w.mixer.B.playing}")
        app.quit()

    QTimer.singleShot(60000, report)
    try:
        app.exec()
    finally:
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
