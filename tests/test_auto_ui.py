"""Ручная проверка AUTO (offscreen): очередь и переход на следующий трек.

Запускать только напрямую (pytest не должен импортировать: это не юнит-тест,
он открывает реальную library.db и запускает скан/плеер):
    .venv\\Scripts\\python.exe tests\\test_auto_ui.py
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
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setStyleSheet(ui.QSS)
    w = ui.MainWindow()
    w.mixer.stop()          # не нужен реальный аудиовыход: крутим callback

    w._plan(3)
    print("Очередь:", [t["name"][:30] for t in w.queue_tracks])
    w.bauto.setChecked(True)
    w._play_queue(0)

    panel = w._playing_panel()
    panel.deck.meta["mix_out"] = 6.0     # ускоряем переход для теста
    print("Играет:", panel.which, "| mix_out =", panel.deck.meta["mix_out"])

    buf = np.zeros((BLOCK, 2), dtype=np.float32)
    pump = QTimer()
    pump.timeout.connect(lambda: w.mixer.callback(buf, BLOCK, None, None))
    pump.start(5)                        # ~4x реального времени

    def report():
        print(f"preloaded={w._preloaded} scheduled={w._scheduled} "
              f"xfade={w.mixer.xfade:.2f} B.playing={w.mixer.B.playing} "
              f"samples={w.mixer.samples}")
        app.quit()

    QTimer.singleShot(6000, report)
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
