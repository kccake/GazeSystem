"""鼠标模拟 gaze 源(无眼动仪时的开发与演示)

与 TobiiLiveSource 接口一致(gaze_ready(nx, ny) + start/stop + running),
页面按 sdk_available/设备可用性互换, 接线零改动。
跑在 UI 线程(QTimer), ~60Hz 轮询鼠标位置。
"""


from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QCursor, QGuiApplication


class MockGazeSource(QObject):
    """把鼠标位置当作注视点: 归一化屏幕坐标(与真机同一坐标系)。"""

    gaze_ready = Signal(float, float)  # (nx, ny) 归一化屏幕坐标

    def __init__(self, parent=None, interval_ms: int = 16):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._poll)

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _poll(self) -> None:
        # 轮询鼠标
        screen = QGuiApplication.primaryScreen()
        geo = screen.geometry()
        pos = QCursor.pos(screen)
        nx = (pos.x() - geo.x()) / geo.width()
        ny = (pos.y() - geo.y()) / geo.height()
        self.gaze_ready.emit(nx, ny)