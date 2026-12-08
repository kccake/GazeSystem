"""Tobii Pro Fusion 实时采集(tobii-research SDK 封装)

降级策略: SDK 未安装/找不到设备时 sdk_available()=False / start() 抛中文错误,
页面据此把眼动入口置灰 —— 不影响其他任何功能。

输出: gaze_ready(nx, ny) —— 双眼平均的归一化屏幕坐标([0,1], 相对主屏显示区域)
- 无效点(眨眼/头动/出跟踪范围, SDK 报 validity=0)直接丢弃
- 节流至 ~60Hz, 再高对 UI 没有意义, 因为我们的显示器刷新率最高就到75Hz, 现在开的是60Hz
坐标 -> 视频像素的映射由画布完成(canvas.map_global_to_image), 本类不参与

线程纪律(已对照 SDK 源码核实):
- _on_gaze 跑在 SDK 的流泵线程(EyeTracker.__subscription_callback),
  emit Qt 信号自动排队到 UI 线程, 安全; 回调必须轻, 只做取值+emit,
  重了会触发 SDK 的 STREAM_BUFFER_OVERFLOW(EyeTracker.py 里的官方警告机制)
- start() 里 find_all_eyetrackers() 会阻塞数秒(网络枚举设备),
  调用方必须经 run_api/worker 线程执行, 禁止 UI 线程直接调, 
  如果让UI线程直接调用, 会导致UI线程卡住, 影响使用, 正确的方法应该是交给worker线程来进行异步
- 对象被 GC 时 SDK 的 EyeTracker.__del__ 会自动退订, 与 stop() 双保险
"""

from __future__ import annotations

import time

from PySide6.QtCore import QObject, Signal

try:
    import tobii_research as _tr
except ImportError:
    _tr = None

_MIN_INTERVAL = 1.0 / 60.0  # 输出节流


class TobiiLiveSource(QObject):
    """Tobii 实时 gaze 源(把眼动仪输出的stream封装为一个对象): start/stop 生命周期 + gaze_ready 信号"""

    # gaze_ready是"一个注视点产生了"的事件通知 ,(nx, ny) 归一化屏幕坐标
    # 这个信号是一个进程内的通信, 从 gaze 数据源推向同一个 UI 客户端进程里的画布/页面组件
    # 眼动仪硬件
    # │ USB
    # ▼
    # TobiiLiveSource(本机, gaze 数据源)
    # │ gaze_ready(nx, ny)  ← 本机进程内, Qt 信号
    # ▼
    # 画布/页面(本机 UI 客户端)          ← 显示光标、积累注视、取落点
    # │ 用户按 Enter / 蓝环转满  ← 只有"确认"这个意图才继续上行
    # ▼
    # worker.add_point(group, x, y, label, frame_idx)  ← 这一步才跨网络
    # │ WebSocket / HTTP
    # ▼
    # 服务端(api/business/compute 层)     ← 服务端看到的只有提示点, 没有注视流
    gaze_ready = Signal(float, float)  # (nx, ny) 归一化屏幕坐标
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._et = None # 眼动仪设备句柄, 用于与眼动仪交互
        self._last_emit = 0.0 # 上一次发出信号的时间戳(节流用)

    @staticmethod
    def sdk_available() -> bool:
        return _tr is not None # 运行状态 = 有没有设备句柄

    @property
    def running(self) -> bool:
        return self._et is not None # 已在运行 -> 防止重复订阅

    def start(self) -> None:
        if self._et is not None:
            return  # 防重复 start: SDK 对同 callback 重复 subscribe 会抛 InvalidOperation
        if _tr is None:
            raise RuntimeError(
                "未安装 tobii-research: pip install tobii-research")
        ets = _tr.find_all_eyetrackers()
        if not ets:
            raise RuntimeError("未找到 Tobii 眼动仪(检查 USB 连接与驱动)")
        self._et = ets[0]
        self._et.subscribe_to(_tr.EYETRACKER_GAZE_DATA,
                              self._on_gaze, as_dictionary=True) # as_dictionary=True 让回调收到 dict 而非对象，后面按键名取值

    def stop(self) -> None:
        if self._et is not None:
            try:
                self._et.unsubscribe_from(_tr.EYETRACKER_GAZE_DATA,
                                          self._on_gaze)
            except Exception as e:
                import sys
                print(f"[tobii_source] stop: unsubscribe 失败(忽略): {e!r}",
                      file=sys.stderr)
                self.error.emit(f"unsubscribe 失败: {e}")
            self_et = None

    def _on_gaze(self, data: dict) -> None:
        """
        SDK 回调线程(当发生gaze事件时调用): 双眼有效性过滤 -> 平均 -> 节流 -> 发信号
        字典字段名已对照 GazeData.py 构造函数核实(GazeData 就从这些键构造, GazeData.py是tobii-research下的文件)
        """
        # 准备容器
        pts = []

        # 双眼有效性过滤
        for prefix in ("left", "right"):
            if data.get(f"{prefix}_gaze_point_validity"):
                # 如果该眼动数据有效
                p = data.get(f"{prefix}_gaze_point_on_display_area")
                if p is not None:
                    pts.append(p)
        if not pts:
            return

        # 平均
        nx = sum(p[0] for p in pts) / len(pts)
        ny = sum(p[1] for p in pts) / len(pts)
                
        # 节流
        now = time.monotonic()
        if now - self._last_emit < _MIN_INTERVAL:
            return
        self._last_emit = now
        self.gaze_ready.emit(nx, ny)