"""实时链路的数据处理: 落点取值 / 在线注视确认

纯逻辑, 无 Qt 依赖, 可单独测试
- RecentGazeFilter: 确认打点的落点取值(最近 N 个有效原始点的均值)
  与 canvas 的 EMA 平滑分工: 平滑只用于"看"(光标显示), 本类只用于"打"
  —— 眼跳期间平滑值滞后, 原始点均值更贴近按键瞬间的真实注视位置
- DwellConfirmer: 在线版 I-DT(首看分支 B), 判定与 fixation 同源改为流式逐点
[GazeRecorder 首看录制随分支 C/D 推迟, 代码在文件末尾注释保留, 恢复时取消注释]
"""


from __future__ import annotations

import time
from typing import List, Optional, Tuple

from .fixation import GazeSample


class RecentGazeFilter:
    """
    最近 N 个有效点的均值作为真实落点; 
    我们设置了缓冲区_pts, 眼动点不会立刻就给确认
    因为可能会存在
        跟踪丢失: (用户低头、闭眼、离屏幕太远，眼动仪停止上报)
        数据流卡顿：设备/USB/进程卡住, 几百毫秒没有新点进来
        刚启动还没收到数据：缓冲区是空的
    当出现这种情况时返回 None(UI页面应禁止确认提交Point Prompt)
    """

    def __init__(self, window: int = 3, max_age_ms: float = 250.0):
        self._window = window
        self._max_age_ms = max_age_ms
        self._pts: List[GazeSample] = []

    def feed(self, x: float, y: float,
             t_ms: Optional[float] = None) -> None:
        # 该函数为RecentGazeFilter 的数据写入端 -- 眼动仪每上报一个注视点，页面就调一次 feed 喂进来给_pts缓冲池
        # 它的职责是维护一个"最近 N 个原始落点"的滚动缓冲, 供 landing() 在确认打点时取均值

        # 取时间戳, 单位统一为毫秒
        # time.monotonic()为Python 标准库提供的单调递增时钟, 返回一个浮点数(单位：秒)，
        # 表示从某个未指定的参考点起经过的时间. 核心承诺只有一条——永远不会倒退
        # 使用原因: time.time()会受到系统影响, 通过NTP自动校时, 这就导致可能会发生时间回退, 导致_pts里的点过期失效, 无法正确提交
        # time.monotonic()则靠硬件时钟源, 以固定频率递增，与"人类设定的日历时间"完全无关, 不会造成时间回退

        t = time.monotonic() * 1000.0 if t_ms is None else t_ms 
        self._pts.append(GazeSample(t, x, y))
        if len(self._pts) > self._window:
            self._pts.pop(0)

    def landing(self, t_ms: Optional[float] = None
            ) -> Optional[Tuple[float, float]]:
        """
        最近 max_age_ms 内有效点的均值; 一个都没有返回 None
        TODO: 这个函数其实还是会存在一定的回退, 当_pts里的点两个过期, 1个有效的时候, 就会像直接提交一样
        但是这个问题仅可能会出现在追踪刚恢复或者是采样率极低的设备(如 2~5Hz 的摄像头)
        """
        t = time.monotonic() * 1000.0 if t_ms is None else t_ms
        fresh = [p for p in self._pts if t - p.t_ms <= self._max_age_ms]
        if not fresh:
            return None
        
        return (sum(p.x for p in fresh) / len(fresh),
                sum(p.y for p in fresh) / len(fresh))


class DwellConfirmer:
    """
    在线 I-DT 注视确认: 逐点 feed, 注视成立返回质心落点, 否则 None

    三状态防连发(Midas touch 防护):
    Midas touch(米达斯之触)是眼动交互的经典难题: 国王米达斯碰什么什么变金子——眼睛看哪哪触发，用户"只是看看"和"想操作"无法区分
    本类的解法是注视驻留(dwell): 看够时长才算确认, 但 dwell 引入了新问题, 确认完成后用户还盯着原地，会立刻再次满足条件
    同一个点被连发, 三状态机制就是防的这个
        ARMED      可以开始积累, 画布按 progress 画灰->蓝环
        环转满     返回落点并进入 DISARMED
        DISARMED   注视不离开确认点半径之外就不积累(防"盯着自己的点连发");离开即重武装回 ARMED
    跟踪丢失(眨眼/低头): 积累暂停但不清零, 恢复时把丢失时长从窗口里剔除(恢复时，把窗口里所有旧点的时间戳整体往后平移 gap
    相当于把丢失的那段空白"剪掉"，让丢失前后的点看起来是连续的)
    """

    _PAUSE_GAP_MS = 200.0  # 有效点间隔超过此值视为"丢失刚结束"

    def __init__(self, min_duration_ms: float = 600.0,
                 dispersion_px: float = 35.0):
        self.min_duration_ms = min_duration_ms # 注视成立所需时长
        self.dispersion_px = dispersion_px # 离散度阈值, 与离线I-DT同义
        self._window: List[GazeSample] = [] # 当前积累中的采样点窗口(注视候选)
        self._disarmed_at: Optional[Tuple[float, float]] = None # 上次确认点的坐标, None 表示 ARMED，非 None 表示 DISARMED
        self._last_t: Optional[float] = None # 上一个有效点的时间戳, 用于检测跟踪丢失的间隔

    # ---- 数据入口(UI在 gaze_ready 槽里调用) ----
    # 这是唯一推动状态前进的方法, 页面每收到一个眼动点调一次. 内部分四步, 按执行顺序:
    def feed(self, x: float, y: float,
             t_ms: Optional[float] = None) -> Optional[Tuple[float, float]]:
        t = time.monotonic() * 1000.0 if t_ms is None else t_ms
        # 丢失恢复: 把丢失时长从窗内各点时间戳上剔除(时长平移, 等价于暂停)
        # 注视丢失和不被算作注视之间的区别
        # 跟踪丢失: 眼动仪根本没上报数据——眼睛的状态未知
        # 不被算作注视: 眼动仪在正常上报数据, 但这些数据不满足注视的条件——眼睛在动, 只是动的方式不构成注视
        if self._last_t is not None and t - self._last_t > self._PAUSE_GAP_MS:
            gap = t - self._last_t
            self._window = [GazeSample(p.t_ms + gap, p.x, p.y)
                    for p in self._window] # 将注视点的时间戳整体平移
        self._last_t = t

        # DISARMED: 出确认点半径之外才重新武装, 否则不积累直接返回
        if self._disarmed_at is not None:
            dx = x - self._disarmed_at[0]
            dy = y - self._disarmed_at[1]
            if dx * dx + dy * dy > self.dispersion_px ** 2:
                self._disarmed_at = None
                self._window = []
            else:
                return None

        self._window.append(GazeSample(t, x, y))
        if self._dispersion() > self.dispersion_px:
            # 当出现Saccade时: 窗口坍缩为当前点, 重新积累(环清零)
            self._window = [GazeSample(t, x, y)]
            return None
        duration = self._window[-1].t_ms - self._window[0].t_ms
        if duration >= self.min_duration_ms and len(self._window) >= 2:
            cx = sum(p.x for p in self._window) / len(self._window)
            cy = sum(p.y for p in self._window) / len(self._window)
            self._disarmed_at = (cx, cy)   # 确认 -> 解除武装
            self._window = []
            return (cx, cy)
        return None

    def feed_invalid(self) -> None:
        """
        跟踪丢失: 什么都不记, 下个有效点按间隔剔除丢失时长(窗口不清零)
        该方法时一个有意为空的方法(no_op)
        TODO 解释一下这个方法为什么为空
        """

    # ---- canvas画环用 ----
    @property
    def progress(self) -> float:
        """积累进度 0~1; 未积累/解除武装时为 0(环隐藏)"""
        if self._disarmed_at is not None or len(self._window) < 2:
            return 0.0
        duration = self._window[-1].t_ms - self._window[0].t_ms
        return min(1.0, duration / self.min_duration_ms)

    @property
    def center(self) -> Optional[Tuple[float, float]]:
        """当前积累窗口的圆心(环画在这); 无积累时 None"""
        if not self._window:
            return None
        cx = sum(p.x for p in self._window) / len(self._window)
        cy = sum(p.y for p in self._window) / len(self._window)
        return (cx, cy)

    def _dispersion(self) -> float:
        xs = [p.x for p in self._window]
        ys = [p.y for p in self._window]
        return max(max(xs) - min(xs), max(ys) - min(ys))

