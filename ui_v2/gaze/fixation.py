"""I-DT 注视检测(Dispersion-Threhold Identification,离散度阈值法): gaze 采样点流 -> 注视段列表
前置假设: 时间戳单调递增。seek(进度条回拖)会破坏单调性并污染
    注视窗口 —— 调用方若数据源可能含 seek, 应先按 t_ms 回退切断
    (TODO: 此处内置回退检测, 回退超 ~2s 自动截断重开窗)。

纯函数, 无 Qt 依赖, 可单测

算法(Salvucci & Goldberg, 2000):
滑窗累积采样点, 窗口离散度(x/y 方向 max-min 的较大者)不超过阈值就继续扩张;
超过则关窗 —— 窗口时长 >= 最小注视时长则记为注视段(位置=质心),
否则窗内的点视为眼跳/噪声丢弃。关窗后从导致超标的那个点重新开窗。

调参直觉:
- dispersion_px 越大越"宽容"(头动大/精度差时调大), 多越碎(演示用 150ms 起, 文献常用 100~300ms)

这个注视实测起来非常不好用, 使用体验就是我明明在盯着, 但是蓝环转不满, 比较干扰人
可能是眼动仪捕捉频率高或者怎么样, 反正点比较漂吧, 然后导致蓝环转不满
也可能是蓝环转满的设置时间太长了
TODO: 从蓝环 or 眼动仪入手, 让注视打点的使用体验变好, 不干扰注意力
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

# 采样点: (t_ms, x, y); t_ms 不是注视时长，是"这个采样点被采集的时刻"(时间戳), 
# x/y 为视频像素坐标(而不是屏幕坐标, 所以同一个注视点落在狗的鼻子上，小屏和全屏映射出来的视频像素坐标是同一个值)
@dataclass(frozen=True)
class GazeSample:
    """一个 gaze 采样点: 采集时刻(毫秒) + 位置(视频像素坐标)

    t_ms 是时间戳(瞬时点), 不是注视时长 —— 时长由窗口首尾 t_ms 之差算出。
    x/y 为视频像素坐标(屏幕归一化 -> 视频像素的转换由调用方完成)。
    frozen=True: 采样点创建后不可改, 与原来元组的语义一致。
    """
    t_ms: float
    x: float
    y: float

@dataclass
class Fixation:
    """一个注视段: 起止时间(毫秒)、质心位置(视频像素)、采样点数"""
    start_ms: float
    end_ms: float
    x: float
    y: float
    n_points: int

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms

# _dispersion是离散度的意思
# 这个函数计算一个采样点窗口的离散度(dispersion)——即窗口内所有注视点在空间上"散得有多开"
def _dispersion(window: Sequence[GazeSample]) -> float:
    # 这个实现的时间复杂度是O(n^2), (每加一个点都对整个窗口重新求 max/min)
    # 对几百上千个采样点没问题，但如果采样率很高、注视很长，TODO 可以改用增量维护 min/max 的方式来优化
    xs = [p.x for p in window]
    ys = [p.y for p in window]
    return max(max(xs) - min(xs), max(ys) - min(ys)) # 返回的x_range与y_range中的最大者


def detect_fixations(samples: Sequence[GazeSample],
                     min_duration_ms: float = 150.0,
                     dispersion_px: float = 35.0) -> List[Fixation]:
    """
    samlpe: 采样点序列，每个点是 (t_ms, x, y)(时间戳毫秒、x/y 像素坐标)
    min_duration_ms: 最短注视时长，低于此值的点群不算注视
    dispersion_px: 离散度阈值，窗口内点的最大跨度上限

    I-DT 注视检测: samples 按时间升序, 返回注视段列表(时间升序)
    这个函数仅用于分支D(回看 CSV 重算):数据是完整的——整个 CSV 已经解析成一个全量采样序列，
    一次性交给 detect_fixations, 它从头到尾扫一遍，返回注视段列表
    TODO: 这个函数的时间复杂度为O(n^2), 有办法优化到O(n), 但是暂时为了可读性, 先不改动
    """
    fixations: List[Fixation] = []

    start, n = 0, len(samples)
    while start < n:
        end = start + 1

        while end < n and _dispersion(samples[start:end + 1]) <= dispersion_px:
            end += 1
        window = samples[start:end] # 一个时间窗内的采样点
        duration = window[-1].t_ms - window[0].t_ms
        if duration >= min_duration_ms and len(window) >= 2:
            cx = sum(p.x for p in window) / len(window) # cx is centroid x, 为质心横坐标
            cy = sum(p.y for p in window) / len(window) # cy is centroid y, 为质心纵坐标
            fixations.append(Fixation(start_ms=window[0].t_ms,
                          end_ms=window[-1].t_ms,
                          x=cx, y=cy, n_points=len(window))) # 记录下来一个注视段
        start = end # 从导致超标的点(或下一个未归类点)设置窗口, 保证推进
    return fixations


def distraction_samples(samples: Sequence[GazeSample],
                        fixations: Sequence[Fixation],
                        min_gap_ms: float = 80.0) -> List[GazeSample]:
    """
    这个函数是detect_fixations的"补集"操作: 注视检测找出了用户认真在看的片段，
    而这个函数把剩下的点挑出来——即用户看了但"没看进去"的位置，作为下游提示(prompt)的负样本

    取不属于任何注视段的采样点(distraction/saccade, sacccade类似于REM, 眼球突然转到一个地方, 也可以被翻译为扫视/眼球跳动)
    当发生saccade时, 采样器仍然在工作, 假设saccade持续了200ms 
    我们的Tobii Pro Fusion采样频率最高可以调到250Hz, 这会使得在屏幕上留下50个采样点
    并且他们大致沿一条线密集分布(待验证), 如果不加处理全部作为负样本:
    * 数量爆炸, 转提示时负点数量远超正点
    * 信息冗余, 相邻16ms的两个点几乎在同一位置, 标注价值相同
    所以用min_gap_ms 来做抽样稀疏, saccade路径上每80ms最多保留1个点,
    相当于把密集的轨迹采样成稀疏的"路标"

    并且这个函数输出负点这件事儿是可开可关的, 只要distraction_label=None,
    走神点全部丢弃, 只出注视段的正点; 传0(默认), 则distraction/saccade会被转为负点

    并且这个函数只用于分支D(CSV 用于重新计算正负点), 不会用于分支B(蓝环)
    """
    intervals = [(f.start_ms, f.end_ms) for f in fixations] # 得到所有注视的区间

    def _in_fixation(t: float) -> bool:
        return any(a <= t <= b for a, b in intervals) # 判断时间戳t在不在任何一个注视区间内

    out: List[GazeSample] = [] # 结果列表, 用于收集走神点
    last_t = None # 上一个用于被收录为走神点的时间戳, 初始为空
    for s in samples:
        if _in_fixation(s.t_ms):
            # 在注视区间内, 跳过
            continue
        if last_t is None or s.t_ms - last_t >= min_gap_ms:
            # 如果在非注视区间, 且距离上一个走神点的时间戳大于min_gap_ms, 被收集为注释点
            out.append(s)
            last_t = s.t_ms
    return out






