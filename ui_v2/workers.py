"""
后台线程封装: 一次性HTTP调用(ApiCallWorker) + 视频WS会话驱动(VideoSessionWorker)

设计纪律(v2 沿用 v1 并经受过考验的不变式):
- UI线程: 永不直接发送网络请求, 只管展示和收集用户操作, 调用 push_frame(), add_point() 这类方法后立即返回,
从不等待网络, 界面因此不会卡死, 保证视频播放流畅(我们的application本质还是一个视频播放器)
- 后台线程(Worker): 唯一可以碰网络的地方。队列(命令的数据结构)保证命令一条接着一条串行执行, 
网络慢、 服务端报错都只影响后台
两者的连接: 一边是queue.Queue(UI -> 后台, 传命令), 一边是Qt Signal(后台 -> UI, 传结果)
两边互相不知道对方的存在细节, 只知道消息

v2 相比 v1 的变化:
1. UI传的消息用dataclass(PushFrame/Submit/Command/Stop)封装, 替代 tuple + 种类字符串:
   字段名自解释, 缺字段在构造时就炸, IDE 可跳转可重构
2. PushFrame 携带显式 frame_idx(新协议要求): 帧号由UI按源视频帧序编号,
   worker 只负责运输; 合并丢弃不再导致帧号分叉
3. 
"""


from __future__ import annotations # 解决前向引用的问题

from collections import deque
from concurrent.futures import thread
from os import close
from dataclasses import dataclass, field
import threading
from typing import Callable, Deque, Optional, Union
from unittest import result

from PIL import Image

# Qt框架分为很多的模块(QtWidgets, QtGUI, QtCore)
# QtWidgets 界面空间: 按钮, 文本框, 窗口等
# QtGUI 绘图, 字体, 图片, 颜色(这个我不是太理解, 先放在这吧)
# QtCore 与界面无关的基础设施: 线程, 定时器, 信号机制, 时间循环, 容器类
# QThread是一个后台执行线程的封装, Signal是信号与槽中的信号
# (槽订阅了信号, 当信号发出时, 订阅过的函数会在合适的时候调用), 因为不能让线程直接操作线程, 这是很危险的行为
from PySide6.QtCore import QThread, Signal


from GazeSystem.api.client import Sam3Client # API层的客户端


class ApiCallWorker(QThread):
    """
    一次性后台调用(HTTP): run里执行fn(*args, **kwargs)
    在Client-Server架构里, 客户端发的每个HTTP请求(查询状态, 获取数据, 提交表单,etc)都叫做一次API Call(API调用)
    Worker则是多线程编程里的一个经典命名模式: 指那种"领一个任务, 默默在后台干完, 交回结果"的角色
    与UI线程相对, Worker在后台跟网络, 磁盘这些慢速资源打交道

    引入Worker线程来包装API函数, 是为了把慢速的网络请求移除UI线程, 保证界面流畅; 而Worker用信号与槽回传结果, 是因为
    跨线程不能直接接触UI对象--信号槽式Qt提供的安全通道, 顺带实现了"发请求"和"处理结果"两段代码的解耦 
    """

    # Signal是一个类, Signal(str)是声明这个实例要携带什么类型的数据
    # Signal不能在__init__里临时创建, 只能在类定义处声明
    # 因为Qt需要在类创建的时候(不是实例创建时)就完成信号的注册和元信息的生成
    succeeded = Signal(object) # fn返回值
    failed = Signal(str) # str(异常)

    def __init__(self, fn: Callable, args: tuple = (),
                 kwargs: Optional[dict] = None, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs or {}

    def run(self) -> None:
        try:
            self.succeeded.emit(self._fn(*self._args, **self._kwargs))
        except Exception as e:
            self.failed.emit(str(e)) # 后台调用出现错误,将信号返回给UI, 不让后台线程因错误结束时当哑巴不向UI返回消息


# 持有运行中的worker引用, 防止被GC回收(finished后释放)
_active_workers:set = set()


def run_api(fn: Callable, *args, on_ok=None, on_err=None, parent=None,
            **kwargs) -> ApiCallWorker:
    """
    创建并启动一次性 API 调用 worker, 连接回调后返回该 worker.
    on_ok和on_err都是回调函数(callback function), 用on命名是时间驱动编程的命名习惯, on_X读作"当X发生时"
    worker.succeeded.connect(on_ok)是令on_ok订阅succeeded这个信号, 也就是告诉Qt:"这个信号发出时, 请调用这个函数"
    """
    worker = ApiCallWorker(fn, args, kwargs, parent=parent) # 创建一个worker实例, 这个时候还没有申请线程
    if on_ok is not None:
        worker.succeeded.connect(on_ok)
    if on_err is not None:
        worker.failed.connect(on_err)
    _active_workers.add(worker) # 将worker实例加入到_active_workers中记录
    worker.finished.connect(lambda: _active_workers.discard(worker)) # 当worker线程结束时, 将该worker线程从_active_workers中移除
    worker.start() # 向OS申请创建1个线程, 然后在新线程里调用worker.run(), start()立即返回
    return worker # 将worker返回给调用方, 在这里是UI线程


# 队列工作项类型

@dataclass(frozen=True) # frozen的含义是, 实例在创建后, 字段只读, 防止出现worker线程读到一般半, UI线程改字段的情况
class PushFrame:
    """流式推帧: 图像 + 显式帧号(页面按源视频帧序编号, worker 不编号)"""
    image: Image.Image
    frame_idx: int

@dataclass(frozen=True)
class Submit:
    # 用户标注满意后点"传播", 让服务端把带标注的帧的结果推算到整段视频(None = 服务端默认)
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    num_frames: Optional[int] = None


@dataclass(frozen=True)
class Command:
    """普通命令(用户的各种编辑操作, add_point, add_box, clear_group等): 映射到 VideoChannel 里的同名方法"""
    action: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

@dataclass(frozen=True)
class Stop:
    """
    停止哨兵, 没有任何字段, 只是有这类消息用于判断即可
    工作队列见到它就break, 然后进入finally关闭WebSocket通道, 发closed, 保证队列排在它前面的命令都正常执行完
    """
    pass

WorkItem = Union[PushFrame, Submit, Command, Stop]

class _WorkQueue:
    """
    _WorkQueue本身是不负责执行命令, 只是负责记录消息
    真正的执行在VideoSessionWorker.run()里: 取出工作项 → isinstance 分发channel.push_frame()/getattr(channel, action) ...
    队列和执行是完全分离的
    工作队列(deque + Condition): 队列里未执行的推帧全部丢弃, 只保留最新的一条, 并且会计数累计丢弃了多少帧
    UI可以显示"跳过N帧" or 用于诊断"网络慢时丢帧有多严重"
    """

    def __init__(self):
        self._items: Deque[WorkItem] = deque() # 用于装工作项的双端队列
        # 条件变量, UI与后台线程是一对生产者和消费者, 围绕deque协作,
        # 如果队列为空, 消费者怎么办, naive的方法就是定时轮询, 但是会浪费CPU
        # 用条件变量, 就可以让消费者先睡眠, 此时生产者可以进行正常的生产, 放完之后notify()消费者
        self._cond = threading.Condition() 
        self.local_dropped_total: int = 0 # 丢弃的推帧计数器

    def put(self, item: WorkItem) -> int:
        """入队: PushFrame 触发合并(丢弃未执行的旧推帧留最新),
        其余类型严格 FIFO. 返回 worker 侧累计丢弃数(供 local_dropped 上报)"""
        with self._cond:
            if isinstance(item, PushFrame):
                kept: list[WorkItem] = [it for it in self._items 
                                        if not isinstance(it, PushFrame)] # 留下不是PushFrame的消息
                self.local_dropped_total += len(self._items) - len(kept)
                kept.append(item)
                self._items = deque(kept) # 将_items重新赋值
            else:
                self._items.append(item)
            self._cond.notify()
            return self.local_dropped_total

    def get(self, timeout: float) -> Optional[WorkItem]:
        with self._cond:
            if not self._items:
                self._cond.wait(timeout) # 消费者如果没有东西可以消费, 则休眠等待生产者notify()
        return self._items.popleft() if self._items else None


def _is_fatal(exc: Exception) -> bool:
    """连接级致命错误(WS 连接断开等)判定; 服务端业务错误(ApiError)不算"""
    mod = type(exc).__module__ # 得到这个Exception属于哪个模块
    return mod.startswith("websocket") or isinstance(exc, (OSError, EOFError))


class VideoSessionWorker(QThread):
    """
    视频WebSocket通道驱动器(一个视频会话一个实例)
    UI线程调下面的公共方法(内部入队串行执行), 后台线程/服务端产生的结果用Signal通知到UI线程
    """

    frame_result = Signal(dict) # push_frame的结果事件(含mask_images: {gid: PIL.Image})
    command_result = Signal(str, dict) # (action名, 结果事件)
    propagate_event = Signal(dict) # submit 事件流 (propagate_start/prompts_applied/keyframe/propagate_done/cancelled)
    local_dropped = Signal(int) # worker 侧合并丢弃累计(本地丢弃的记录)
    failed = Signal(str) # 错误消息, 如果出现服务端出现错误, failed负责把消息发给UI线程
    closed = Signal() # 服务端关闭的消息, 也需要推给UI线程

    def __init__(self, client: Sam3Client, session_id: str, parent=None):
        super().__init__(parent)
        self._client = client # 传入的API层 Client实例
        self._session_id = session_id # 这次视频会话的ID
        # _channel是这个视频会话的WebSocket通道对象(api/client.py里的VideoChannel)
        # 所有和服务端的实际通信(推帧, 加点, submit, cancel)最终都是它在发消息
        # "持有": 正常情况下, 只有worker线程能用这个通道, 所有push_frame/add_point/submit 都在 run() 的主循环里执行
        # UI线程如果想用通道和服务端通信, 只能走队列_WorkQueue
        # 但是设计的时候还是留了个口子, cancel()可以跨线程直接调用, 也就是说它不用进入队列, UI线程拿到通道之后直接调用
        # cancel可以插队的原因or使用场景: 传播正在跑，用户点了"取消"。此时 worker 线程正堵在 submit 的事件流里(for ev in channel.submit(...)，每帧等服务端吐事件)
        # 如果 cancel 也走队列，它会排在队列里等 submit 跑完才执行——传播都结束了才取消，等于没取消。所以 cancel 必须绕过队列，立刻把取消命令发到服务端
        # 这样做安全的原因: 通道底层是 websockets.sync，它的文档保证：一个线程阻塞 recv 的同时，另一个线程可以并发 send
        # worker 线程正在 recv（等传播事件），UI 线程的 cancel() 只是 send 一条 JSON——一收一发不冲突
        self._channel = None  # worker 线程持有; cancel() 可跨线程直接调
        self._queue = _WorkQueue()
        # Stop是在Submit之前起作用, 一旦进入submit, 就会进入for循环, 收服务端传上来的进度事件, 
        # 无法用Stop叫停, 所以就要用_stopping这个信号来在点了传播之后, 也能实现退出
        self._stopping = False

    # ---------------- 公共方法(供UI 线程调用, 入队即返回) ----------------
    # 只能这么定义了, 没有什么太优雅的写法, 无论是动态代理(不便于调试)还是通用写成一个command(这样还是把方法封装比较好)
    def push_frame(self, pil_image, frame_idx) -> None:
        """
        流式的推帧函数: 队列里未执行的旧推帧直接丢弃, 
        这个设计是根据%stride来完成的, 但是存在的问题是当stride=1时, 会把流的输入自动压到对应服务端的吞吐速度的fps
        但是这个设计没有很设计的到拥塞控制, 这也是后面要去优化的(已经提交到github上了, 但是还没有同意)
        """
        total = self._queue.put(PushFrame(pil_image, frame_idx))
        self.local_dropped.emit(total)

    def add_point(self, group_id, x, y, label, frame_idx) -> None:
        self._queue.put(Command("add_point", (group_id, x, y, label, frame_idx)))

    def add_box(self, group_id, x1, y1, x2, y2, frame_idx) -> None:
        self._queue.put(Command("add_box", (group_id, x1, y1, x2, y2, frame_idx)))

    def delete_point(self, group_id, frame_idx, point_index=-1) -> None:
        self._queue.put(Command("delete_point", (group_id, frame_idx, point_index)))

    def clear_box(self, group_id, frame_idx) -> None:
        # box用clear是因为1个组只能有1个box
        self._queue.put(Command("clear_box", (group_id, frame_idx)))

    def clear_group(self, group_id) -> None:
        self._queue.put(Command("clear_group", (group_id,)))

    def load_prompt_file(self, file_data, merge_mode="append") -> None:
        self._queue.put(Command("load_prompt_file", (file_data, merge_mode)))

    def get_frame(self, frame_idx, compute_if_missing=False) -> None:
        # 查询某帧的掩码结果, compute_if_missing=True会进行补算
        self._queue.put(Command("get_frame", (frame_idx, compute_if_missing)))

    def reset(self) -> None:
        # 清掉所有追踪状态，但保留已入库的帧——流式场景下"重来一次分割，不用重推视频"
        self._queue.put(Command("reset"))

    def submit(self, start_frame=None, end_frame=None, num_frames=None) -> None:
        self._queue.put(Submit(start_frame, end_frame, num_frames))

    def cancel(self) -> None:
        """请求取消传播: 直接调 channel.cancel()(不入队, client.py 保证线程安全), worker还是活着的"""
        ch = self._channel # 这个self._channel在run的时候进行初始化
        if ch is not None:
            try:
                ch.cancel()
            except Exception:
                pass  # 通道已坏时取消无意义, 错误会经 failed/事件流反映

    def shutdown(self) -> None:
        """
        置停止标志 + 入队哨兵; run 结束时 close channel 并且发送 closed给UI线程
        调用完这个之后worker就废了, 不能再用来发送任何命令, 要用就得新建一个
        """
        self._stopping = True
        self._queue.put(Stop())

    # ---------------- worker 线程运行 ----------------
    def run(self) -> None:
        try:
            channel = self._client.open_video(self._session_id)
        except Exception as e:  # 连接失败: failed + closed 并结束
            self.failed.emit(str(e))
            self.closed.emit()
            return
        self._channel = channel # 成功连接WebSocket的channel
        try:
            while not self._stopping:
                item = self._queue.get(timeout=0.1)
                if item is None:
                    continue
                if isinstance(item, Stop): # 如果是在队列中, 还没有进入Submit的终止Worker线程
                    break
                try:
                    if isinstance(item, PushFrame):
                        # 阻塞等结果, channel.push_frame()不是"把帧扔进网络就返回", 而是要worker线程卡在这一行
                        # 等待WS的服务端算出结果返回还能继续
                        # 这样可以完成限制发送速度, 完成流量控制
                        self.frame_result.emit(
                            channel.push_frame(item.image, frame_idx=item.frame_idx) # 这里Pylance弹报错是因为api/client.py没有改
                        )
                    elif isinstance(item, Command):
                        # 从VideoChannel对象里用item.action这个str得到对应的方法, 并将item的args和kwargs里输入进去
                        result = getattr(channel, item.action)(*item.args, **item.kwargs) # 将数据形式的调用还原成真正的调用
                        self.command_result.emit(item.action, result) # 将command_result返回给UI线程
                    elif isinstance(item, Submit):
                        # 用一个生成器来向UI线程返回结果(因为传播会陆陆续续的返回结果, 所以用生成器迭代), 生成器结束则传播结束
                        for ev in channel.submit(start_frame=item.start_frame,
                                                 end_frame=item.end_frame,
                                                 num_frames=item.num_frames):
                            # ev is short for event
                            self.propagate_event.emit(ev)
                            if self._stopping:
                                break
                except Exception as e: # 单条命令出错, 报告给UI之后继续循环; 如果是连接出现错误, 则直接退出
                    self.failed.emit(str(e))
                    if _is_fatal(e):
                        break
        finally:
            # finally关键字: 配合try使用, 不管try块里发生了什么(正常跑完, break跳出, 异常炸了) -- finally块都能保证执行

            # cancel()在底层的实现是靠self._channel判断WebSocket通道在不在
            # 线程退出, 第一件事把引用清掉, 之后UI再调cancel(), 读到None就知道没有东西可以取消了
            # 不会对一个正在关闭的连接乱操作. 先改状态, 再做清理, 这样才安全
            self._channel = None

            try:
                channel.close() # 关闭WebSocket连接
            except Exception:
                pass
            self.closed.emit() # 通知UI, Worker线程结束工作了

