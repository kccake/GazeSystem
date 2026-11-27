"""
后台线程封装: 一次性HTTP调用(ApiCallWorker) + 视频WS会话驱动(VideoSessionWorker)

设计纪律(v2 沿用 v1 并经受过考验的不变式):
- UI线程: 永不直接发送网络请求, 只管展示和收集用户操作, 调用 push_frame(), add_point() 这类方法后立即返回,
从不等待网络, 界面因此不会卡死, 保证视频播放流畅(我们的application本质还是一个视频播放器)
- 后台线程(Worker): 唯一可以碰网络的地方。队列(命令的数据结构)保证命令一条接着一条串行执行, 
网络慢、 服务端报错都只影响后台
两者的连接: 一边是queue.Queue(UI -> 后台, 传命令), 一边是Qt Signal(后台 -> UI, 传结果)
两边互相不知道对方的存在细节, 只知道消息
"""


from __future__ import annotations # 解决前向引用的问题

from os import close
import queue
from typing import Callable, Optional

# Qt框架分为很多的模块(QtWidgets, QtGUI, QtCore)
# QtWidgets 界面空间: 按钮, 文本框, 窗口等
# QtGUI 绘图, 字体, 图片, 颜色(这个我不是太理解, 先放在这吧)
# QtCore 与界面无关的基础设施: 线程, 定时器, 信号机制, 时间循环, 容器类
# QThread是一个后台执行线程的封装, Signal是信号与槽中的信号
# (槽订阅了信号, 当信号发出时, 订阅过的函数会在合适的时候调用), 因为不能让线程直接操作线程, 这是很危险的行为
from PySide6.QtCore import QThread, Signal
from opentelemetry import propagate
from pytest import fail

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


# 队列条目类型
# VideoSessionWorker中将用户发出的操作消息以队列存储, 而这些消息分为以下4种类别
_KIND_PUSH = "push_frame" # 推视频帧
_KIND_CMD = "cmd" # 用户的各种编辑操作, add_point, add_box, clear_group等
_KIND_SUBMIT = "submit" # 用户标注满意后点"传播", 让服务端把带标注的帧的结果推算到整段视频
_KIND_STOP = "stop" # 停机哨兵, 主循环渠道它就break, 然后进入finally关闭WebSocket通道, 发closed, 保证队列排在它前面的命令都正常执行完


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
    failed = Signal(str)
    closed = Signal()

    def __init__(self, client: Sam3Client, session_id: str, parent=None):
        super().__init__(parent)
        self._client = client # 传入的API层 Client实例
        self._session_id = session_id # 这次视频会话的ID
        self._channel = None  # worker 线程持有; cancel() 可跨线程直接调
        self._queue: queue.Queue = queue.Queue() # 命令队列
        self._stopping = False

    # ---------------- 公共方法(UI 线程调用, 入队即返回) ----------------
    def push_frame(self, pil_image) -> None:
        """
        流式的推帧函数: 队列里未执行的旧推帧直接丢弃, 
        这个设计是根据%stride来完成的, 但是存在的问题是当stride=1时, 会把流的输入自动压到对应服务端的吞吐速度的fps
        但是这个设计没有很设计的到拥塞控制, 这也是后面要去优化的(已经提交到github上了, 但是还没有同意)
        """
    