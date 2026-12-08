"""
整个应用共享的上下文, 功能: 管理客户端连接(Sam3Client) + 连接状态 + 心跳保活

整个App共享一个AppContext实例, 各页面通过它拿client, 读连接状态, 不用各自管理连接
AppContext继承的是 QObject 而不是 QThread, 它不负责处理问题, 只是个状态持有者 + 调度者
住在UI线程里, 它管的"状态机"很简单, 只有两个状态: connected/disconnected

核心设计纪律: 一切网络调用都经run_api走worker线程, UI线程永不阻塞;
连接状态的读取(connected属性)是纯内存操作, 随时可用.

连接状态机 (disconnected <-> connected):
- 用户点击"连接" -> connect_to(url)立即发起一次探测:
    成功 -> 进入 connected, 启动 5 秒一次的心跳定时探测;
    失败 -> 停留 disconnected, 首页经 probe_failed 信号获得反馈
- 已连接时心跳失败 -> 降级回 disconnected, 切换为 10 秒一次的慢速重试
  后端恢复后下一次重试成功, 自动回到 connected, 全程无需用户干预

页面侧的用法约定:
- 读 connected 属性或监听 connection_changed 信号感知状态
- 断线时自行禁用交互控件, 恢复时自行启用
- 不弹窗、不卡页面 —— 断线视为常态而非异常, 静默降级 + 状态栏提示即可
"""


from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QObject, QTimer, Signal

from GazeSystem.api.client import Sam3Client

from .workers import run_api

_HEARTBEAT_MS = 5000   # 已连接时的心跳间隔
_RETRY_MS = 10000      # 断线后的重试间隔


class AppContext(QObject):
    """持有 Sam3Client / 连接状态 / 最近一次模型状态, 状态变化经 signal 通知"""

    connection_changed = Signal(bool)
    status_message = Signal(str) # 供状态栏显示
    probe_started = Signal() # 发起一次探测(首页显示"连接中")
    probe_failed = Signal(str) # 探测失败(首页连接反馈用)

    def __init__(self, server_url: str = "http://127.0.0.1:8000", parent=None):
        super().__init__(parent)
        self._server_url = server_url # server_url这个属性可以通过配置文件或者启动参数传入, 也可以用UI输入
        self.client: Sam3Client = Sam3Client(server_url)
        self.connected: bool = False
        self.last_status: Optional[dict] = None  # 最近一次 /model/status 结果

        # 是已经发出去, 还没收到回复的探测请求用_probe_inflight这个属性来登记
        # None -> 没有探测发出
        # 登记了某个client, 代表正在探测的是这个client
        self._probe_inflight: Optional[Sam3Client] = None
        self._timer = QTimer(self) # 创建一个Qt定时器, ta是心跳的闹钟, AppContext销毁时, 这个定时器自动跟着销毁
        self._timer.timeout.connect(self._probe) # 接线, 定时器到时间发出一次信号, 自动调用一次self._probe, 发起一次探测

    @property # 这个装饰器可以将方法伪装成一个属性, 保证能够满足只读, 并且这个写法还是很好用的,甚至可以用@property.setter去做校验
    def server_url(self) -> str:
        return self._server_url

    # ---------------- 用户动作(给UI的home_page调用) ----------------
    def connect_server(self, url: str) -> None:
        """切换/确认地址并立即探测一次(结果异步, 经信号通知)"""
        self._server_url = url
        self.client = Sam3Client(url)
        self._probe()

    def disconnect_server(self) -> None:
        """主动断开: 停心跳/重试定时器, 状态置 disconnected。"""
        self._timer.stop()
        self._set_connected(False)

    def probe_now(self) -> None:
        """手动触发一次探测(断线重试期间等不及时用)"""
        self._probe()

    # ---------------- 探测 ----------------
    def _probe(self) -> None:
        if self._probe_inflight is not None:
            return  # 只允许有一个探测, 防止探测堆积
        client = self.client # 这次探测的是这个client
        self._probe_inflight = client # 登记: 正在探测这个client(守卫靠它生效)
        self.probe_started.emit() # 通知UI首页正在连接(emit返回None, 不能当赋值用)
        # 把on_ok和on_err两个lambda函数和对应的succeeded和failed信号绑定起来, 
        # 并且由于是回调函数, 所以会在得到信号时, 调用_probe_done告知UI线程
        run_api(client.model_status,
                on_ok=lambda st: self._probe_done(client, st, None),
                on_err=lambda msg: self._probe_done(client, None, msg),
                parent=self)
    
    def _probe_done(self, client: Sam3Client, status: Optional[dict],
                    err: Optional[str]) -> None:
        """
        client: 发出探测对应的client, client间的区分主要是url不同
        status: 成功时为服务器返回的状态字典, 失败时为None
        err: 成功时为None, 失败时为错误信息字符串
        """
        self._probe_inflight = None # 不管结果如何, 先把正在探测的给设置为None
        if client is not self.client:
            return  # 探测期间地址已切换, 旧结果作废
        if err is None:
            self.last_status = status # 把服务器返回的状态存到last_status
            self._set_connected(True) # 设置为已连接
            self._timer.start(_HEARTBEAT_MS) # 重置心跳的计时器
        else:
            was_connected = self.connected # 先记下失败前的状态, 用来区分时连接掉线后的一次失败还是一直在失败
            self._set_connected(False)
            self.probe_failed.emit(err) # 把错误原因发给UI首页
            if was_connected:
                self.status_message.emit("与服务器失去连接, 每 10s 自动重试…")
            self._timer.start(_RETRY_MS) # 切成10s的慢速连接重试

    def _set_connected(self, ok: bool) -> None:
        # 用于更改connected属性的动作函数
        if self.connected != ok:
            self.connected = ok
            self.connection_changed.emit(ok)


