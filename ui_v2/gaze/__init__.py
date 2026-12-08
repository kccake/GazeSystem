"""眼动数据处理包: 这个包只管眼动数据的采集与加工
即眼动数据的进入,数据的清洗 ,以及确定打点的位置(最近有限点均值)

==================== 解耦纪律(画布, gaze/包, 页面各管一件事) ====================

画布只管画(平滑、轨迹都是视觉):
    注视光标的 EMA 平滑、渐隐轨迹, 都是纯显示状态, 住在 widgets/canvas.py
    里, 不参与任何业务; 改交互手感(平滑系数/轨迹时长)只碰 canvas

gaze/ 包只管数据(数据从哪来、怎么炼, 不关心画出来是什么样):
    按模块分工, 离线页与流式页各取所需, 没有谁是"全都要"的:

    fixation.py     I-DT 注视检测 + 走神点提取 —— 共享数学内核
                    · 离线回放: 处理整段录制数据(批式)
                    · 在线: DwellConfirmer 用同一判定的在线版本
    
    gaze_file.py    Tobii CSV -> 采样点 -> VideoPromptFile —— 离线回放专用
                    流式没有"事先录好的数据", 不经过本模块

    live.py         实时链路专用: 确认打点的落点取值(最近有效点均值)
                    离线回放不经过它(有完整数据, 直接 I-DT 更准)
    
    tobii_source.py 实时数据源(真机 Tobii Pro Fusion, SDK 缺失优雅降级, 保证SDK缺失时, 整个 UI 照常能用，只是眼动入口不可用)
    mock_source.py  实时数据源(鼠标模拟, 开发与演示)
                    两者接口一致(gaze_ready 信号 + start/stop),
                    页面按可用性互换, 接线代码零改动
    
    改落点算法只碰 live.py, 换数据源只碰页面接线处, 与画布互不干扰          

==================== 调用链路(左为数据, 括号内为经手模块) ====================
触发器: 键盘(你决定) / I-DT(算法决定); 数据来源: 实时 gaze / 录下来的 CSV
首看(实时眼动; 流式页一期只有分支 A, 离线页 A/B 都有):
    分支 A · 键盘确认:
        gaze_ready(tobii_source/mock_source)
          -> canvas 光标
          -> RecentGazeFilter(live.py: 取真实落点)
          -> Enter / Backspace -> worker.add_point
    
    分支 B · I-DT 蓝环:
        gaze_ready
          -> DwellConfirmer(live.py: 在线 I-DT, 注视成立判定)
          -> canvas 光标外圈进度环(灰 -> 蓝, 可视化注视时长)
          -> 环转满自动打点(离域重武装防连发) -> worker.add_point
    并行录制(A/B 任一期间后台进行):
        gaze_ready -> GazeRecorder(live.py 采样缓冲)
          -> save_gaze_csv(gaze_file.py) -> CSV 文件(首看结束时落盘)

回看(导入 CSV, 离线页):
    分支 C · CSV 用于画图(不算点):
            CSV -> load_gaze_csv(gaze_file.py: 只解析采样点)
            -> GazeReplaySource(replay_source.py: 按视频时间轴重放, 驱动光标)
            -> Enter / Backspace -> worker.add_point(点 100% 来自键盘)
    分支 D · CSV 用于重新计算正负点(不画图, 纯算):
        CSV -> load_gaze_csv
          -> detect_fixations + distraction_samples(fixation.py: 批式 I-DT)
          -> to_prompt_file(gaze_file.py: VideoPromptFile dict)
          -> gaze_panel 预览审核(先审后发) -> load_prompt_file -> submit

===============================================================
安全导入:
    fixation.py / gaze_file.py / live.py 是纯逻辑(无 Qt, 可单测),
    本文件直接 re-export;
    tobii_source.py / mock_source.py / replay_source.py 依赖 PySide6
    (tobii_source 另依赖 tobii-research), 不在这里 re-export,
    页面按需 from .tobii_source import ...,
    保证无 Qt/无 SDK 的环境(如服务器侧单测)也能 import 这个包
"""

from .fixation import Fixation, GazeSample, detect_fixations, distraction_samples
# from .gaze_file import load_gaze_csv, to_prompt_file   推迟(C/D+录制)

__all__ = ["Fixation", "GazeSample", "detect_fixations", "distraction_samples",
           # "load_gaze_csv", "save_gaze_csv", "to_prompt_file",  # 推迟(C/D+录制)
           ]