"""
纯逻辑, 无 Qt 依赖(只用 csv 标准库), 可单独测试， 本文件负责用于离线回看的文件读写, 三个函数对应三件事
load_gaze_csv: 把 CSV 文件读进来, 变成统一的采样点序列(GazeSample 列表) —— 用于分支C和分支D
save_gaze_csv: 把首看录制的采样缓冲写回 CSV, 且实现无损往返 --
用 save_gaze_csv 写出的文件，再用 load_gaze_csv 读回来，得到的采样点序列和写入前一模一样(时间、坐标都不失真)
to_prompt_file: 把注视段/走神点转成 与 VideoPromptFile(服务端的格式)同构的dict -- 只有分支D用, 输出直接喂服务端的load_prompt_file

数据流水线概要

使用数据
1. load_gaze_csv
Tobii 导出 CSV  ->  采样点序列
文件(磁盘)        内存里的 List[GazeSample]

2. to_prompt_file
采样点序列  ->  VideoPromptFile 同构 dict
中间还存在一段由fixation.py处理的流程: 采样序列先经 detect_fixations 炼成注视段, distraction_samples 提取走神点
然后 to_prompt_file 把它们转成服务端认识的格式(VideoPromptFile)
Tobii 导出 CSV -> 采样点序列 -> VideoPromptFile 同构 dict

存储数据
3. save_gaze_csv
首看录制的列表(GazeRecorder 的 List[GazeSample], 存在内存) -> CSV文件(磁盘)
写出的格式刻意对齐 load_gaze_csv 的解析规则(列名精确命中候选, 时间写秒, 坐标写视频像素)

宽容解析(列名大小写不敏感, 先精确匹配再包含匹配):
TODO: 现在由于不太知道Tobii Lab和Tobii Tracker Manager导出的结果所用的单位, 所以只能时间列同时有ms和s, 
坐标列要看整列才能知道是知道到底是直接的像素坐标还是归一化的坐标
- 时间列: 列名自带单位(_ms=毫秒 / _s=秒), 单位精确判定, 不靠猜数值单位
    · timestamp_ms / recording timestamp -> 毫秒
    · timestamp_s / media time / timestamp -> 秒(兼容旧自录文件)
- 坐标列: gaze point x/y, gaze x/y, x, y
自动识别(仅坐标系, 启发式, 转换结果请用画布预览确认):
- 全部落 [0,1] 视为归一化坐标(乘视频宽高), 否则视为视频像素坐标
- Tobii 部分导出在表头标注坐标类型(如 [px] 后缀), 见代码中 TODO

因为时间紧, 所以就只能处理A/B分支了, 下面的docstring没来得及写完, 此外C/D分支业务逻辑比较复杂
所以就只能先在GazeSystem/TODO.md中记录下来
对齐假设: 记录起点 = 视频第 0 帧(播放与记录同时开始);
有 media time 列时优先用它(Pro Lab 的视频刺激导出自带媒体时间)
"""