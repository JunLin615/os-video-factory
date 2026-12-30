---
name: track-c5-bench
description: IP5（实验台与器件选型，c5_a）v3 产线。用于三平台独立制作、三引擎实验台装配、音频先行合成、动态复核与发布包验收。
---

# IP5｜实验台与器件选型产线（Track C5）

> 本产线面向高校光学硕博生、实验室搭光路的人和一线光电工程师，讲**实验台装调办法、光机器件选型和可量化的测量检查**。严禁在公开脚本、字幕或简介中泄露真人的真实姓名、毕业院校与履历。

## 一、5 类长期可做的选题方向

题库保存在 [data/backlogs/c5_backlog.yaml](../../data/backlogs/c5_backlog.yaml)，按 5 类轮换：
1. **光路装调与测量**：双同轴光阑加功率计测准直、两面反射镜近远分离调共轴、单模光纤耦合排查、剪切干涉仪看准直、光斑周期漂移排查。
2. **光学元件选型**：PBS 透射端和反射端消光比差异、消色差双合透镜装反的影响、介质膜与金属膜反射镜怎么选、二向色镜倾角偏移、窄带滤光片蓝移、零级与多级波片温漂。
3. **光机结构与台面安装**：不锈钢与铝合金支杆热膨胀和刚度差异、镜架锁紧螺钉导致光斑偏移、笼式系统与立柱各自适用场景、压圈拧太紧压坏镜片面形。
4. **激光功率测量与安全**：光电二极管和热电堆探头量程与烧毁风险、相机测光斑的衰减片顺序与饱和失真、连续光与飞秒脉冲的损伤阈值差异、实验安全红线（严禁徒手对光或直视光束）。
5. **实验台规划与采购**：光机件预算占比、公英制螺纹核对、俯视图孔位干涉排查。

## 二、三平台独立制作

每题默认做三版。主协调者分别定稿口播和标题，各平台独立安排拍摄顺序和动画。时长随内容调整，三版都用暗场 Studio 路径追踪，保留发光光束的层次。平台键直接传给 `core.assets.c5_bench` 的 `platform`，与 [人设配置](../../config/personas/c5_a.yaml) 保持一致。

| 平台 | 成片 | 画面和讲法 |
|---|---|---|
| 抖音 `douyin` | 1080×1920，30fps，约 50–85 秒 | 深炭黑 `#0D1012`、荧光绿 `#5CF29B`。先给观众看故障现象，近景演示调节动作和读数变化。 |
| B 站 `bilibili` | 1920×1080，30fps，约 2–4 分钟 | 深蓝灰 `#0F1A28`、工程蓝 `#58B8FF`。横向展开光路，右侧留测量曲线，讲清步骤、单位、误差和适用条件。 |
| 视频号 `weixin_channels` | 1080×1920，30fps，约 60–100 秒 | 深石墨工业风 `#141817`、暖琥珀金 `#E2B05E`、暖白字 `#F5F2EB`。突出器件结构和采购验收时要核对的规格。 |

## 三、先定音频，再按词切拍

1. **分工隔离**。主协调者遵循 [human-narration](../human-narration/SKILL.md)，按真人聊天模式定稿，保留自然助词，核实螺纹、希腊字母、小数和百分数的读法。整篇或长段连贯合成，优先保留百炼原生逐字时间戳，缺失时按停顿谷对齐。禁止逐拍调用 TTS。Codex / 渲染智能体只接收定稿音频和时间轴做 3D 渲染、字幕排布和剪辑，严禁擅自撰写或改写口播。发现问题交回主协调者，换音频后重排时间轴。
2. **黄金 2 秒 / 5 秒**。0–2 秒直接点出实验场景和核心器件或技术，首帧展示主体，不卖关子、不藏主题。2–5 秒给出真实物理现象或直接反差，让观众看到调节前后的光斑、偏振或仪表读数。
3. **前 10 秒至少切 3 拍，每拍 2.5–3.8 秒**。首拍就让器件动作或读数发生变化，避免静止全景。可按 0、3.0、6.3、9.8 秒附近的词起点依次展示故障、调节、测量反馈。全片约 **3–5 秒一拍**，长句和连续实验可跨拍。
4. 统一用 [core.render.director.build_captions](../../core/render/director.py) 断字幕。切拍 `starts` 和字幕 `captions` 独立编排，均为从 0 开始严格递增的词序号。每帧用 `director.at(t)` 取起始词序号、拍内进度和字幕。
5. 仅在确实使用光学追迹的 **1–2 个核心拍**淡字标注“使用 os-optics 绘制”。不全程挂标，不在口播末尾硬插介绍。音频结束时 `at(t)` 返回 `None`，收住最后一个实验画面，**无 DOI 尾帧**。画面和复用音频都显式传 `tail=0.6`，防止回到默认两秒。

```python
import json
from pathlib import Path
from core.render.director import Director, build_captions, build_storyboard, verify_audio_sync

words = json.loads(Path(timeline).read_bytes())["words"]
director = Director(timeline, starts, build_captions(words))
director.encode(frame, picture, size=(profile.width, profile.height), fps=30, tail=0.6)
director.mux(picture, final, tail=0.6, target_lufs=profile.lufs)
```

## 四、三引擎与实验台证据

- [os_studio](../../core/assets/os_studio.py) 的 `engine("optics" | "mech" | "render")` 先查对应 `OS_*_BIN`，再查 PATH 和开发仓库。每题每平台使用独立工作目录。先以 `trace(project, out)` 运行 **os-optics**，在装有 `os_render` 的解释器中用 `os_render.optics.adapt` 取得场景。记录光源、波长、偏振、入射角和对照条件。分清实测、规格书、模型计算和教学示意，不能从光束亮度倒推功率。
- 用 [core.assets.c5_bench](../../core/assets/c5_bench.py) 调 **os-mech**。每个生成器返回 Studio 对象列表，用 `objects.extend(...)` 叠加，按实例给唯一 `name`。尺寸用 mm，台面为 Z=0，光轴沿 +X。用 `breadboard_tile` 重复铺 25 mm 孔距的 M6 瓦片，配 `post_stack`（`alloy="steel"` 或 `"aluminum"`）、`lens_cell` 和 `beam_dump`。用 `waveplate_mount` 的 `bond="single"/"air"/"cemented"` 比较单片、空气隙和胶合，`section=True` 显示剖面。示意间隙经过放大，螺纹省略，实际选型以图纸为准。
- `style={"body": metal(...), "trim": metal(...)}` 可覆盖金属材质，透射件用 `glass`。每个部件建模一次，用 `pose`、`axis_x` 的浮点矩阵和 timeline 的 `patch` 驱动刚体，角度用弧度。用 **os-render Studio** 的 `studio(scene, camera, timeline, out, size=...)` 渲染，按实际底片尺寸 `project(cam, point, (w, h))` 对齐光束和标注，正交 `span` 对应画面高度。源素材短边至少 720 像素，优先 1080 像素。横竖版分别构图，核对入射、折转和出射都在画内。
- 规格和仪器面板用 Pillow 超采样绘制。把同一拍的进度传给动作和面板，随口播核对数值、单位与来源。`spec_card(headers, rows, progress, key_cell=(行, 列))` 按行扫过，行列从零计且不含表头。`polar_ellipse(progress, phase_deg, temperature_c)` 按等振幅模型绘制，温度和相位由题目模型提供。`meter_readout(samples, progress, duration_s=..., unit="mW")` 输入等时间隔采样，漏光百分数用 `unit="%"`。读数与游标共用插值。不得把示意曲线写成实测记录。
- 禁止用静态图慢放大凑时长。刚体、指针和光斑轨迹保留浮点坐标，采用超采样或亚像素图层合成，避免逐帧取整慢爬。面板只承担证据和读数，器件与光路过程用三维实拍或渲染呈现。

## 五、终验、封面与分发

### 每版必交五份终验文件

以最终编码并混音的 MP4 为准。重新编码后重做终验，缺项或未通过时先返修。

1. `motion.json` 保存 [motion.audit](../../core/quality_gate/motion.py) 的 `audit(final, director.cuts)` 逐拍结果。默认 4 Hz，阈值 0.008。竖屏取高度 24%–72%，横屏取宽度 7%–93%、高度 14%–80%。主体偏离时传 `crop="crop=宽:高:x:y"` 复核，不把仪表拍放进 `paper` 豁免。没有有效动态或连续低变化超过 4 秒就返修。逐帧检查主体边缘或质心，排除跳变、停帧、回退和仅靠运镜、噪声或字幕通过的情况。
2. `sync.json` 保存 `verify_audio_sync(final, director.audio)` 的完整结果。用 5 ms RMS 包络互相关比对成片和原始定稿音频。公共函数允许 ±15 ms，**C5 终验须同时满足 `passed` 为真、相关系数 ≥ 0.98、`offset_ms == 0`**。有偏移先查混音、时间戳和补静音环节。
3. `storyboard.jpg` 用 `build_storyboard(final, director.cuts, Path(final).with_name("storyboard.jpg"))` 生成。核对返回的 `frames` 等于 `len(director.cuts) - 1`，按拍号和中点时间逐格看构图、遮挡、字幕和读数，再回放检查动作与口播同步。
4. `verified.json` 记录实测分辨率、帧率、帧数、时长、响度、峰值、0.6 秒静音尾段、总拍数、动态通过数与音频偏移。
5. `acceptance.json` 逐项记录开场、节奏、全拍复核、字幕、物理证据、同步、尾段、封面和发布字段的验收结果，附问题拍号及最终结论。保留五份文件供内部追溯。

### 封面独立构图

依照 [publish-kit](../publish-kit/SKILL.md) 和 [平台字段](../../config/platforms.yaml)，逐版核对成片、出处、标题、描述、标签和封面。保留原稿署名和声明。每条成片旁写独立 `publish_kit.json`，媒体路径相对该文件。封面大字尽量 12 字以内，按词换行，同样执行[全局禁词](../../config/banned_phrases.yaml)，禁用“值不值”等短视频话术。

- 抖音保留 9:16 主封面，另做 3:4 的 `cover_3x4.png`（1080×1440）。按主页网格重排主体、读数和标题，避开右侧和底部按钮。
- 视频号短标题单行 6–16 字。保留 9:16 主封面，另做 6:7 的 `cover_6x7.png`（1080×1260）。按转发卡片重新安排视角、留白和字号。两平台的副封面都必须独立构图排版，分别登记到 `alt_cover_files`，禁止直接硬裁或拉伸 9:16 主图。
- B 站 16:9 封面将 3D 主体的背景边缘用渐变蒙版羽化，平滑过渡到深色底板，保持器件轮廓清楚。缩到列表大小检查，读数避开右下角时长。标题和分区必填，章节时间核对最终成片。

### 发布包与分发

逐条检查后再打包。输入目录与输出目录分开，`dispatch_ready` 使用新目录或空目录。

```sh
osvf check-publish-kit ready/clip/publish_kit.json
osvf bundle-publish-kit ready --out dispatch_ready
```

从 `dispatch_ready/00_总发布清单.md` 逐条核对视频 ID、平台、成片、主副封面和可复制文案。收到分发指令后，对接 `opensci-distribute`，按指定名单和顺序预览，每人打一个阶段 ZIP。上传后核验回执、文件清单和下载响应，逐人交付 opensci-lab.com 国内直链、保留前导零的 6 位提取码和到期时间。只要求本地打包时不上传。

## 六、第 11–20 题分阶段验收

**1 题试跑 → 3 题扩试 → 批量**。从题库中选择 `v3_remake_pending`，保留前十题的 `v2_dispatched` 记录。

1. 先用第 11 题跑通三平台，逐版验收波片剖面、偏振轨迹、口播同步、尾帧、五份终验文件和各比例封面。
2. 再选 3 题覆盖支杆或镜架、功率测量、台面规划。复查跨题复用、读数单位、横屏投影和发布包。发现共性问题先修底座，再复验受影响版本。
3. 前两阶段通过后再批量制作余题。按题和平台保留时间线、场景参数、动态报告与发布包，逐条验收。禁止用临时波次脚本绕开质检。
