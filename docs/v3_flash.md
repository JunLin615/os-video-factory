# FLASH 竖屏复拍

在仓库根目录运行。旧版 VideoScript / HTML 流程继续保留。v3 入口用 Python 全帧回调，独立控制字幕、物理状态、论文图和镜头切换。

## 环境和输入

- 以 OS_OPTICS_BIN、OS_MECH_BIN、OS_RENDER_BIN 指向本机可执行文件。Studio 需支持 CUDA、OptiX 和 precision 的 os-render 0.3.3，成片脚本使用 NVENC。
- 用能导入 os_render.optics、Pillow、NumPy、PyMuPDF、imageio-ffmpeg 的 Python 执行下列模块。可用渲染器虚拟环境，缺少的可选包见 scripts/flash_requirements.txt。Windows 字体使用微软雅黑粗体和 Bahnschrift。
- artifacts/v3_benchmark_flash/ 下放 audio/timeline.json、其 audio_path 对应的 WAV 和 paper/ 下的已发表 PDF。所有脚本离线运行。不要把其他录音放到 voice.wav，该文件是原声可读副本的可选覆盖路径。

## 顺序

1. `python -m scripts.flash_studio` 构建光学追迹和机械网格，保存 Studio 请求、回执与姿态帧。首次使用 os-optics project example 的单透镜作为入射段，随后读取 project.json。arm、mirror、loss 分别缓存 31、25、25 个离散姿态。修改装配后先移走对应输出目录及 .list，修改处方后也要移走 trace。
2. `python -m scripts.flash_v3 preview` 预览。检查逐字数组的词序号、字幕断句和 PDF 页码。换论文或音频时重新编排 cues 和 subs。
3. `python -m scripts.flash_v3` 渲染 picture.mp4 和封面，再用原声双遍标准化生成 final_v3.mp4。仅换原声运行 `uv run python -m scripts.flash_remux`，只需要项目基础依赖。
4. `python -m scripts.flash_review` 从成片抽取 24 张全帧和 3 × 4 张主体特写，并输出 motion.json。每秒采样四次，避开字幕和片头栏，在相邻帧尝试小幅平移与缩放配准。无有效动态或连续低变化超过四秒时失败。论文图另查高亮。噪声、快速运镜也可能产生残差，仍需人工对照审片图。

## 科学范围

首页标题的 10 MHz 与正文局部峰值 31 MHz 口径不同。Fig. 1 展示实际系统的柱面镜与扫描器，Fig. 2 展示聚焦，Fig. 3 展示扫描时序，Fig. 4 展示时空取舍，Fig. 5 展示多平面结果。原图经裁切和标注，来源为 Shibukawa 等，Nature Communications 15, 2926 (2024)，DOI 10.1038/s41467-024-47009-w，CC BY 4.0。

台面为教学装配。入射光束采用追迹光线，扫描镜之后用反射方向与线照明示意合成。镜片单元与开孔台面来自 os-mech，立柱、微镜、吸光筒由渲染几何构建。微镜和扫描镜用 timeline 矩阵驱动，未调用机械动力学求解。光束颜色和能量条不表示实测光谱或定量效率。三维寻址和复场散斑为程序动画，不复现论文的传输矩阵数据。
