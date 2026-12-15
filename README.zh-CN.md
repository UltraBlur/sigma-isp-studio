# SIGMA ISP Studio

[English](README.md)

一个给 **SIGMA fp L（固件 3.02）** 用的电脑端调色和 LUT 转换工具，配合 [fpLSup](https://github.com/kxms/fplsup) 使用。

> **说明：目前只在 SIGMA fp L（3.02）上开发和实测过，没有考虑也没有测试 SIGMA fp。**

## 界面预览

**主工作台**

![SIGMA ISP Studio 主工作台](artifacts/studio-stress-butterfly.png)

**顶部实时 Look 画廊与对比栏**（支持原厂模式与本地风格库实时缩略图，单击载入、点 `REF` 设为对比基准，支持 `sRGB (2.2)` / `P3 (2.2)` Viewer 色彩管理）

![顶部实时 Look 画廊](artifacts/screenshots/look-gallery.png)

**综合压力测试图 + Butterfly 镜像比对**（原比例 `2W×H` 左右对称展开，同样支持并排双屏、左右/上下划像）

![综合压力测试图与 Butterfly 镜像比对](artifacts/screenshots/butterfly-compare.png)

**24 节点 CEQ 色相均衡器**（支持极坐标色环与横向 Hue vs X 双视图，实时监测色相步长防止折叠）

![24 节点 CEQ 调色面板](artifacts/screenshots/ceq-panels.png)

**实时示波器**（RGB 直方图 + Parade/RGB/Luma 波形图 + Rec.709 矢量示波器）

![实时示波器](artifacts/screenshots/scopes.png)

## 为什么做这个

SIGMA fp L 机内并没有真正的 3D LUT 硬件，fpSup / fpLSup 实际是把 `.cube` 拟合为相机 ISP 的几组参数表（双 3×3 矩阵、RGB 曲线、YCMAT、CKNEE、24 节点 CEQ、YGAM）。

在机内直接转 `.cube` 算力有限，也不太好直观看到哪里有色偏或饱和度丢失。这个工具把同一套 ISP 管线搬到了电脑上：

- **拟合 `.cube`**：在电脑上用 ΔE2000 拟合，比机内算得更细，导出的 `.JFT` 和 `.cube` 拷进 SD 卡后相机直接识别，不用再在机内重转。
- **直接手调 ISP**：网页里实时看画面、直方图、波形图和矢量示波器，可以直接改矩阵、曲线、24 色 CEQ 等参数，导出就能上机。
- **对比原厂色彩模式**：如果你本地有自己解包的 fp L 3.02 固件镜像，可以直接读出 16 种原厂色彩模式（Standard、Teal & Orange、Powder Blue 等），在网页里和自己的 LUT 做划像、并排双屏或 Butterfly 镜像比对，也可以在原厂基础上微调导出。

## 使用前准备（必看）

原厂 SIGMA fp L 固件本身**不支持**加载自定义 LUT，本工具导出的 `.cube` / `.JFT` 文件必须配合 **[kxms/fplsup](https://github.com/kxms/fplsup)** 使用。

在上机之前，请先完成以下前置操作：

1. 确认相机固件为 **SIGMA fp L 3.02**。
2. 前往 **[kxms/fplsup](https://github.com/kxms/fplsup)** 仓库，按照该仓库的说明完成 SD 卡上的 `fplsup` 部署（本工具只负责电脑端拟合、调色和导出 LUT，不包含也不负责安装机内程序）。
3. 插卡开机，确认相机里能正常打开 `系统 → fpSup → LUT Manager` 后，再把本工具导出的文件拷进 SD 卡对应目录即可。

## 准备环境

需要 Python 3.12、Clang，以及同级目录下的只读参考仓库（用来做 C 参考校验和 fp L 表格检查）：

```text
FPL_SUP/
├── fpSup/              # https://github.com/ijigen/fpSup
├── fplsup/             # https://github.com/kxms/fplsup
└── sigma-isp-studio/
```

安装依赖：

```sh
cd sigma-isp-studio
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy torch pytest fastapi uvicorn \
    python-multipart rawpy pillow httpx playwright
.venv/bin/python -m playwright install chromium
```

## 启动和使用

启动网页版：

```sh
.venv/bin/python -m server --port 8792
```

浏览器打开 `http://127.0.0.1:8792` 就能用。

如果需要加载原厂色彩模式对比或模拟原厂 Contrast，启动前指定本地解包的 fp L 3.02 镜像路径（本仓库不包含任何官方固件文件）：

```sh
FPL_MAIN=/path/to/MAIN_c0000000.bin FPL_DATA=/path/to/DATA_c2f06a00.bin \
  .venv/bin/python -m server --port 8792
```

命令行也可以直接转 `.cube`：

```sh
.venv/bin/python -m fitter.cli inspect look.cube
.venv/bin/python -m fitter.cli fit look.cube -o out/ --report --export-sd SD/
```

### 导出后怎么放进 SD 卡

在网页点「导出 SD 包（ZIP）」或「导出全部风格到 SD」，解压后会得到 `fpSup/LUT/*.cube` 和 `fpSup/LUTDATA/*.JFT`。

把这两个文件夹里的文件**分别拷进** SD 卡对应的 `fpSup/LUT/` 和 `fpSup/LUTDATA/` 目录即可（**不要**直接把整个 `fpSup` 文件夹拖过去替换，会把卡里原来的程序文件覆盖掉）。插卡开机进 `系统 → fpSup → LUT Manager` 开启就能用。

### 输出编码（M6.5）

`FPSUP_INPUT_RANGE` 属于有效输入变换：设为 `fp` 时，相机把普通 0..1 三维 LUT 按该 gamma 的 fp 范围读取（Gamma 2.4 下 0.5 灰变为 0.15025061），Linear 则经 4096 点 shaper。Studio 在拟合、预览、交付评分、批量导出、CLI 与网页中使用同一有效变换（`--input-range`、保存风格的 `source_config.fit_input_range`）；交付的 `.cube` 保持原文件，只有求值副本被重映射。若交付发生重映射而参考拟合用的是另一范围，绝不当作相机有效分数：`auto` 输出 `studio/` 并写入诚实的有效头部，显式 `camera` 返回 409。

网页**只交付 Rec.709 / Gamma 2.4**（相机契约）：拟合输出固定，已移除 2.2 交付选项；点「导出交付包」直接得到 `fpSup/LUT/*.cube` + 可被 fp L 直接加载的 CAM1 `fpSup/LUTDATA/*.JFT`。2.2 作者的 LUT 仍可交付——把「源 LUT 输出」选为 `srgb-g22`，软件按 8e-4 预算烘焙到 2.4。Camera Linear 标为 **Rec.709 + Linear**（相机菜单同款），不再错标成 2.4。API/CLI 仍保留 2.2 作为显式选项，用于留档/兼容。

2.2 交付是 **Studio 包**（`studio/<name>.cube` + 按交付定义评分的 `.JFT`），不是相机自动重建包；相机作者契约只接受 Rec.709 / Gamma 2.4 输出。包类型由服务端对最终字节做上游 `cube.py` + `library.author_settings` 解析后决定：细化到 65³ 以上、超过 16 MiB 或声明 2.2 都会拒绝（显式 `camera` 返回 409，`auto` 降级为 `studio/` 并记录原因）。

新建拟合默认 **sRGB 原色、D65、纯 Gamma 2.2**（`srgb-g22`）；`rec709-gamma24` 和标准分段 `srgb` 仍可显式选择，旧 2.4 路径保留 C 对齐测试。源 LUT 输出与 ISP 输出分开（`--source-output` / `--isp-output`，网页有对应选择器），709/2.4 源只转换一次。Viewer 目标为纯 2.2，画布标签为 `srgb` 或 `display-p3`；Viewer 不参与拟合和导出。数值探针与 2.2 精度表见 `artifacts/ACCEPTANCE_ISP_V2_REPORT.md`。

### 评分与采样（M7–M9）

每次导出都由同一个评价服务对照**相机原生 72 点 Q20 色卡**打分（`core/checker.py`，SHA-256 固定），不再拿自己的输出当目标：

- **协议分**：ΔE76 均值 / P95（`d[67] + 0.45 (d[68] − d[67])`）/ 最大值，以及机内 `match`，写进 `.JFT` 文件头；
- **验证分**：ΔE00 均值 / P95 / P99 / 最大值，另按 EV 分组和超白分组；
- **JFC1**：可选的 0 EV 24 色预览块，只做预览，不参与头部统计。

没有关联参考 LUT 的导出会被拒绝（HTTP 409，`target_status=no_reference_lut`）。确实需要时，可以走明确标注的「无评分导出（仅硬件参数）」：文件头统计为零占位，**机内会显示 100%，但那不代表准确度**。

采样模式（种子确定，可复现）：

```sh
# legacy = 旧 chart+dense 基线；balanced = 多分布通用训练；
# adaptive = balanced + 当前样图（需 --sample-image）
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile balanced --seed 302
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile adaptive \
  --sample-image library/samples/FPL00349.DNG
```

单张图实测：balanced 改善了常规片和饱和片，但极端 hue-twist LUT 反而退化，守门条件因此没有通过，默认仍保持 legacy。完整数据见 `artifacts/HANDOFF_ISP_ACCURACY_REPORT.md` 与 `artifacts/accuracy/`。

## 跑测试

```sh
.venv/bin/python -m pytest -v tests
```

## 版权与致谢

- 本项目基于 **GPL-3.0** 协议开源。
- ISP 硬件公式、`.JFT` 格式和色彩空间定义参考并依赖 [ijigen/fpSup](https://github.com/ijigen/fpSup)（GPL-3.0）。
- fp L 3.02 硬件表校验、原生 Contrast 与 TONE 逻辑参考 [kxms/fplsup](https://github.com/kxms/fplsup)（GPL-3.0）。
- 本项目为非官方工具，与 SIGMA Corporation 无关，使用前请自行备份 SD 卡。
