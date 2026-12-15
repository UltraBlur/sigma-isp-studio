# SIGMA ISP Studio

[![CI](https://github.com/UltraBlur/sigma-isp-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/UltraBlur/sigma-isp-studio/actions/workflows/ci.yml)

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

## 准备环境（快速开始）

需要 Python 3.12、Clang/GCC，以及同级目录下的两个只读参考仓库（用来做 C 参考校验和 fp L 表格检查）：

```sh
mkdir FPL_SUP && cd FPL_SUP
git clone https://github.com/ijigen/fpSup
git clone https://github.com/kxms/fplsup
git clone https://github.com/UltraBlur/sigma-isp-studio
cd sigma-isp-studio
```

```text
FPL_SUP/
├── fpSup/              # https://github.com/ijigen/fpSup
├── fplsup/             # https://github.com/kxms/fplsup
└── sigma-isp-studio/
```

如果 `fpSup/` 或 `fplsup/` 不在同级目录，可以通过环境变量 `FPSUP_DIR` 和 `FPLSUP_DIR` 指定路径：

```sh
export FPSUP_DIR=/path/to/fpSup
export FPLSUP_DIR=/path/to/fplsup
```

安装依赖：

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,raw,e2e]"
.venv/bin/python -m playwright install chromium
```

## 启动和使用

启动网页版（任选一种方式）：

```sh
.venv/bin/python -m server --port 8792
# 或使用安装的入口命令
.venv/bin/sigma-isp-web --port 8792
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

### 输出编码与相机交付

SD 卡导出只生成符合 SIGMA fp / fp L 相机契约的 **Rec.709 / Gamma 2.4** 相机包（`fpSup/LUT/*.cube` + CAM1 `fpSup/LUTDATA/*.JFT`）：

- **2.2 源 LUT**：把「源 LUT 输出」选为 `sRGB 2.2`，软件会自动将 2.2 烘焙到 2.4（上限 `65³`，符合相机与 16 MiB 限制）。
- **Camera Linear**：直接映射为相机菜单对应的 `Rec.709 + Linear`。
- **输入范围（`unit` / `fp`）**：拟合、预览、评分与导出保持同一套读取方式；交付 `.cube` 不改写原数据。
- **严格校验**：每次导出都会经过上游 `fpSup` 与 `fplsup` 导入器校验，不合规配置会直接报错说明原因，不再输出相机无法识别的包。
- **画布显示**：预览画布支持 `sRGB (2.2)` 与 `P3 (2.2)`，只影响屏幕显示，不参与拟合和导出。

### 评分与采样

每次导出都对照**相机原生 72 点 Q20 色卡**（`core/checker.py`）计算协议分（ΔE76 与机内 `Match %`）和验证分（ΔE00）。网页端固定采用 `balanced` 多分布采样 + `v2` 目标函数（加权 ΔE00² + 5% 尾部 CVaR + 灰轴/肤色项，seed `302`）；CLI 仍支持手动指定采样模式：

```sh
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile balanced --seed 302
.venv/bin/python -m fitter.cli fit look.cube -o out/ --profile adaptive \
  --sample-image library/samples/FPL00349.DNG
```

## 跑测试

```sh
.venv/bin/python -m pytest -v tests
```

## 版权与致谢

- 本项目基于 **GPL-3.0** 协议开源。
- ISP 硬件公式、`.JFT` 格式和色彩空间定义参考并依赖 [ijigen/fpSup](https://github.com/ijigen/fpSup)（GPL-3.0）。
- fp L 3.02 硬件表校验、原生 Contrast 与 TONE 逻辑参考 [kxms/fplsup](https://github.com/kxms/fplsup)（GPL-3.0）。
- 本项目为非官方工具，与 SIGMA Corporation 无关，使用前请自行备份 SD 卡。
