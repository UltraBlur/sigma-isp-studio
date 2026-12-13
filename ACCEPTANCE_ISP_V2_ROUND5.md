# Round 3 修改落地后复验（第五轮）

2026-12-13，main 4490661 加本地修改。已确认本次代码和 Round 3 执行报告均已更新。原单所列具体复现通过。新增 P0 限制 fp 输入范围的相机交付。保持 sRGB 原色与纯 Gamma 2.2 默认目标。

## 实际拟合与回读

17³ identity，输入 rec709-gamma24，矩阵 off，unit，Adam 100、LBFGS 20，Torch 单线程。从 ZIP 解出最终 cube 与 JFT payload，用原生 72 色独立求协议 ΔE76。三组头部均值、P95、最大值按两位小数对齐，48 个色块半片及 Match 全部一致。

| 源→目标 | 包 | 头部三项 | 复算均值 | Match |
|---|---|---|---|---|
| 2.4→2.2 | studio 34³ | 0.04 / 0.10 / 0.15 | 0.04318 | 100% |
| 2.2→2.4 | studio 68³ | 0.05 / 0.10 / 0.18 | 0.05095 | 99% |
| 2.4→2.4 | camera 17³ | 0.05 / 0.12 / 0.14 | 0.05052 | 99% |

第四轮 69% 的错误已消失。协议取整后 100% 仍有残差。非对称 DOMAIN、冲突标签、尺寸拦截、CLI 两条导出路径、批量包及前端提示静态测试通过。

## P0 · fp 输入范围未计入拟合和交付评分

1. 用 benchmarks.make("identity").to_text() 上传，按上表第三行调用 /api/fit。保留同一份 hw，两次调用 /api/export-sd。源输入 rec709-gamma24/off，交付 rec709/gamma24/off，override_metadata=true，分别设置 input_range 为 unit、fp。
2. 两次均返回 camera，后者带 _fp.JFT。读 ZIP 的 cube 原始字节 raw，用上游 fp_range.fp(fp_range.head_word(raw), 0) 判断，分别为 False、True。按上游 fpSup/fpSup/lut/jft.py 第 588 行，True 时先执行 fp_range.finish(raw, "gamma24").encode()，再由上游 Cube.parse 读取。0.5 灰从 0.5 变为 0.15025062。
3. 用 sampler.cube_input(checker.chart(), "rec709-gamma24", "off") 作为上述 LUT 输入。硬件侧用 JFT payload 反解参数调用 isp_numpy.code_rgb。两侧裁至 0…1，分别经 lab709 后逐点求欧氏距离和均值，用 jft_codec.match_percent 换算。unit 写入和复算均为 99%。fp 写入均值 0.05、99%，按上游有效目标复算 46.58689、0%。这是软件对同一 payload 的比较，未实测相机重建后的结果。

### 修复与验收

- server/app.py 的 FitRequest 缺少 input_range。web/app.js 切换范围只刷新路径。fitter/exporting.py 的 score_delivery 直接评价原文件，camera_compat 仅检查解析和标签，遗漏上游应用范围后的数值。_fp 文件名不能证明评分目标一致。
- 短期先拦截实际触发 fp 重映射且尚未验证等效的相机交付。明确 camera 请求返回 409，auto 降级 Studio 并写明原因。不得将原分数标作相机有效分数。
- 完整修复应统一拟合、预览、缓存、批量、Web 和 CLI 使用的有效输入变换。按最终文件、实际 gamma 和上游适用条件决定是否重映射，避免对自带非单位范围或 1D shaper 的文件重复处理。更改有效范围时使旧拟合与评分失效。保持交付原始文件和上游求值副本分离。
- 新增 unit/fp 成对测试，覆盖 Gamma 2.4、Linear shaper、非单位 DOMAIN、1D+3D。用独立上游 finish 复算并核对头部、色卡、Match 和包类型。

## 验证范围

pytest -o addopts= -q -rs tests/test_v2r*.py tests/test_v2_server_outputs.py tests/test_v2_looks.py 共 51 通过。node --check web/app.js 和 git diff --check 通过。test_sd_export_zip 在 Chromium 启动时因 macOS MachPort 权限失败，未进入页面。未跑全量或真机测试。
