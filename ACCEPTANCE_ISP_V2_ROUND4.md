# SIGMA ISP Studio 第四轮复验

2026-12-13 · main 4490661 含本地未提交修改。第三轮验收单之后未发现新的源码或测试文件变动。当前工作树不通过。原返工单 ACCEPTANCE_ISP_V2_ROUND3.md 仍适用。

## 新增回归样例，建议优先写成自动测试

1. 用 benchmarks.make("identity").to_text() 生成 17³ LUT，通过 /api/cube 上传。CPU 单线程，/api/fit 设 adam=100、lbfgs=20、input_space 和 source_output 均为 rec709-gamma24、color_matrix=off、isp_output=srgb-g22。
2. 用返回的 hw 调用 /api/export-sd，源输入 rec709-gamma24/off，交付输入 rec709/gamma24/off，override_metadata=true。解出同一 ZIP 中的 cube 和 JFT。
3. 对 checker.chart() 的 72 个点，参考侧执行 sampler.cube_input 后直接应用最终 cube，硬件侧用 JFT payload 反解参数运行 isp_numpy.code_rgb。各裁至 0…1，经 lab709 求逐点 ΔE76。均值经 jft_codec.match_percent 得协议分数。
4. 实测 JFT 头部均值 3.12，JFC1 Match 69%。复算均值 0.04318，协议取整后为 100%。该百分数仅用于核对协议。测试应比较同次产物与复算值，避免写死拟合结果。保留默认 sRGB 原色与 Gamma 2.2 目标。修正 fitter/exporting.py 中对已烘焙目标重复应用源编码的问题。

## 其他复测

- 固定 identity_hardware，2.4→2.2 均值写入 24.73，复算 27.68。反向写入 36.17，复算 33.41。两者色卡均不一致。同编码 2.4 对照均为 30.58，色卡一致。
- 强制覆盖 2.2 标签为 2.4 仍生成 camera 包，上游 author_settings 拒绝。非对称 DOMAIN_MAX 1 2 4 的中点仍在 Studio 得到 (0.5,0.5,0.5)，上游得到 (0.5,0.25,0.125)。
- fit --export-sd 追加 --hash-name 仍报 datadir 未定义，追加 --package camera 仍误拒绝无标签同编码样例。前端静态检查仍固定提示已导出 SD 卡包。
- pytest 定向运行 tests/test_v2r2*.py、tests/test_v2_server_outputs.py、tests/test_v2_looks.py，26 通过。git diff --check 通过。本次未跑全量、浏览器和真机测试。
