# SIGMA ISP Studio v2 验收单

2026-12-13 · 按 HANDOFF_ISP_ACCURACY.md v2 验收 · main 4490661 加当前未提交工作树

**结论为退回补做。** 可保留已通过的模块。暂不发布为 Gamma 2.2 版本，暂不将新版拟合升为默认。此文件只记录审查与复测，未代改产品代码。执行顺序建议为 A → B → C → D → E。每项补失败用例，再修改实现。

## A　阻塞｜M6.5 缺失

提交的 artifacts/HANDOFF_ISP_ACCURACY_REPORT.md 自述只覆盖 M7 至 M10。实际 FitRequest 不含 source_output / isp_output，传入 isp_output=srgb-g22 被忽略。core/isp_torch.py:131、core/isp_numpy.py:71、fitter/evaluation.py:190–199 仍按 2.4 解码。web/shaders/sigma_isp.frag:254–256、285–289 仍做旧幂次变换。web/app.js:2822、5305–5307、5393–5395 使用旧参考。

独立灰阶探针显示，0.5 中灰经当前 lab709 得 L*=50.6244，纯 2.2 参考为 53.7755。按现有 shader 公式，0.5 在 sRGB 原色 Viewer 会变为 0.469465，目标应为 0.5。这是代码和数值核对，未测屏幕。

- [ ] 按 M6.5 贯通源编码、拟合输出、CLI、API、预设、直套、损失、离散评分、Viewer、诊断和回执。拒绝不支持的编码，避免无声忽略。
- [ ] 仅上游兼容分支和明确的旧项目沿用 2.4。保留输入 Gamma、标准 sRGB 分段解码、C Oracle 及原生协议。不要全局替换常数。
- [ ] 重跑 M6.5 灰阶和彩色向量。工具实际接受交接文件中的 --source-output 和 --isp-output 后再提交 2.2 报告。

## B　阻塞｜评分和源身份

1. web/app.js:3692–3695、3720、3729、4904、5071。结果卡和保存 Look 使用 info.stats.match，协议面板和提示使用 evaluation.protocol.match。使用下文网页参数，hue-twist 返回训练 75%、协议 85%。同一结果只允许协议值标 Match。编辑、切换源及设置后清理旧卡片和缓存。历史未验证分数不继续展示为有效。
2. fitter/cli.py:302–358 的 export-sd 直接复制 parsed.stats 和 parsed.chart。独立复现时分别构造 2³ 全黑及全白 cube，固定 synth.identity_hardware、rec709-gamma24、off。先用全黑基准生成带评分 JFT，再给 export-sd 传全白 cube。命令成功，导出的头部仍为黑目标的 (42.05, 103.13, 129.80)，JFC1 也与黑目标逐项相同。白目标应约为 (81.39, 99.73, 107.05)。需校验源及变换，换源时拒绝或显式重算。覆盖 --hash-name、缺源、手调重导和旧 JFT。现有同源测试不能识别该缺陷。
3. server/app.py:687–700、1116、1166。无源时默认有评分导出已拒绝，显式无评分路径实测返回 stats=(0,0,0)、chart=None。批量 Look 直接走无评分路径。上游存在从零统计推得 100% 的风险，尚未验证 fp L 实际显示。不能仅靠 README 警告。为有源 Look 保存可验证关联并重算；无源路径按 M7.4 实测，无法排除假满分时提供独立预设或硬件参数文件，避免不经选择的零占位导出。

## C　阻塞｜实际拟合与基准不一致

复现方式为使用 FastAPI TestClient 向 /api/fit 提交 fitter.benchmarks.make 对应源。固定 rec709-gamma24 输入、standard、seed 302、Adam 150、L-BFGS 40、PyTorch 单线程。独立取 sampler.validation_set(seed=1302)，按当前 2.4 模型用最终 payload 与 sampler.target_lab 逐点计算。此集合与部分训练样本重叠，只用来复现现有选择逻辑。

| LUT | 模式 | 选择集均值 | P95 | 最大值 | 训练 Match / 协议 Match |
|---|---|---:|---:|---:|---|
| hue-twist | legacy v1 | 1.4577 | 5.0410 | 30.2266 | 81 / 83 |
| hue-twist | balanced 网页默认 v1 | 1.4983 | 5.2483 | 24.3877 | 75 / 85 |
| hue-twist | balanced 显式 v2 | 1.6005 | 5.0188 | 23.1806 | 73 / 82 |
| saturated | legacy v1 | 0.8319 | 2.3319 | 20.9870 | 90 / 90 |
| saturated | balanced 显式 v2 | 0.3404 | 1.2950 | 4.9207 | 95 / 96 |

- [ ] web/app.js:3670–3683 未传 objective_version。server/app.py:293 和 fitter/cli.py:394 默认 v1，tools/bench_accuracy.py:192 对新模式用 v2。统一配置解析与回执，允许显式覆盖，同配置比较 payload 哈希。
- [ ] fitter/optimizer.py:427–435、465–481 以训练集加权平均 ΔE00 精修和选优，未沿用 v2 的平方项、CVaR、灰轴及肤色项。使用同一定义，验证 NumPy 与 Torch 在真实候选上的排序。
- [ ] 仅基准工具调用 acceptance。hue-twist 新版均值 1.6005 高于允许值 1.5306，实际 API 仍返回该候选。把同输出设定下的独立选择与旧基线回退接入实际 fit，返回请求模式、最终模式、各项通过状态和回退原因。fitter/acceptance.py:50 将通用 P95 误用为 0.05 / 10%，按要求改为 0.02 / 5%，仅超白和灰轴保留宽阈值。
- [ ] fitter/sampler.py:359、507 和 fitter/evaluation.py:190 共用 checker.chart()。balanced 中所谓验证色卡 72/72 已参与训练，选择集 4232 行中 79 行与训练集完全相同。将色卡 ΔE00 标为色卡指标，另构建独立验证，检查索引/场景与 RGB 重叠。重做 2.2 实验，单独报告超白和实拍 P95。旧报告 saturated 实拍 P95 从 0.9467 升至 adaptive 5.6084，需要解释并处理。此实拍数字取自交付报告，未重新跑 DNG。

## D　高优先级｜异步与内存

- [ ] web/app.js 中 fitSeq 只在开始下一次 runFit 时增加，换 LUT、加载 Look、修改变换时旧响应仍可能覆盖新状态。以延迟请求模拟 A 拟合中切换到 B，断言 A 不可写入 B 的硬件表、状态或导出源。hardwareFingerprint 需包含源、变换和输出配置。
- [ ] server/app.py:642–646 先把整张 RAW 转 float64 再抽样。6344×9536×3×8 字节约 1.35 GiB 临时数组。先在原数组上选行，再转 float64，并测峰值内存。

## E　回归与已通过部分

运行 .venv/bin/python -m pytest -o addopts= -q -rs，208 通过、5 跳过、2 失败、10 错误。12 个浏览器用例均在 Chromium 启动阶段遭遇 macOS MachPortRendezvousServer bootstrap_check_in 权限错误，未进入页面。5 个用例缺固件镜像。git diff --check 通过。

已确认原生 Q20 色卡、带真实源的 Web JFT 非零评分与导入、AP0/AP1 相关测试、校准线性灰阶测试、缓存和采样单测有进展。浏览器、真机、物理屏幕 EOTF 未验收。

- [ ] 在可运行 WebGL2 的环境重跑。tests/test_m4_webgl_e2e.py 的 SD 测试依赖前一个用例的页面状态，前例重载 JFT 会清除源绑定。改为各测试独立准备目标，分别覆盖有源和无源。旧 2.4 画面断言仅用于兼容模式。
- [ ] 复验交付应含失败转通过的用例、全量结果、真实配置、同源跨入口一致性、回退示例和新的 2.2 分组误差。保留原始测试结果，勿将环境阻塞标成通过。
