# SIGMA ISP Studio｜第三轮验收与返工单

2026-12-13 · main 4490661 加现有未提交工作树 · 对照 ACCEPTANCE_ISP_V2_ROUND2.md

**结论：部分通过，暂缓发布相机交付功能。** 默认 2.2 与历史 2.4 的区别继续保留。本轮复测只审查软件，未改变产品源码。以下 P0 优先于新增拟合功能。不要改动上游参考仓库。

## 通过或已改进的部分

- R1：实际从 ZIP 解出 2.2 cube 后重新上传到 /api/cube 返回 200。默认 2.2 交付进入 studio/。同输入定义、同为 2.4 的对照例进入 fpSup/。
- R2：扩展范围 0…2 的恒等 LUT 在 0.5 处输出 0.220427，理论 0.220398。纯 1D 恒等 LUT 输出 0.469465。均在约定 0.0008 误差内。非对称范围见下文。
- R3：无跨编码的对照例头部及 JFC1 正确。跨编码时仍存在重复转换。
- R4：标注 709/2.4 的 LUT，上传识别与不指定 source_output 的 API 拟合均返回 rec709-gamma24。新增 CLI 回归覆盖源声明。
- R5：代码已在输出切换时取消旧请求、清空分数并刷新原始参考，将 72 色标为原生色卡。浏览器实际画面待验。

## P0-1｜已烘焙的 LUT 在评分时被再次转换

复现用 17³ identity、synth.identity_hardware()、原生 72 色、输入 rec709-gamma24、矩阵 off、范围 unit。调用 /api/export-sd 后从 ZIP 读最终 cube 和 JFT。以下为协议 ΔE76 的均值 / P95 / 最大值，非 Studio ΔE00。刻意使用固定硬件表以隔离评分逻辑，数值不代表正常拟合精度。

| 源→目标 | JFT 写入 | 按最终 cube 独立复算 | JFC1 |
|---|---|---|---|
| 2.4→2.4 | 30.58 / 36.60 / 41.38 | 30.58 / 36.60 / 41.38 | 一致 |
| 2.4→2.2 | 24.73 / 30.45 / 33.63 | 27.68 / 33.37 / 37.58 | 不一致 |
| 2.2→2.4 | 36.17 / 43.61 / 48.53 | 33.41 / 40.16 / 45.04 | 不一致 |
| 纯 1D，2.4→2.2 | 24.73 / 30.45 / 33.63 | 27.68 / 33.37 / 37.58 | 不一致 |

对最终 LUT 码值额外做一次源→目标转换后，三个错误案例均重现了实际头部。错误位于评价链，未发现上述普通 cube 像素本身被编码两次。

- 定位：fitter/exporting.py 的 score_delivery 第 69–81 行。原始和交付两次评价都传入同一 source_output，但交付文件已由 bake_output_encoding 转成 isp_output。
- 修复：原始目标用原始源编码。交付目标使用最终字节的有效编码，已烘焙为目标时直接取值。未声明、用户覆盖及元数据冲突要显式处理。两侧再各自做协议 2.4 解码。重算 binding_equivalent、manifest、头部、JFC1 和包类型。
- 验收：覆盖 Web、CLI 两个入口和批量 Look。JFT 回读后用 checker.chart()、输入变换、最终 cube.apply、最终 payload 反解出的 code_rgb 独立计算。不要调用被测 render_target 或 score_delivery 作为唯一参考。核对全部 48 个 RGBA、Match 与头部三项。新增双向跨 Gamma，不只测试同编码。

## P0-2｜camera 包缺少上游实际解析检查

- 上传含 FPSUP_OUTPUT_COLOR_SPACE srgb 和 FPSUP_OUTPUT_GAMMA gamma22 的恒等 LUT，显式覆盖 source_output 与 isp_output 均为 rec709-gamma24，输入 rec709-gamma24/off。实测导出返回 200、X-Package=camera。ZIP 内仍保留原 2.2 标签，调用上游 library.author_settings(cube.Cube.parse(bytes)) 直接抛出 monitoring library requires Rec.709 / Gamma 2.4 output。
- 本轮反向转换 17³ 恒等 LUT 经细化得到 68³，超过上游 cube.py 允许的 65³。修复重复计分后，这种文件也不能只因评分接近就进入 camera。另需检查 16 MiB 上限和 129³ 细化分支，不能让无法序列化或超预算的请求变成通用 500。
- 修复：choose_package 之前对实际字节完成上游解析、输出标签、输入范围、矩阵与合法尺寸检查。显式 camera 不兼容应返回可理解的 409/422，auto 降级为 Studio 并返回原因。支持覆盖时同步处理真实标签与数值，不能仅靠改标签伪装兼容。只通过 import_jft.py 不足以证明 companion cube 可用。

## P0-3｜非对称 DOMAIN 的三个通道被当成同一范围

17³ 恒等 LUT，DOMAIN_MIN 0 0 0、DOMAIN_MAX 1 2 4，输入 (0.5,0.5,0.5)。真实 ZIP 中同一份 cube，经 Studio 得到 (0.5,0.5,0.5)，上游得到 (0.5,0.25,0.125)。该例被标记为 camera。

- core/cube_io.py 的解析器用 domain_min[0]、domain_max[0] 生成标量范围，_interp1d、_interp3d、bake_output_encoding 均继承该假设。保留 DOMAIN 文本不足以修正运算。
- 逐通道执行归一化、网格产生、越界裁切和探针抽样。明确单独 INPUT_RANGE 与 DOMAIN 的互斥规则。不能支持时在导入处明确拒绝。现有不对称测试把两侧交给同一个实现，对这个问题不敏感，需引入上述解析值和上游对照。

## P1｜CLI 与前端交付

1. 运行 fit id.cube -o out --input-space rec709-gamma24 --color-matrix off --source-output rec709-gamma24 --isp-output rec709-gamma24 --export-sd SD --hash-name，实测 NameError: datadir。fitter/cli.py 的 _export_sd 分支还依赖 lutdir、chosen、delivery。建议两条 CLI 共享同一个导出函数，避免单独补变量后绕过包兼容校验。
2. 对无标签恒等 LUT，将上面 --hash-name 改为 --package camera，实测退出 1，报输入定义不同。_export_sd 使用源文件默认 camera-linear/standard，未沿用本次拟合指定的 rec709-gamma24/off。传递已解析的真实输入设置，比较 fit --export-sd、单独 export-sd、Web 的结果。
3. web/app.js 的 exportSd 读取 X-Scoring，未读取 X-Package。2.2 返回 studio/ 时仍提示“已导出 SD 卡包”，路径预览固定写 fpSup/。按实际返回包类型提示能否拷卡，批量混合包按类型计数。同步修正批量 README，不能承诺每个包都存在 fpSup/ 目录。

## 回归记录

.venv/bin/python -m pytest -o addopts= -q -rs 耗时 157.97 秒，274 通过、5 跳过、2 失败、12 错误。14 个浏览器用例均在 Chromium 启动时出现 macOS MachPortRendezvousServer bootstrap_check_in 权限错误，未进入页面。5 项缺 fp L MAIN/DATA 固件。git diff --check 通过。浏览器、相机实际缓存重建和物理显示 EOTF 均未验收。不得把上游 Python 工具的结果表述成真机实测。
