# SIGMA ISP Studio｜v2 第二轮复验与返工清单

2026-12-13 · 基线 main 4490661 加当前工作树 · 依据 HANDOFF_ISP_ACCURACY.md v2 与 ACCEPTANCE_ISP_V2.md

**核心拟合部分通过，完整 SD 交付暂不通过。** 本轮只做验收。先修复 P0 的实际文件往返，再处理评分和前端。保留已验证的 Gamma 2.2、C 兼容评分与模型回退，不改上游两个参考仓库。

## 1. 本轮复测通过的部分

- 默认输出使用 sRGB 原色、D65、纯 Gamma 2.2。码值 0.5 经新 NumPy 路径得到 L*=53.77545。原协议 ΔE76 沿用 2.4，Studio 的 ΔE00 按拟合输出解码。GLSL 默认同原色直通，P3 先解码再转矩阵，属于代码检查，尚无屏幕实测。
- 网页请求省略 objective_version 时，balanced 已实际使用 v2。旧测试中匹配率混用的主结果卡已改用协议值。无源显式导出改走硬件参数预设。上轮全黑换全白 CLI 评分回归用例、缓存和内存用例均通过。
- 独立用 TestClient 对 3 个 17³ 合成 LUT，分别请求 legacy、balanced 共 6 次。输入 rec709-gamma24，矩阵 standard，输出默认 srgb-g22，seed 302，Adam 150，L-BFGS 40，torch 单线程。逐一重新导出 JFT，回读实际 payload 均与拟合结果一致，导入器均接受，JFC1 Match 与协议评分相符。选择集报告剩余重复行 0。

| LUT | Legacy 选择集均值 / P95 | Balanced 候选均值 / P95 | 最终结果 |
|---|---:|---:|---|
| Film | 0.3342 / 1.4348 | 0.1639 / 0.4054 | 保留 Balanced，均值下降约 51% |
| Hue Twist | 1.4689 / 5.0235 | 1.6468 / 4.6574 | 均值超限，回退结果与 Legacy payload 字节一致 |
| Saturated | 0.8387 / 2.3695 | 0.5287 / 2.1098 | 灰轴 P95 从 1.3044 升至 2.9763，回退字节一致 |

这些数字针对软件选择集。未独立复跑整个 adaptive DNG 矩阵，不能将选择集成绩写成机内结果。交付报告 saturated 灰轴基准误写成 2.369，实际是 1.3044，2.3695 是全体 P95。

## 2. P0｜SD 包无法可靠往返

### R1　Studio 拒绝自己生成的 2.2 文件

- 复现：上传无标签的 benchmarks.make("identity").to_text()，调用 /api/export-sd，source_output=rec709-gamma24、isp_output=srgb-g22、override_metadata=true。解压后的 cube 含 FPSUP_OUTPUT_COLOR_SPACE srgb 和 FPSUP_OUTPUT_GAMMA gamma22。重新 POST /api/cube 返回 HTTP 422、OUTPUT_SPACE。直接交给上游 fpSup/fpSup/lut/library.py 的 author_settings 也实测抛出 monitoring library requires Rec.709 / Gamma 2.4 output。该结论限于两个软件入口，未证实 fp L 真机拒绝。
- 定位：core/cube_io.py:326–330、353–384，server/app.py:516–526。现有测试只用 Cube.parse，未覆盖诊断和上游兼容性。
- 验收：Studio 能读回所有支持的输出标签。把 Studio 自身编码声明和上游兼容格式分开，禁止将 2.2 数值谎标成 2.4。不能保证等价时拒绝输出可自动重建的相机包并明确给出替代方案。独立验证单文件、SD ZIP、批量 Look、CLI 及实际消费 companion cube 的解析器，不能以 JFT 通过导入器替代。

### R2　烘焙改变输入范围，纯 1D 漏转换

用同一源 2.4 → 目标 2.2 的输出转换，分别通过真实 /api/export-sd 获取 ZIP，从中重新解析 cube。以原 LUT 查表后再做正确编码变换为参考。

| 样本 | 输入 | 参考输出 | 导出 cube 输出 |
|---|---:|---:|---:|
| 17³ identity 加 LUT_3D_INPUT_RANGE 0 2 | 0.5 | 0.220398 | 0.469465 |
| 纯 1D 三节点恒等表 | 0.5 | 0.469465 | 0.500000 |

- core/cube_io.py:222–244 的 to_text 只写 3D 表，未序列化原有范围与 DOMAIN。第 353–384 行 bake_output_encoding 遇到纯 1D 返回 None，组合表则折入 shaper 后丢弃其结构。实测三点 shaper (0,0.1,1) 加 17³ identity，1001 个灰阶的最大差约 0.000868，不能假设节点相同就等价。
- 验收：保留输入域、shaper 和相关元数据。纯 1D 支持正确重采样或明确拒绝；不能成功返回未转换文件。覆盖非单位范围、非对称 DOMAIN、1D、组合表、暗部陡峭曲线、超白和越界。声明插值误差预算，比较节点、节点间实测和灰阶，超限则提高分辨率或阻止导出。

### R3　重新评分与实际交付所用的输入定义不同

- 用 synth.identity_hardware() 生成合法 JFT，以无标签 17³ identity 为新源，运行 export-sd --cube id.cube，其余使用默认参数。包内标签为 rec709 / gamma24 / off，实际头部 ΔE76 为 8.48 / 24.24 / 31.60，恰与 camera-linear / standard 相符。按包内标签计算应为 30.58 / 36.60 / 41.38。两组均使用同一 payload 和原生 72 色样。
- fitter/cli.py:405–430 虽然生成了 final_cube_bytes，但评价仍使用原 cube 和另一套默认值。server/app.py:851–887 在烘焙与最终元数据确定前就完成评分。注意无标签 Studio camera-linear 源与相机回退标签可能本就不等价。
- 验收：集中生成有效变换，分别记录原始目标和实际交付目标。根据最终字节、实际输入矩阵、Gamma、范围及输出定义复算交付评分，并与原始目标比较。二者无法等价表达则明确阻止误绑定。测试须从 ZIP 重新解析，独立计算头部与 JFC1，而非调用同一评价函数作为唯一参考。

## 3. P1｜源编码和前端一致性

### R4　源声明未贯穿自动配置

- 实测给 identity 标注 rec709/gamma24，/api/cube 识别 source_output=rec709-gamma24。随后 /api/fit 省略 source_output，返回 200，实际使用 srgb-g22。网页通常会显式传值，所以问题集中在 API 默认调用和 CLI。/api/cube/preview 已经会读取元数据，形成同源不同解释。
- server/app.py:604–611、fitter/cli.py:150–157、fitter/config.py:resolve。统一优先级为显式覆盖、合法源声明、项目默认。无标记才使用默认并显示提示。测试 fit、preview、CLI、export、保存和重新载入 Look。区分分段 sRGB 与纯 2.2。

### R5　切换编码后需要刷新原始参考与成绩

- web/app.js:3617–3639 的 syncOutputConfigUI 只重画，未触发原始 cube 参考纹理刷新或取消旧请求。它清空部分状态，却未同步清理 fitMeta、exportMeta。输入空间和 Gamma 的事件主要使拟合序号失效，未统一触发 invalidateEvaluation。代码审查发现，尚待浏览器复现。
- 验收：直套 A 与拟合 B 同屏时快速切换源编码和目标编码，确保 A 重新生成且过期响应不可写回。检查旧分数、标签、成绩卡和已保存 Look。验证时使用源 0.5 中灰，从同编码的 0.5 切换到 2.4→2.2 的 0.469465。
- fitter/evaluation.py:193–224 的 validation 仍是 72 色卡，balanced/adaptive 将该色卡用于训练。前端改称“原生色卡 ΔE00”，与独立的 selection/test 指标分开。门控样本去重已通过，不应混为一谈。

## 4. 环境与回归

本轮执行 .venv/bin/python -m pytest -o addopts= -q -rs，257 通过、5 跳过、2 失败、11 错误。13 个浏览器用例均在 Chromium 启动阶段遇到 macOS MachPortRendezvousServer bootstrap_check_in Permission denied。本轮未进入页面，不能判定 WebGL 已通过。5 项缺少原厂固件。git diff --check 通过。

tests/test_m6_looks_and_compare.py:961–1018 的默认画面仍以 2.4/2.2 幂比和 2.4 解码作为预期，未显式设置兼容模式。拆成默认 2.2 与旧 2.4 两组，分别覆盖 sRGB、Display P3、原始离屏码值、拾色器及缩略图。保留独立参考公式，不以 shader 自身计算预期。浏览器、真机和物理屏幕分别报告。
