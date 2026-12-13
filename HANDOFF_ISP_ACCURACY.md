# SIGMA ISP Studio 执行交接｜导出可信度、显示一致性与拟合精度

2026-12-13 · 修订版 v2 · 基线 main / 4490661 加现有未提交改动 · SIGMA fp L 3.02

## 0. 任务与边界

直接在 sigma-isp-studio 开发。按 M6.5 → M7 → M8 → M9 → M10 执行，每阶段交付可运行代码、回归测试、量化结果与 PROGRESS.md 记录。本文是实施说明，尚未应用补丁。

- 工作目录为 /Users/gaohuyuchen/Documents/FPL_SUP/sigma-isp-studio。先读上级 HANDOFF_SIGMA_ISP_STUDIO.md 和项目 CAMERA_ACCEPTANCE.md。只读参考 ../fpSup 和 ../fplsup，不改动相机端或原始 C 代码。
- 开始前保存 git status、git diff、当前配置和基准数据。已有 .gitignore、fitter/optimizer.py、server/app.py、web/app.js、web/index.html 的修改及未跟踪 library/samples/。保留这些工作，勿重置或提交私人 DNG。用符号定位函数，行号仅供参考。
- 用户指定新建任务的 ISP 输出目标和 Viewer 均按 sRGB 原色、D65、纯 Gamma 2.2 EOTF 处理，画布使用标准 srgb / display-p3 标签。保留 CinemaDNG ACES = AP0/D60。禁止将整个 ACES 路径换成 AP1。不得改变 JFT 布局、改变相机端枚举或用显示变换参与拟合。
- 先落实输出定义，再修复导出和评价。第二优先实现多分布采样与损失优化，保留原算法作为可复现基线。界面与缓存调整独立提交，避免同时重写整个工程。
- 对数学、量化、GLSL 先写失败测试，再改实现。C Oracle 验证相机计算，独立标准公式验证色彩学。两者用途不同。没有真机测量时，结论限于软件仿真。

## M6.5. 先统一输出定义，再进行数值改动

**本修订覆盖上级交接文档第 2 节 Stage 6 对输出编码的描述，以及旧版交接中的固定 Gamma 2.4 假设。新建 Studio 项目默认采用 sRGB 原色、D65 白点、纯 Gamma 2.2 EOTF，归一化全范围。** 这是用户指定的工作目标。fp L 的 JPEG、LCD 和 HDMI 实际响应仍需分别验证。不要将这个选择写成厂商规格或已完成真机标定的结论。

### 6.5.1 必须区分的量

| 环节 | 默认值与实施要求 |
|---|---|
| 相机输入和 LUT 输入 | 保留 Camera RGB、原有输入色域、Gamma、色彩矩阵和输入范围。ACES 仍是 AP0/D60。不能把 FPSUP_INPUT_GAMMA 改成输出 Gamma |
| 源 LUT 输出 source_output | 独立声明 LUT 作者预期的输出编码。新建无标记任务预选 srgb-g22，界面显示“输出未声明，按项目默认值解释”，允许覆盖。已明确为 709/2.4 的源须按原定义解码 |
| 拟合输出 isp_output | 新建任务默认 srgb-g22。ISP 链返回 R′G′B′ 码值。此配置决定如何将码值解释为显示线性量，以及如何构造目标码值 |
| Studio 评价 | 目标和最终硬件码值都用同一个 isp_output 解码后转 XYZ D65、Lab、ΔE00。严禁借用旧的 2.4 Lab 函数 |
| Viewer | 默认 sRGB 原色或可选 P3-D65，显示目标均为纯 2.2，画布标签分别为 srgb 和 display-p3。切换 Viewer 不影响拟合或文件 |
| fpSup 兼容评价 | 上游 monitor.py 与 native/jfit.c 的 jf_rgb_lab 固定使用 709/2.4。只在显式兼容路径和 M7 协议评价中保留。不得反向决定 Studio 默认输出 |

sRGB 与 Rec.709 在此共享原色及 D65 白点，改变纯幂指数不需要更换 RGB→XYZ 矩阵。沿用硬件 YCbCr 逆变换系数。保留标准分段 sRGB 的独立标识 srgb，另定义 srgb-g22，勿改写已有 srgb 函数或把 Adobe RGB 的近似指数当成 2.2。

### 6.5.2 数学与实现顺序

1. 在 core/colorspace.py 增加输出配置，至少支持 srgb-g22 和 rec709-gamma24，标准 srgb 可用于有明确声明的图像来源。对归一化非负码值 V，默认 EOTF 为 L = V^2.2，逆函数为 V = L^(1/2.2)。只在显示域按既有策略裁切并记录比例，保持原有场景线性输入、负值、超白及 shaper 语义。
2. 统一实现 render_target。先基于现有输入设置调用 Cube.apply。若源与目标编码一致，直接使用目标码值。若源为 709/2.4，目标为 srgb-g22，保持线性显示亮度时 V_target = V_source^(2.4/2.2)。只转换一次。禁止对 ISP 链输出再附加固定幂次编码，因为拟合的曲线中已经包含所需的映射。
3. 同一 render_target 供 fitter/sampler.py 的 measure、target_lab、cube_base_tone、server/app.py 的 /api/cube/preview、诊断、混合强度基准和导出使用。精确记录源身份与变换。若源输出需要转换，原始 LUT 直套视图和 JFT 需进入同一目标编码再比较。若提供未经转换的原始码值视图，单独标明。
4. 在 core/isp_numpy.py 和 core/isp_torch.py 由 code_rgb 分出显式 output_code_to_lab。复用线性 RGB→XYZ→Lab，保留旧 lab709、packed_lab 和 C 对齐测试的既有语义。新增显式配置的 packed 评价与可微 lab_from_params 路径。检查 optimizer 的 _loss、_packed_stats、_score、离散精修、最终选择、diagnostics 和前端读数。禁用全局替换 2.4，标准 sRGB 分段公式本身也含 2.4。
5. C 初值生成器仍假定 2.4。若复用 orc.untied，将同一目标码值按其 2.4 规则转 Lab 供 C 内部两侧一致使用。返回的候选必须在 Studio 2.2 模型下重新评分。不得将 2.2 的目标 Lab 直接与 C 的 2.4 预测 Lab 配对。优化器、验证和回退都用同一新目标。
6. Web、API、CLI、预设、缓存键、fit receipt、报告和 SD manifest 贯通 source_output、isp_output、encoding_version。CLI 建议 --source-output 和 --isp-output。更改编码时废弃旧评分和对比图。旧版 Studio 保存的拟合按 legacy 709/2.4 重放，未知外来 JFT 明示编码未知，允许手动选择解释方式。不要自动改写旧 payload。
7. 对外导出检查相机重新生成缓存时会读取的 companion cube。存在转换时，保留原始源并为导出副本烘焙目标编码，验证插值误差、元数据、文件长度及缓存键。若上游固定契约无法等价表示，说明限制并阻止不等价的自动重拟合包，提供可验证的独立 JFT 或 Studio 预设。不得伪造相机输出枚举或把 2.2 标成 2.4。

### 6.5.3 最小验收集

| 输入与操作 | 预期值 |
|---|---|
| 线性显示灰 0.18 按 2.2 编码 | 0.45865645，8-bit 约 117 |
| 码值 0.5 按 2.2 解码 | 0.21763764，兼容 2.4 路径为 0.18946457 |
| 2.2 目标码值 0.5 进入 sRGB 原色的 2.2 Viewer | 输出仍为 0.5 |
| 709/2.4 源码值 0.5 转为 2.2 目标后再进入该 Viewer | 0.46946546，禁止二次转换 |
| 相同线性颜色分别用 2.2 与 2.4 编码，再按各自定义解码 | XYZ 和 Lab 在相同数学精度下相符 |
| 切换 sRGB / Display P3 Viewer | 显示前的示波器、Lab、训练目标、最终 payload 和 JFT 评分不变 |

使用独立 float64 公式验证黑白、暗灰、彩色及中性灰，检查 Torch 与 NumPy 数值和有限梯度。上表描述显示编码测试，任意创作 LUT 不必把场景 18% 灰映到该码值。保留原 C 兼容用例，新增默认 2.2 的端到端回归。

## M7. 统一导出、色卡和评价

### 7.1 已核实的错误与影响范围

| 位置 | 现状 | 执行动作 |
|---|---|---|
| server/app.py 的 _chart_from_hw、_stats_from_hw | fit = want，强制 ΔE76 为 0，再从百分比倒推三个相同统计量 | 移除自比较及倒推，改为真实目标与最终 payload 两条路径 |
| web/app.js 的 exportJft | 只有 hw、chart、短哈希，没有目标 token 或完整拟合配置 | 与 exportSd 共用一次请求构造，传递原始目标身份和有效变换 |
| server/app.py 的 export、_build_sd_look_files、批量 Look 导出 | 单 JFT 固定部分身份字段，SD 和批量也复用自比较，批量可传 raw_cube=None | 所有入口共用评价服务，区分真实源与占位 cube |
| fitter/diagnostics.py 的 chart_block | 仅按 0 EV 的 24 色求匹配率 | 改为 72 色评分，24 对预览 |
| fitter/cli.py 的 cmd_fit | JFT 头使用训练集 ΔE00 | 按上游协议写 ΔE76，另存独立验证 ΔE00 |
| fitter/optimizer.py 的 _stats | 训练集均值也被转换成 match | 训练集指标显式标为 train，UI 机内匹配率仅来自协议评价 |

### 7.2 先固定相机参考色样

上游证据为 ../fpSup/fpSup/lut/build_sup.py 的 checker_q20、native/conv.c 的 conv_chart、conv_pct、conv_seal 和 403–415、557–558 行，以及 jft.py 的 chart_values、convert。原生评分用 72 个输入，JFC1 显示中间 24 对。不要拿普通 ColorChecker sRGB 解码值替代原生样本。

核实的 ../fpSup/fpSup/lut/checker_q20.bin 大小为 2880 字节，SHA-256 为 18f666aaf96b969669f3072572673fc1863895fcfe9448dd1d6d02a3573b283b。建议由 core/paths.py 定位，校验完整性。前 72 行为三档色卡，之后 168 行为灰阶及染色样本。读取示例：

```python
q = np.frombuffer(data, dtype="<i4").reshape(240, 3)
checker = q[:72].astype(np.float64) / (1 << 20)
preview = checker[24:48]
```

第一块 0 EV 应约为 (0.15204811, 0.08753967, 0.06311989)。与当前 sampler.chart_linear() 的 24 色逐通道最大绝对差约 0.135。曝光倍率 0.5、1、2，Q20 误差约一个最低位。最大输入约 1.794，切勿在进入相机矩阵前裁到 1 或 1.2。文件缺失或摘要变化时显式报错，不自动换成普通色卡。

### 7.3 新建统一评价服务

建议 fitter/evaluation.py 提供 evaluate_export(source, transform, payload, include_chart)。封装下列职责，供 Web、批量、CLI、诊断和保存 Look 复用。

1. 保存不可变的源 LUT 字节哈希、输入空间、传递函数、矩阵、范围、强度、插值约定、色样版本及最终 payload 哈希。源哈希与相机缓存键分开处理。不能只依赖文件名或当前 UI 中最后载入的 cube。
2. 目标侧从原始 LUT 计算。调用 M6.5 的 render_target，包含输入处理、Cube.apply、必要的输出转换和裁切，核对 1D shaper、DOMAIN、fp/unit 范围、矩阵、强度和原生 Q20 语义。对照上游 lvb_render 及可用参考样例。若仅能得到工作室近似，回执写明参考路径与差异，禁止宣称机内逐位一致。
3. 拟合侧从本次导出的 K.payload(hw) 重新反解，用 isp_numpy.code_rgb 得到实际输出码值，按用途选择对应评价函数。以当前手调结果为准，不读取旧 FitResult 的误差。Viewer 变换、预览曝光与 WB 不得混入协议色卡。预览强度与实际烘焙强度分开，未支持的组合明确阻止错误标记。
4. 仅为复现 fpSup 协议评分，对 72 个输入的目标码值与最终拟合码值均调用上游兼容的 jf_rgb_lab（709/2.4）转 Lab D65，保持码值不变。此处 2.4 只用于兼容评分，不能用于默认拟合或作为物理 EOTF 声明。若已转换源输出，明确评分对应转换后的目标。计算逐点欧氏 ΔE76。JFT 头写 mean、P95、max，P95 为升序 d[67] + 0.45 × (d[68] − d[67])。对照 C 的非负 half-up 百分位量化和 conv_pct，专测 Python round 的半值差异。不要从 match 反推统计量。
5. JFC1 仅取索引 24:48，目标和拟合交替，共 48 个 0xRRGGBBAA。match 根据全部 72 色的平均 ΔE76 计算。复用 core/jft_codec.py 编码与校验，输出前回读并执行 ../fplsup/lut/import_jft.py。关掉色卡只影响附加块，有真实目标时仍计算头部统计。
6. 工作室按 isp_output（默认 sRGB 原色、纯 2.2）独立计算 validation ΔE00 的 mean、P95、P99、max、各组指标及样本数。JFT 协议匹配率、优化损失、验证色差分开显示。真实色差很小时协议四舍五入仍可得到 100%，不要人为限到 99%。
7. 新增 target_status、reason、source_sha256、payload_sha256、transform、chart_source、metrics_version 到 JSON 回执与 SD manifest。编辑参数后将旧数字标为已失效，导出前重算。异步结果回写须核对版本，防止过期请求覆盖。

### 7.4 无目标、手调与批量 Look

- 已有真实 LUT 且手调后仍保留关联时，始终对原 LUT 重算。载入独立 JFT、原厂模式或其他 Look 时清除旧关联。新 Look 持久化可重建的源引用及哈希和配置。保存时不擅自把源 LUT 打包到对外文件。
- 无源、占位 identity、旧 Look 无关联时，UI 与 manifest 显示“无参考 LUT，未评估”，match 与指标为 null，省略可选 JFC1。不得将自渲染当目标。失效 token 或配置冲突应显式提示并要求重新关联，不能自动套用其他目标。
- 固定头部没有已知的空值标志。先验证无 JFC1 且头部保留占位值时目标链路怎样读数。上游 native/conv.c 存在从 stats[0] 显示百分比的路径，零不能无条件视为安全。若会产生假 100%，禁用该入口的带评分导出，提供明确标注的无评分预设或硬件参数导出。禁止自定义哨兵或改协议。保留已验证可用的无评分导出路径。
- 分开处理 camera-linear 的实际采样语义与用于相机识别的回退标签。检查 selectedExportMetadata、selectedFitColorMatrix、_fpsup_defaults_for_input_space、批量 custom → standard 分支。无法等价表达时给出明确提示，不能拿回退参数计算原始目标。单文件与 SD 缓存键遵循各自既有协议。

**验收**　用强偏色 LUT 搭配无关硬件表，断言误差非零、目标和预测色块不同、评分符合独立参考。再测同一 LUT 手调、重载、失效 token、无目标、批量混合、无色卡、不同输入空间和矩阵。相同源、变换和 payload 在 CLI、Web、SD 三条路径的统计及 JFC1 一致。检查校验和、fp L 导入与已有二进制往返。测试若原先把虚假满分视为预期，先保留失败证据再更新。

## M8. 色彩定义、校准和显示

### 8.1 ACES 的实际调用范围

| 路径 | 核实结论 | 处理 |
|---|---|---|
| ../fpSup/fpSup/lut/cinemadng.py 的 COLOR_SPACES 及 test_cinemadng.py | ACES 菜单定义为 AP0/D60，Gamma 单独选择 | 保留。上游也注明 Resolve 映射未经实测 |
| web/index.html、web/app.js | aces/linear → linear-aces-ap0，没有 ACEScct 菜单 | 可将标签明确为 ACES (AP0)，保留现有值 |
| server/decode.py | 当前 rawpy 路径输出线性 sRGB 再变换到 cam_std，另有 raw 回退 | 未调用 ACEScct，也不能把全部 DNG 解码描述为 AP0 |
| core/colorspace.py 的 SPACES 和 transfer | 名为 acescct 的预设错绑 AP0；独立传递函数可直接调用 | 显式选择此预设才受影响，优先级低于正在使用的管线 |
| fitter/cli.py、server/app.py | --input-space 或 API input_space 可显式传入 acescct | 修复命名入口，不新增相机枚举 |

保留 ACEScct 曲线本身。若保留完整预设，在 Studio 本地增加 AP1/D60 矩阵与适配逻辑，遵守上游 XYZ D65 接口，防止重复色适应。不得修改受哈希保护的上游 color.py。真机无法表达的输入组合禁止静默降级为 Rec.709/Gamma 2.4。未实现 AP1 前仅拒绝完整预设，保留纯曲线测试。增加非中性色和 AP0→AP1 官方矩阵参考测试，18% 灰往返不能发现原色错误。

参考 [ACEScct 官方规范](https://docs.acescentral.com/encodings/acescct/)。

### 8.2 校准模块重复解码

fitter/calibrate_fpl.py 的 _stats 把线性 RGB 交给接收 Gamma 2.4 码值的 isp_numpy.lab709。新增 linear709_to_lab，与现有 code709_to_lab 或 lab709 明确区分输入。复用同一 XYZ 白点与 Lab 计算，保持 C 兼容函数不变。校准前后两侧都从线性量直接转 Lab，禁止重复解码。优化器的码值评价按 M6.5 实施。

- 验收线性中灰 0.18 对应 L* 约 49.50，当前约 13.42。0.18 与 0.20 中性灰的 ΔE00 应约 2.34，当前约 1.70。另测黑白、彩色、恒等矩阵与非恒等矩阵。
- /api/calibrate 与 read_pair 将参考图还原为 sRGB 码值后按 gamma24 解码。取消固定 gamma24。对明确采用工作目标的原始参考码值按纯 2.2 解码，ICC 转换得到的标准 sRGB 使用分段解码，已线性化的数据直接使用。仅明确的旧版 2.4 参考才用 2.4。优先在线性域做色块均值，检查 DNG 和 JPEG 的裁切、方向、尺寸和 ROI 对齐。保留原始参考，避免复用已经错误解码的像素。
- 原厂 JPEG 已含风格和影调，拟合得到的 3×3 应标为当前条件下的经验校正。不要将其命名为已测得的传感器光谱特性。

### 8.3 Viewer 用户决定和需修问题

**保留纯 Gamma 2.2 显示目标，修改旧 shader 对输入 2.4 的固定假设。** sRGB 画布标签为 srgb，P3 为 display-p3。界面分列“画布色彩空间”和“目标 Gamma 2.2”。示波器、拟合、导出均不经过 Viewer。

- web/shaders/sigma_isp.frag 默认模式下，sRGB 原色画布直接传递已编码的 2.2 码值。P3 路径先用 2.2 解码，在线性域做 sRGB→P3-D65 矩阵变换，再按 1/2.2 编码。旧 2.4/2.2 幂比只适用于明确的旧版 2.4 输入。保留离屏和调试视图的未转换路径。
- 同步检查 original、amount=0、参考侧和缩略图。混合前两侧必须具有一致的码值语义。web/app.js 的 rec709CodeToLab、displayRgb8ToRec709Code、Viewer 标签及波形中灰参考线按配置处理，默认 18% 显示灰为 45.87% 全幅码值。分段 srgbByteToLinear 和本身按固定标准制作的色卡保持各自定义。
- tests/test_m6_looks_and_compare.py 中旧的 2.4/2.2 断言移入兼容用例，新增 2.2 直通和 P3 彩色向量测试。检查 tests/test_m4_webgl_e2e.py 中的零强度与原始画面预期。

标准画布标签采用 sRGB 分段传递函数。纯 2.2 是本项目预览决策，实际屏幕 EOTF 还受浏览器、ICC、系统合成和显示器影响。保留现有选择，勿用程序标签宣称已实测。若需确认物理响应，用色度计测灰阶并记录显示模式、ICC、黑白亮度及环境。参考 [W3C CSS Color 4](https://www.w3.org/TR/css-color-4/#predefined-display-p3)。

1. web/app.js 的 setDisplayMode 忽略 applyDrawingBufferColorSpace 返回值。分离 requestedMode 和 effectiveMode，失败时画布、矩阵、按钮、标签、缩略图、拾色同步回退 sRGB。测试缺少属性、赋值抛错及静默拒绝。
2. 缩略图当前由 P3 shader 结果写入默认 2D canvas。采用同标签 2D 上下文和 ImageData，或统一转换至 sRGB 缩略图。检查模式切换缓存失效和主图对照，勿将 P3 数值当 sRGB。
3. 拾色器当前读取默认画布 RGBA8 再逆变换。改为从显示前的浮点结果读取，保留比较视图坐标、镜像、强度和参考侧逻辑。检测浮点附件及读回支持，失败时回退显示前 RGBA8 并标明精度。示波器现有独立离屏路径保留，测试切换 Viewer 前后读数不变。
4. 原始 .cube 直套与 JFT 比较须共享同一源像素、曝光、WB、校准和采样尺寸。取消对比或换图时使旧请求失效。测试快速切换、双画面和划像。

### 8.4 RAW 输入单独验证

当前 DNG 经 rawpy 线性 sRGB、16-bit 归一化、内嵌预览曝光估计、逆矩阵进入 cam_std。JPEG 经 ICC 转 sRGB 后线性化直接作为相机输入。两条路径不能默认等价。保留兼容模式，单列 native、color-managed 与曝光策略，输出实际解码日志。用同场景配对 RAW/JPEG、不同白平衡及高光样本验证后再改变默认路径。避免将 cam_std 的传感器近似和线性 Rec.709 混为同一类型。禁止在此次拟合 A/B 中同时改变 RAW 解码。

## M9. 实施多分布采样和损失优化

### 9.1 历史 2.4 基线与新 2.2 复测

**下面两张表均为旧 709/2.4 输出评价下的历史数据。不能作为新默认 2.2 的验收结果。** 分两轮运行。先复现历史配置，再固定 source_output=isp_output=srgb-g22，以同一批样本分别运行原算法和新算法。另测试源 2.4 转目标 2.2。输入字段 input_space=rec709-gamma24 保持不变，它只规定 LUT 的输入。每轮单独记录结果，禁止跨 EOTF 比较算法收益。

先用未改动的工作树复测，保存参数、版本、输入摘要、种子、分组误差、时间和 payload 摘要。现有未提交的 optimizer.py 已有 33 节点细调等改进，不能退回 HEAD 取代此基线。

复现实验使用 fitter.benchmarks.make，input_space=rec709-gamma24、color_matrix=standard、Adam 150、L-BFGS 40、polish_rounds=2、torch.set_num_threads(1)。使用 server.decode.decode 默认参数读取 library/samples/FPL00349.DNG，WB=camera，HL=clip，本次 thumb-EV 约 +1.20。将解码结果按原始顺序 reshape(-1,3)，抽样后转 float64。以下均为独立创建的 NumPy default_rng。

```python
test_rgb = np.random.default_rng(302).random((8192, 3))
extra = np.random.default_rng(303).random((2048, 3))
idx = np.random.default_rng(304).choice(len(pix), 32768, replace=False)
j = np.random.default_rng(305).choice(len(pix), 1100, replace=False)
train_idx = j[~np.isin(j, idx)][:1024]
assert len(train_idx) == 1024
mix = np.vstack([extra[:1024], pix[train_idx].astype(np.float64)])
```

A 为现有 chart+dense 的 3437 点，B 为 A 加 extra，C 为 A 加 mix。新增样本权重均为 1。三者使用完全相同的目标和量化评分。仅历史复现时对最终 payload 执行 isp_numpy.packed_lab，对直接目标执行 sampler.target_lab，逐点算 ΔE00。新基线和新算法均走 M6.5 的输出感知评价接口。

| 实拍留出像素 | A 均值 / P95 | B 均值 / P95 | C 均值 / P95 | A → C 最大值 |
|---|---:|---:|---:|---:|
| film | 0.1953 / 0.3356 | 0.1589 / 0.2772 | 0.1208 / 0.2572 | 0.710 → 1.485 |
| saturated | 0.4415 / 0.9641 | 0.9171 / 7.3011 | 0.2071 / 0.5119 | 3.831 → 3.342 |
| hue-twist | 0.9000 / 2.2170 | 0.7913 / 1.5996 | 0.2572 / 0.8016 | 6.801 → 8.072 |

| 独立随机 RGB | A 均值 / P95 | B 均值 / P95 | C 均值 / P95 |
|---|---:|---:|---:|
| film | 0.1814 / 0.3829 | 0.1369 / 0.3394 | 0.1502 / 0.3921 |
| saturated | 0.5270 / 1.4868 | 0.3106 / 0.8540 | 0.4252 / 1.1885 |
| hue-twist | 1.0956 / 2.8617 | 0.9381 / 2.2871 | 0.3693 / 0.9525 |

32768 个实拍测试像素中有 5834 个 max(R,G,B)>1。saturated 在这一组平均 ΔE00 分别为 0.9392、4.0958、0.2032。必须单列超白分组。C 有两项实拍最大值增加，随机 film P95 也略增。以上属于单图留出实验，既非跨场景验证也非真机实测。不能承诺固定收益。

### 9.2 模块、接口与采样预算

在 fitter/sampler.py 扩展 SampleSet，新增 SamplingConfig 与生成器。区分 train、selection 和 test，提供 stable seed、group、source_id、exposure、样本权重、抽样索引摘要和版本。建议独立新增 fitter/objective.py、fitter/evaluation.py、tools/bench_accuracy.py。继续使用现有 K.payload、C Oracle、NumPy 与 Torch，不重复实现 ISP。

| 模式 | 行为 |
|---|---|
| legacy | 保留旧样本和旧优化路径供复现。旧 1.5 倍标注为历史倍率，勿显示为 +1 EV |
| balanced | 无需照片。通用多分布训练，明确使用曝光与超白，不依赖用户当前选中哪张图 |
| adaptive | 用户明确选择一张或多张样图。以 balanced 为基础增加实拍分布，另保留通用验证集 |

新模式首轮建议预算如下，属于调参起点。组权重总和为 1。

| 组 | 数量 | 初始组权重 | 生成约定 |
|---|---:|---:|---|
| C dense | 3357 | 0.25 | oracle.dense_samples，保留原始值 |
| 均匀立方体 | 2048 | 0.15 | torch.quasirandom.SobolEngine，三维、scramble、固定种子 |
| 曝光分层 | 1024 | 0.10 | 正 RGB 色向量按最大值归一，峰值取 0.18 × 2^EV，EV 分层覆盖 −8 至 +2 |
| 高光和超白 | 1024 | 0.12 | 峰值分层覆盖 1 至 2047/1918、其上至 2、2 至 4。含单通道与多通道高光 |
| 灰轴与暗部 | 256 | 0.10 | 保留黑点和原暗部锚点，混合线性、对数灰阶与近中性扰动 |
| 色卡 | 72 | 0.08 | 使用固定 Q20 三档，作为训练时不能声称是独立验证 |
| 肤色 | 512 | 0.06 | 先用色卡肤色和现有 skin_ramp 分层扰动，标明代理样本 |
| 色域边界 | 512 | 0.04 | 六面、棱、角与近边界，防止重复加权 |
| 实拍 | 1024 起 | 0.10 | 多图按场景等权，场景内按亮度与饱和度分层，保留真实出现比例日志 |

balanced 未用实拍时其余权重除以 0.90。adaptive 缺少已选样张时给出明确错误，禁止静默替代。新采样不改变 fp L 的轴和硬件字长。超过硬件范围的点先走同一实际处理链，记录裁切前后比例。将硬件不可表达的残差分组报告，防止不可恢复的极值主导优化。对训练组重复点、空组、无效值、过小图像、全黑图像做测试。

每点权重按组预算分配。组内基础权重 a_i 保留暗部等局部重点，设 w_i = p_g × a_i / sum_group(a)。连续损失使用权重和为 1 的表达，若调用 C 残差接口按约定传 sqrt(w × N)，避免平方两次。明确原始正则尺度，不能随训练样本数量增加自动削弱约束。

API 扩充 FitRequest，增加 profile、seed、sample_tokens、objective_version，兼容原 samples 参数并检查冲突。CLI 同步增加 --profile、--seed、可重复的 --sample。Web 显示模式、实际图像列表、验证结果及耗时。旧项目默认保持兼容，达到后述条件后再决定将 balanced 设为新默认。

### 9.3 先修优化器，再做消融实验

1. Adam 当前保存的是更新前 loss 和更新后参数。改为同一点保存参数与 loss，补评最后一次更新。处理 adam=0、lbfgs=0、NaN 梯度、LBFGS 异常，测试对最佳参数重算得到同一个损失。
2. _loss 现将 yr+yb 的越界标量广播到整个 over 向量。改为独立平方项，避免按参数维度重复放大。保持硬件约束与最终合法性检查。33 节点曲线要检查叠加原有 9 节点编辑后的最终单调性和量化台阶。
3. _score、_polish、候选选择当前忽略权重。保留客观无权重报告，另建共享颜色目标，Torch 与 NumPy 对同一预测应得到一致分数。精修每次用实际打包结果，比较同一颜色目标及必要的离散平滑约束，不得减少合法性检查。
4. 保留未精修 C 基线、旧算法、Adam 最佳点、L-BFGS 最佳点和 knee 开关候选。先以低成本筛选再精修，至少保留原基线作回退。不要仅凭训练集平均值选胜者。

### 9.4 新损失函数第一版

令 d_i 为按同一 isp_output（默认纯 Gamma 2.2）计算的 ΔE00，归一化权重和为 1。所有颜色、明度和灰轴偏差均相对原 LUT，保留创作性的非中性灰和肤色色偏。建议先实现以下可配置版本：

```text
base = sum(w_i * d_i²)
tail = t + sum(w_i * max(d_i² - t, 0)) / 0.05
neutral = mean((ΔL*)² + 0.5 * ((Δa*)² + (Δb*)²))  # 灰轴组
skin = mean(d_i²)                                 # 肤色代理组
color = 0.85 * base + 0.10 * tail + 0.03 * neutral + 0.02 * skin
total = color + regularization
```

t 取当批 d² 加权 95% 分位数，按排序后的累计权重计算，Torch 可 detach 阈值，使用相同的并列值规则。此处 tail 为加权 CVaR，验收另算真实 P95 和最大值。组已加权，必须单测额外 neutral、skin 项是否带来收益，可单独关闭。初次对照固定旧正则总和除以旧基准 N=3437，再逐项标定。记录曲线平滑、CEQ 环、色相顺序、单调性和边界各项损失。不要直接把旧的正则总和加到新均值上。

性能优化时先缓存固定目标 Lab、索引、上下界与矩阵，测量加权排序和 packed_lab 耗时。量化感知训练、整数 CEQ 色相及 CKNEE 邻域搜索作为后续独立实验。先保证量化前向与 C 校验一致，再试直通估计器。没有独立收益就不并入默认路径。

### 9.5 选择、验收与退化处理

- 依次跑原始基线、仅修 Adam 和约束、仅加采样、仅改损失、联合、联合加离散精修。固定相同 LUT、输入变换、迭代预算和验证集。报告耗时、峰值内存和每个候选的量化前后误差。
- 训练集用于求解，selection 集用于候选选择，test 集锁定后只做最终评价。多图以场景划分，不能将同一场景的连拍拆到训练和测试。只有一张图时固定索引留出并注明局限。已用于选择超参数的 302、304 种子只作复现，新增未调参的测试种子。
- 保留六个合成 LUT、现有 identity 和导入器门槛。增加真实 LUT、强色相弯曲、抬黑、反差和高光压缩。按中灰、近黑、肤色、超白、色域边界、24 色相扇区分别报告。单列目标裁切率、异常点 RGB 和对应目标/预测。
- 建议首轮候选守门条件为 selection 通用均值及 P95 相对旧基线的增量均不超过 max(0.02 ΔE00, 旧值 × 5%)，超白和灰轴 P95 增量不超过 max(0.05, 旧值 × 10%)。最大值增量超过 max(0.5, 旧值 × 20%) 时标记最差点并阻止自动升级默认。阈值是工程起点，保留试验原始表。兼容已有更严格用例。
- 候选通过后按预设目标择优，全部失败时返回同一输出设定下的合法基线并写明原因，禁止静默退回 2.4。未经多场景验证，不将单图自适应设为所有 LUT 的默认。不以降低既有门槛换取通过。

## M10. 架构与回归

- 先抽取测量和导出，再拆 web/app.js 中显示、取样、导出、状态模块。保留现有对外 API 和浏览器测试入口。统一生成色彩空间枚举与映射，避免 Python、JS、GLSL 各自维护相互矛盾的值。
- server/app.py 的 _samples、_sample_sources、_fits、_cube_bytes 为全局缓存。单张 6344×9536 RGB float32 约 692 MiB。设字节预算和 LRU，在拟合期间固定引用，过期时明确通知。优先保留低分辨率预览与已抽样数据，避免为训练复制整张 float64 RAW。将耗时解码和拟合移出事件循环，防止重复提交及旧结果覆盖。
- tests/test_m6_looks_and_compare.py 中同名 test_browser_master_stress_chart_and_2w_dual_compare 定义三次，前两次被后者覆盖。先对比差异，给独立场景唯一测试名，重复逻辑参数化。
- 更新中英文说明、接口参数、历史预设迁移、原始基准与验证表。记录实际执行与未执行内容。旧有自比较成绩标记为未验证，不能无原 LUT 补算。

### 运行与交付

在项目目录执行，不要把浏览器子集排除后的结果称为全量通过。

```sh
git status --short
.venv/bin/python -m pytest --collect-only -q
.venv/bin/python -m pytest -o addopts= -q --ignore=tests/test_m4_webgl_e2e.py -k 'not test_browser'
.venv/bin/python -m pytest -o addopts= -q -rs
git diff --check
```

新增 tools/bench_accuracy.py 并实现以下调用约定，然后运行：

```sh
.venv/bin/python tools/bench_accuracy.py --profiles legacy balanced adaptive \
  --source-output srgb-g22 --isp-output srgb-g22 --sample library/samples/FPL00349.DNG --seed 302 --output artifacts/accuracy
```

本轮审查记录为非浏览器子集 147 通过、2 跳过、5 取消选择。全量执行中 11 个浏览器相关用例在绑定本地端口阶段遇到 PermissionError，另有环境依赖跳过。后续在可监听 localhost 且装有 Chromium 的环境复跑，按 CAMERA_ACCEPTANCE.md 单列真机结果。浏览器像素正确性不能替代显示器实测。

最终交付应含源码变更、测试、新旧评分样例、无目标导出样例、分组 CSV/JSON、复现命令、未解决问题和逐阶段回退方法。勿提交私人 RAW、完整源 LUT 或无关用户改动。
