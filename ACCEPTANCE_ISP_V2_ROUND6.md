# 第六轮验收与返工单

2026-12-13，main 4490661 加本地 Round 5 修改。SD 包复验通过。独立 JFT API 仍可写入错误分数，网页直套预览有旧画面风险。暂缓整体验收。

## SD 包复算通过

17³ identity，rec709-gamma24 输入和输出、矩阵 off、Adam 100、LBFGS 20。两次拟合各交叉导出两种范围。从 ZIP 读取最终 cube，按上游 fp_range.head_word、fp、finish 处理，再用上游 Cube.apply 和 JFT payload 反解的 ISP 输出计算 72 色 ΔE76。四组头部三项、Match 和完整 JFC1 均一致。

| 拟合 → 导出 | 自动包 | 显式 camera HTTP | 复算均值 | Match |
|---|---|---|---|---|
| unit → unit | camera | 200 | 0.05052 | 99% |
| unit → fp | studio | 409 | 46.58689 | 0% |
| fp → unit | studio | 409 | 46.69344 | 0% |
| fp → fp | camera | 200 | 0.23615 | 98% |

## P0 · 独立 /api/export 漏用元数据推导的输入范围变换

在上述恒等 LUT 前加入以下标签，分别用 unit 和 fp 拟合。向 /api/export 提交同一个 cube_token、对应 hw 和 fit_input_range，input_space=rec709、input_gamma=gamma24、input_range=fp、color_matrix 与 source_color_matrix 均为 off、source_output 和 isp_output 均为 rec709-gamma24。唯一变量是是否显式填写 source_input_space=rec709-gamma24。对返回 jft 做 base64 解码并用 jft_codec.decode 回读。

    # FPSUP_INPUT_COLOR_SPACE rec709
    # FPSUP_INPUT_GAMMA gamma24
    # FPSUP_COLOR_MATRIX off
    # FPSUP_INPUT_RANGE fp

| 硬件来源 | 省略字段时实际写入 | 显式填写且与上游一致 |
|---|---|---|
| unit 拟合 | 0.05 / 99% | 46.59 / 0% |
| fp 拟合 | 46.69 / 0% | 0.24 / 98% |

两次请求返回的 evaluation.transform 相同。server/app.py 的 export 仅在 request.source_input_space 非空时构造 eval_cube。_evaluate_hw 随后才推导默认输入空间，fitter/evaluation.py 直接退回原始 cube。网页常规导出会显式传参，影响主要在直接调用 API。

修复建议在统一评价入口先解析有效空间，再按范围构造求值副本，已传入有效副本时避免重复应用。测试上述两组，断言显式与推导两路的头部、48 个半片、Match 均相同，并与上游独立复算一致。保留无源导出保护。

## P1 · 原始 LUT 直套预览未跟随范围切换

web/app.js 的 cubeInputRange 事件调用 invalidateDirectCube 只取消旧请求，未更新或隐藏现有 compareTex。Node 隔离执行该事件，直套模式仍开启，250 ms 内新预览请求为零。syncOutputConfigUI 检查 isDirectCube，实际字段是 isCubeDirect。currentTransformFingerprint 也未包含范围。

修复时统一变换变更处理，加入 input_range 指纹，取消旧请求并在直套模式重取预览，加载中或失败时隐藏旧纹理。浏览器验收应检查 unit → fp → unit 和切换 Gamma 的请求体、更新后的纹理及旧响应晚到场景。当前测试仅检查 JS 源字符串。

## 验证范围

pytest -o addopts= -q -rs tests/test_v2r5_fp_range.py tests/test_v2r3*.py tests/test_v2_looks.py 共 42 通过。node --check web/app.js 和 git diff --check 通过。未跑全量、真实浏览器或真机测试。本轮只新增验收记录。
