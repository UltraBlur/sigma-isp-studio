#!/usr/bin/env python3
"""Extract SIGMA fp L 3.02 stock Color Modes and write a deep analysis report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import isp_params as K, native_controls as NC, stock_modes as SM  # noqa: E402

DEFAULT_OUT = ROOT / "artifacts" / "FPL302_STOCK_MODES_ANALYSIS.md"

# 24 CEQ hue anchor sector names (0°, 15°, ..., 345° in Cb/Cr atan2deg)
_HUE_SECTORS = [f"{i * 15}°" for i in range(24)]


def _fmt_mat3(row_major: list[int]) -> str:
    rows = []
    for r in range(3):
        vals = ", ".join(f"{row_major[3 * r + c]:4d}" for c in range(3))
        flt = ", ".join(f"{row_major[3 * r + c] / 512.0:6.3f}" for c in range(3))
        rows.append(f"[{vals}]  ({flt})")
    return "\n".join(rows)


def _ceq_highlights(mode: dict) -> list[str]:
    tgt_l, tgt_s, tgt_h = mode["hw"]["ceq"]
    org_s = mode["summary"]["ceq_org_sat_base"]
    dh = [
        (((tgt_h[a] - K.ORG_H[a] + 32768) & 0xFFFF) - 32768) * 360.0 / 65536.0
        for a in range(24)
    ]
    gs = [tgt_s[a] / org_s for a in range(24)]
    gl = [tgt_l[a] / 512.0 for a in range(24)]

    notes = []
    max_dh_i = max(range(24), key=lambda i: abs(dh[i]))
    if abs(dh[max_dh_i]) >= 1.0:
        notes.append(f"最大色相偏移 @ {_HUE_SECTORS[max_dh_i]}: {dh[max_dh_i]:+.2f}°")
    max_s_i = max(range(24), key=lambda i: gs[i])
    min_s_i = min(range(24), key=lambda i: gs[i])
    if abs(gs[max_s_i] - 1.0) >= 0.05 or abs(gs[min_s_i] - 1.0) >= 0.05:
        notes.append(
            f"饱和度峰值 @ {_HUE_SECTORS[max_s_i]} ({gs[max_s_i]:.2f}×) / "
            f"谷值 @ {_HUE_SECTORS[min_s_i]} ({gs[min_s_i]:.2f}×)"
        )
    max_l_i = max(range(24), key=lambda i: gl[i])
    min_l_i = min(range(24), key=lambda i: gl[i])
    if abs(gl[max_l_i] - 1.0) >= 0.05 or abs(gl[min_l_i] - 1.0) >= 0.05:
        notes.append(
            f"明度调节 @ {_HUE_SECTORS[min_l_i]} ({gl[min_l_i]:.2f}×) .. "
            f"{_HUE_SECTORS[max_l_i]} ({gl[max_l_i]:.2f}×)"
        )
    return notes or ["全部 24 色相节点中性直通（ΔH=0°, Sat=1.00×, Lum=1.00×）"]


def _mode_recipe_summary(mode: dict) -> str:
    mid = mode["id"]
    recipes = {
        "standard": "fp L 默认基准色彩：使用 `M1 = I` 与 `M2`（适度分离红绿/绿蓝交叉项提升色度）解耦亮度/色度，搭配微提亮中灰曲线（γ≈0.325）和 24 色相均衡器局部提饱和。",
        "vivid": "在 `Standard` 相同色调曲线家族（slot 16）上强化 `M2` 对角增益（[585, 582, 561]）与交叉抑制，并扩大 CEQ 饱和度倍率（1.24×~2.30×）及压缩部分亮部色相明度（0.75×）。",
        "neutral": "`M2 ≈ I`（[514, -1, -1] 几乎无矩阵色彩偏置），依靠独立微调曲线（slot 27）与温和 CEQ 呈色，作为低矩阵串扰基准。",
        "portrait": "专用人像曲线（slot 38，γ≈0.314 柔化中间调对比）+ 柔和 `M2` + 较小 CEQ 色相偏转（≤8.44°），对肤色附近色相区间控制明度下压至 0.81× 以保留肤质层次。",
        "landscape": "加强绿色通道矩阵响应（G←G=677）并压缩 G/B 交叉，配合高饱和 CEQ，强化自然植被与天空反差。",
        "cinema": "高戏剧化去饱和矩阵（B←B 降至 214/512=0.418 并引入 G→B/R→G 暖青交叉）+ 显著重映射 `YCMAT`（Cb_r=+97, Cb_b=362, Cr_r=191, Cr_b=-122），CEQ 采用非标准 `ORG_S=1024`（实际有效倍率 0.91×~1.09×）。",
        "warm_gold": "唯一采用 **3 通道独立 RGB 曲线** 的彩色模式（slots 433/434/435），叠加暖调强红色 `M2`（R←R=692）及高达 20.00° 的 CEQ 色相偏移（且 `key=9` 未列入 `matrix_1`，回退 `M1=I`）。",
        "teal_orange": "极强 `M2` 色彩矩阵分离（R←R=767 偏橙红、G←G=328、G←B=250、B←B=753 将冷暖拉向青/橙两极）+ 非标准 `CEQ ORG_S=1024`（有效 Sat 0.84×~1.06×）+ `M1=I` 保护亮度。",
        "sunset_red": "拉高红通道矩阵增益（R←R=668）配合低色相偏移与高 CEQ 饱和（1.34×~2.18×），突出日落暖红橙光感。",
        "forest_green": "强化红/绿对角矩阵并压低 R←G=-125 / G←B=-85，结合 14.06° CEQ 偏移突出森林绿意深度。",
        "powder_blue": "极具辨识度的日系空气感配方：专用高抬升曲线（slot 49，γ≈0.168 大幅提亮暗部与中灰）+ 青蓝偏移 `M2`（G←R=142, B←R=121, G←G=303）+ 强烈 `YCMAT` 增益（1.341×）+ 最大 30.94° CEQ 色相重映射。",
        "fov_classic_blue": "模拟 Foveon Classic Blue：高绿/蓝对角与深负 G←B=-170 矩阵配合 slot 16 曲线，使蓝青表现饱满深邃。",
        "fov_classic_yellow": "模拟 Foveon Classic Yellow：温润矩阵 + `YCMAT Cb_r=-88 / Cr_b=-90` 强化黄橙分离。",
        "duotone": "纯亮度矩阵 `M1=M2`（[135, 313, 64]/512 近似 Rec.601 灰度权重）把图像转为单色基底，再通过 **3 通道独立曲线**（如 Key 24：R 极高抬升、G 中性、B 反转压低）实现分离色调（Split Toning）。",
        "monochrome": "`M1=M2=I`，`YCMAT` 保持标准系数但通过 **CEQ 全部 24 节点饱和度清零（Sat=0.00×）** 消去色度，同时搭配专用高对比黑白曲线（slot 71，γ≈0.384）并在部分色相上保留 1.00×~1.38× 明度响应模拟黑白滤镜。",
        "off": "全部硬件级直通参考：`M1=M2=I`，标准 BT.601 `YCMAT`（[1224,2403,469,-86,256,256,-42]），中性 CEQ（ΔH=0°, S=1.00×, L=1.00×），单通道标准编码曲线（slot 82，γ≈0.453 ≈ 1/2.2）。",
    }
    return recipes.get(mid, "")


def render_markdown(modes: list[dict], all_keys: list[dict]) -> str:
    lines: list[str] = [
        "# SIGMA fp L 3.02 原厂 Color Mode 硬件表深度对比分析报告",
        "",
        "本报告由 `tools/extract_stock_modes.py` 直接从只读 SIGMA fp L 3.02 固件镜像",
        "`MAIN_c0000000.bin`（基址 `0xC0000000`）与 `DATA_c2f06a00.bin`（基址 `0xC2F06A00`）提取并交叉核验生成。",
        "",
        "## 1. 固件表结构与 ISP Key 映射核验",
        "",
        "### 1.1 `FPL_ISP_ROOT = 0xC2F28ECC` 下的 6 张核心 ISP 表",
        "",
        "| Root 偏移 | 表名 | 行数 | 步长 (B) | 所在位置 | 结构说明 |",
        "|---|---|---:|---:|---|---|",
        "| `+0x08` | `matrix_2` | 35 | 24 | `0xC0B6F990` (MAIN) | `u32 key, 9×i16`（硬件 `table_order`：色度路径 3×3 Q9 矩阵） |",
        "| `+0x10` | `matrix_1` | 34 | 24 | `0xC0B6FCD8` (MAIN) | `u32 key, 9×i16`（硬件 `table_order`：亮度路径 3×3 Q9 矩阵；缺省回退 `I`） |",
        "| `+0x28` | `ycmat` | 35 | 20 | `0xC2F29950` (DATA) | `u32 key, 7×i16`（启动由 `0xC02D7E10` 将每行 `Yr,Yg,Yb` 初始化为 `1224,2403,469`） |",
        "| `+0x48` | `curve_multiplier_keys` | 12 | 4 | `0xC0B707B4` (MAIN) | `u32 key`：标识使用 3 通道独立 RGB 曲线的 Key（`9, 24..33, 34`） |",
        "| `+0x50` | `ceq` | 36 | 292 | `0xC0B707E4` (MAIN) | `u32 key, 144×u16`（6 平面 × 24：`ORG L/S/H + TGT L/S/H`） |",
        "| `+0x70` | `curve_mode` | 36 | 8 | `0xC0B73338` (MAIN) | `u32 key, u32 curve_base_idx` → 指向 `0xC09A6D44`（452 条 2048 点 `u16` 曲线目录） |",
        "",
        "### 1.2 交叉核验依据",
        "",
        "- **MakerNote ColorMode 分派函数 `0xC02CE270` 与 `0xC02C5D88`**：",
        "  - `0xC02C5D88` 判定 `key ∈ {1, 2, 16..23}` → `Monochrome`（全部 10 个 Key 在六张表中完全同构）。",
        "  - `key == 0` → `Standard`（`curve_mode` 中存在 `key=0 -> base=5`；`M2/M1/YCMAT/CEQ` 回退到 `0xC0B6E6D8` 结构体 `+0xF0/+0xE8/+0xF8/+0x128`）。",
        "  - `key == 3` → `Vivid`。",
        "  - `5 ≤ key ≤ 15` → 查指针表 `0xC09A6554 + key×4`：`5=Neutral, 6=Portrait, 7=Landscape, 8=Cinematic, 9=WarmGold, 10=TealAndOrange, 11=SunsetRed, 12=ForestGreen, 13=PowderBlue, 14=FCBlue, 15=FCYellow`。",
        "  - `24 ≤ key ≤ 33` → `DuoTone`（共 10 组不同色调曲线预设）。",
        "  - `key == 36` → `OFF`。",
        "- **曲线目录与对比度偏移（`0xC02D4F80` + `0xC02D11B8` + `0xC02D4628`）**：",
        "  - `curve_adjustment (+0x78)` 中 `Contrast = 0 (key=0)` 对应偏移 `0`，`-5..+5` 对应 `-5..+5`；单通道模式读取 `base_idx + offset`，三通道模式读取 `base_idx + 3*offset + {0,1,2}`。",
        "  - 452 条曲线槽位（`0..451`）精确严丝合缝地被 8 组单通道（×11 档 = 88）、11 组三通道（×11 档 × 3 = 363）与 `key=34`（1 槽）完全占满。",
        "",
        "## 2. 16 种原厂 Color Mode 总览对比表",
        "",
        "| UI | 模式名称 | 固件标识 | ISP Key | M1=M2 | 3ch曲线 | 曲线槽位 (Contrast=0) | γ 估计 | YCMAT 色度增益 | CEQ ORG标准 | CEQ ΔHmax | CEQ Sat 范围 | fp L 合规问题 |",
        "|---:|---|---|---:|:---:|:---:|---|---:|---:|:---:|---:|---|---|",
    ]

    for m in modes:
        s = m["summary"]
        slots_str = ",".join(str(x) for x in s["curve_slots"])
        sat_str = f"{s['ceq_sat_range'][0]:.2f}×~{s['ceq_sat_range'][1]:.2f}×"
        if not s["ceq_org_standard"]:
            sat_str += f" *(ORG_S={s['ceq_org_sat_base']})*"
        issues_str = "无" if not s["fp_l_issues"] else f"{len(s['fp_l_issues'])} 项（{'；'.join(s['fp_l_issues'])}）"
        lines.append(
            f"| {m['ui_index']} | **{m['name']}** | `{m['fw_name']}` | `{m['isp_key']}` | "
            f"{'是' if s['m1_eq_m2'] else '否'} | {'是' if s['three_channel_curve'] else '否'} | "
            f"`[{slots_str}]` | {s['curve_gamma_est']:.3f} | {s['ycmat_chroma_gain']:.3f}× | "
            f"{'是' if s['ceq_org_standard'] else '**否**'} | {s['ceq_hue_max_deg']:.2f}° | "
            f"{sat_str} | {issues_str} |"
        )

    # Structural insights
    m1_ne_m2 = [m["name"] for m in modes if not m["summary"]["m1_eq_m2"]]
    m1_eq_m2 = [m["name"] for m in modes if m["summary"]["m1_eq_m2"]]
    ch3_modes = [m["name"] for m in modes if m["summary"]["three_channel_curve"]]
    shared_16 = [m["name"] for m in modes if m["summary"]["curve_slots"] == [16]]
    non_std_org = [m["name"] for m in modes if not m["summary"]["ceq_org_standard"]]

    lines.extend([
        "",
        "## 3. 核心架构发现（SIGMA 色彩科学拆解）",
        "",
        f"1. **亮度/色度矩阵解耦（`M1 ≠ M2`）是彩色模式的常态**：",
        f"   - **13 个彩色模式**（{', '.join(m1_ne_m2)}）全部采用 **`M1 = Identity` 保护亮度、仅由 `M2` 塑形色度**。",
        f"   - 仅 **{', '.join(m1_eq_m2)}** 保持 `M1 == M2`（其中 `Duotone` 使用灰度权重矩阵使全图先单色化）。",
        f"2. **3 通道独立曲线（`curve_multiplier_keys`）极为克制**：",
        f"   - 16 个官方模式中仅 **{', '.join(ch3_modes)}**（加上未列在主表的内部 `Key 34` 和其余 9 个 `Duotone` 变体 `Keys 25..33`）开启了三通道独立 2048 点曲线。",
        f"   - 其余 14 个模式全部采用 R/G/B 共享单通道曲线。",
        f"3. **8 个彩色模式共享同一条色调曲线（Slot 16）**：",
        f"   - **{', '.join(shared_16)}** 在 `Contrast = 0` 时完全共用第 `16` 号曲线（γ≈0.319），彼此间的风格差异 100% 来自 **`M2` 色彩矩阵 + `YCMAT` + 24 色相 `CEQ`**。",
        f"4. **非标准 `CEQ ORG` 参考环（Cinema 与 Teal & Orange）**：",
        f"   - **{', '.join(non_std_org)}** 在固件 `CEQ` 表的 `ORG_S` 平面填入了 **`1024`**（而非标准 `683`），即硬件以 1.5× 参考半径计算增益；因此读取其 `TGT_S` 约 `864..1120` 时，实际相对饱和度增益为 `0.84×~1.09×`（在 Studio 编辑器中若直接以 `683` 为分母则显示为 `1.27×~1.64×`）。",
        f"5. **原厂边界值与 `import_jft.py` 校验**：",
        f"   - `Warm Gold`（9）、`Powder Blue`（13）、`Duotone`（24）原厂 2048 点曲线末端出现 `8191`（比 JFT 上限 `8190` 多 1 个码值）；`Powder Blue`（13）和 `FOV Classic Blue`（14）的 CEQ 相邻最小步长为 `682` words（`3.746°`，略低于 `import_jft.py` 的整数向上取整阈值 `683`）。加载后只需将曲线末点限幅到 `8190` 并拉开 1 个 word 的色相步长即可导出合法 `CAM1` SD 卡包。",
        "",
        "## 4. 各原厂模式“调色配方”逐项拆解",
        "",
    ])

    for m in modes:
        s = m["summary"]
        yc = m["hw"]["ycmat"]
        org_desc = "标准 (683)" if s["ceq_org_standard"] else f"非标准 (S={s['ceq_org_sat_base']})"
        lines.extend([
            f"### {m['ui_index'] + 1}. {m['name']}（`{m['fw_name']}` · ISP Key `{m['isp_key']}`）",
            "",
            f"- **配方概述**：{_mode_recipe_summary(m)}",
            f"- **曲线特性**：{'3 通道独立' if s['three_channel_curve'] else '单通道共享'} · "
            f"槽位 `{s['curve_slots']}` · γ≈`{s['curve_gamma_rgb']}` · 范围 `[{s['tone_min']}..{s['tone_max']}]`",
            f"- **YCMAT**：`Yr={yc[0]}, Yg={yc[1]}, Yb={yc[2]}` · "
            f"`Cb_r={yc[3]}, Cb_b={yc[4]}, Cr_r={yc[5]}, Cr_b={yc[6]}`（色度增益 `{s['ycmat_chroma_gain']:.3f}×`）",
            f"- **CEQ 特征**：`ORG` {org_desc} · " + "；".join(_ceq_highlights(m)),
            "",
            "**M2（色度路径 3×3 Q9，行优先）**：",
            "```text",
            _fmt_mat3(s["m2_row_major"]),
            "```",
        ])
        if not s["m1_eq_m2"]:
            lines.extend([
                "**M1（亮度路径 3×3 Q9，行优先）**：",
                "```text",
                _fmt_mat3(s["m1_row_major"]),
                "```",
            ])
        lines.append("")

    lines.extend([
        "## 5. 附录：全部 36 个 `curve_mode` ISP Key 完整目录",
        "",
        "| ISP Key | 归属模式 | 3ch | curve_base | M1=M2 | M2 行优先 Q9 | YCMAT Chroma (Cb_r, Cb_b, Cr_r, Cr_b) |",
        "|---:|---|:---:|---:|:---:|---|---|",
    ])
    for entry in all_keys:
        s = entry["summary"]
        yc = entry["hw"]["ycmat"]
        m2_short = ",".join(str(x) for x in s["m2_row_major"])
        yc_short = f"({yc[3]}, {yc[4]}, {yc[5]}, {yc[6]})"
        lines.append(
            f"| {entry['isp_key']} | {entry['name']} | "
            f"{'是' if s['three_channel_curve'] else '否'} | {s['curve_base_idx']} | "
            f"{'是' if s['m1_eq_m2'] else '否'} | `[{m2_short}]` | `{yc_short}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=None, help="Path to MAIN_c0000000.bin")
    parser.add_argument("--data", type=Path, default=None, help="Path to DATA_c2f06a00.bin")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output Markdown report path")
    args = parser.parse_args()

    main_path = args.main or NC.find_main_image()
    data_path = args.data or NC.find_data_image()
    if main_path is None or data_path is None:
        print("Error: fp L 3.02 MAIN/DATA images not found (pass --main/--data or set $FPL_MAIN/$FPL_DATA).", file=sys.stderr)
        return 1

    main_bytes = main_path.read_bytes()
    data_bytes = data_path.read_bytes()
    modes = SM.extract_stock_modes(main_bytes, data_bytes)
    all_keys = SM.extract_all_isp_keys(main_bytes, data_bytes)

    report = render_markdown(modes, all_keys)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(f"Wrote {len(modes)} official modes ({len(all_keys)} total ISP keys) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
