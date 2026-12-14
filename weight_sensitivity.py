# -*- coding: utf-8 -*-
"""
IonNovo-score 权重敏感性分析（不重新训练、不重新解码、不读取原始谱图）。

仅读取 denovo2.py 已输出的 validation TSV：其中每个预测肽已保存四个分项
（模型置信度 token、前体质量 mass、碎片证据 fragment、离子淌度 mobility），
本脚本对这些“现成分项”按不同权重重新加权，得到各组组合分数与预期错误数，
再与观测编辑距离比较，输出：
  1. 校准 RMSE（预期错误数 vs 观测编辑距离）
  2. Spearman / Pearson 秩与线性相关（预期错误数 vs 观测编辑距离）

重算总分严格沿用 denovo2.py 的归一化逻辑：某分项缺失（或权重为 0）时，
分母只累加实际存在的权重，等价于论文公式 (1) 的指示变量 delta_i。

用法：
  python weight_sensitivity.py --input ..\..\代码\validation.tsv
  python weight_sensitivity.py --input <结果.tsv> --out <敏感性结果.csv>
"""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


# ----------------------------------------------------------------------
# 1. 基础工具：序列归一化、编辑距离、分项解析
# ----------------------------------------------------------------------
def norm_pep(x):
    """仅保留字母、大写、I 归一化为 L（与 metrics.py 口径一致）。"""
    s = "".join(ch for ch in str(x) if ch.isalpha()).upper()
    return s.replace("I", "L")


def levenshtein(a, b):
    """标准 Levenshtein 编辑距离：替换/插入/删除的最小次数。"""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(
                prev[j] + 1,       # 删除
                cur[j - 1] + 1,    # 插入
                prev[j - 1] + cost  # 替换
            )
        prev = cur
    return prev[m]


def to_float(x):
    """把单元格安全转为 float；空值/非数值返回 NaN。"""
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def parse_positional(x):
    """解析 Positional Score 数组字符串，返回逐位置概率列表。"""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [float(v) for v in x]
    s = str(x).strip()
    try:
        v = ast.literal_eval(s)
        return [float(z) for z in v]
    except (ValueError, SyntaxError):
        nums = [z.strip() for z in s.strip("[]").split(",") if z.strip()]
        return [float(z) for z in nums]


# ----------------------------------------------------------------------
# 2. 权重方案：(方案ID, 中文说明, token, mass, fragment, mobility)
#    权重为 0 表示留一移除；分母按实际存在项自动归一化。
# ----------------------------------------------------------------------
WEIGHT_SCHEMES = [
    ("Default",        "默认权重（论文设置）",        0.40, 0.25, 0.25, 0.10),
    ("Equal",          "四项等权",                    0.25, 0.25, 0.25, 0.25),
    # 留一移除（leave-one-out）
    ("wo_model",       "移除模型置信度",              0.00, 0.25, 0.25, 0.10),
    ("wo_mass",        "移除前体质量项",              0.40, 0.00, 0.25, 0.10),
    ("wo_fragment",    "移除碎片证据项",              0.40, 0.25, 0.00, 0.10),
    ("wo_mobility",    "移除淌度项（等同无淌度）",    0.40, 0.25, 0.25, 0.00),
    # 权重扰动（保持和为 1，±0.1 量级）
    ("pert_model_up",  "提高模型置信度",              0.50, 0.20, 0.20, 0.10),
    ("pert_model_dn",  "降低模型置信度",              0.30, 0.30, 0.30, 0.10),
    ("pert_frag_up",   "提高碎片证据权重",            0.30, 0.20, 0.40, 0.10),
    ("pert_mob_up",    "提高淌度权重",                0.35, 0.20, 0.20, 0.25),
    # 单项极端（验证单项上限，呼应图 4E）
    ("only_model",     "仅模型置信度",                1.00, 0.00, 0.00, 0.00),
    ("only_mass",      "仅前体质量",                  0.00, 1.00, 0.00, 0.00),
    ("only_fragment",  "仅碎片证据",                  0.00, 0.00, 1.00, 0.00),
    ("only_mobility",  "仅离子淌度",                  0.00, 0.00, 0.00, 1.00),
]


def recompute(terms, weights):
    """
    按 denovo2.py 逻辑重算组合分数。
    terms / weights: 四项顺序 token, mass, fragment, mobility。
    缺失项（NaN）或权重为 0 时不参与，分母只累加有效权重。
    """
    num = 0.0
    den = 0.0
    for s, w in zip(terms, weights):
        if w > 0 and not np.isnan(s):
            num += w * s
            den += w
    return num / den if den > 0 else 0.0


# ----------------------------------------------------------------------
# 3. 主流程
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="denovo2.py 输出的 TSV")
    ap.add_argument("--out", default=None, help="可选：结果 CSV 输出路径")
    args = ap.parse_args()

    df = pd.read_csv(args.input, sep="\t")
    n_total = len(df)

    # 解析四个分项与观测编辑距离
    token, mass, frag, mob = [], [], [], []
    obs_err, pred_len = [], []
    for _, row in df.iterrows():
        pos = parse_positional(row["Positional Score"])
        token.append(float(np.mean(pos)) if pos else np.nan)
        mass.append(to_float(row["Mass Score"]))
        frag.append(to_float(row["Fragment Score"]))
        mob.append(to_float(row["Mobility Score"]))

        true = norm_pep(row["TITLE"])
        pred = norm_pep(row["DENOVO"])
        obs_err.append(levenshtein(true, pred))
        pred_len.append(len(pred))

    data = pd.DataFrame({
        "token": token, "mass": mass, "fragment": frag,
        "mobility": mob, "obs_edit": obs_err, "L_pred": pred_len,
    })
    y = data["obs_edit"].to_numpy(dtype=float)

    rows = []
    for scheme, desc, w_tok, w_mass, w_frag, w_mob in WEIGHT_SCHEMES:
        w = [w_tok, w_mass, w_frag, w_mob]
        scores = data.apply(
            lambda r: recompute(
                [r["token"], r["mass"], r["fragment"], r["mobility"]], w),
            axis=1,
        ).to_numpy(dtype=float)
        # 预期错误数：预测长度 × (1 - 组合分数)，与公式 (9) 一致
        exp_err = data["L_pred"].to_numpy(dtype=float) * (1.0 - scores)

        rmse = float(np.sqrt(np.mean((exp_err - y) ** 2)))
        rho = float(spearmanr(exp_err, y)[0])
        pear = float(pearsonr(exp_err, y)[0])

        rows.append({
            "Scheme": scheme,
            "Description": desc,
            "w_model": w_tok,
            "w_mass": w_mass,
            "w_fragment": w_frag,
            "w_mobility": w_mob,
            "Calibration_RMSE": round(rmse, 4),
            "Spearman": round(rho, 4),
            "Pearson": round(pear, 4),
        })

    res = pd.DataFrame(rows)

    # 控制台输出
    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 200)
    print("输入文件: {}  | 预测肽数: {}".format(args.input, n_total))
    print(res.to_string(index=False))

    # 锚点校验：默认权重应复现论文报告的相关性（Spearman 0.638 / Pearson 0.812）
    base = res[res["Scheme"] == "Default"].iloc[0]
    print("\n[锚点校验] 默认权重: Spearman = {}, Pearson = {}, RMSE = {}"
          .format(base["Spearman"], base["Pearson"], base["Calibration_RMSE"]))
    print("论文报告: Spearman = 0.638, Pearson = 0.812（数值接近即说明口径一致）")

    if args.out:
        res.to_csv(args.out, index=False, encoding="utf-8-sig")
        print("\n结果已写入: {}".format(args.out))


if __name__ == "__main__":
    main()
