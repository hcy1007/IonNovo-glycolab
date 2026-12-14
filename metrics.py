# -*- coding: utf-8 -*-
"""
统一评估脚本：对 denovo2.py 输出的 TSV 计算
  1. 氨基酸精确率 AA precision = 正确氨基酸数 / 预测氨基酸总数
  2. 氨基酸召回率 AA recall     = 正确氨基酸数 / 真实氨基酸总数
  3. 肽段召回率 peptide recall  = 完全匹配肽段数 / 肽段总数
所有模型（含新增基线）使用同一脚本、同一口径，保证对比公平。
判定口径与 DeepNovo / NovoBench / Casanovo 一致：基于氨基酸质量的
前缀 + 后缀最长质量匹配，I/L 统一归一化为 L，可处理长度不一致。
用法：
  python metrics.py --input 预测结果.tsv
  python metrics.py --input 预测结果.tsv --json 指标.json
"""
import argparse
import json
import re
import numpy as np
import pandas as pd

# 归一化后的常规氨基酸残基质量（单同位素，I 已并入 L）
AA_MASS = {
    "G": 57.021464, "A": 71.037114, "S": 87.032029, "P": 97.052764,
    "V": 99.068414, "T": 101.047680, "C": 103.009185, "L": 113.084064,
    "N": 114.042930, "D": 115.026940, "Q": 128.058580, "K": 128.094963,
    "E": 129.042590, "M": 131.040485, "H": 137.058912, "F": 147.068414,
    "R": 156.101111, "Y": 163.063330, "W": 186.079313, "Z": 147.035400,
}


def norm_pep(x):
    """仅保留字母、大写、I 归一化为 L。"""
    s = re.sub(r"[^A-Za-z]", "", str(x)).upper().replace("I", "L")
    return s


def match_prefix(true, pred, cum_thr=0.5, ind_thr=0.1):
    """最长质量匹配前缀，返回逐位置命中布尔与已配对位置数。"""
    hits = np.zeros(max(len(true), len(pred)), dtype=bool)
    i = j = 0
    cum_t = cum_p = 0.0
    while i < len(true) and j < len(pred):
        mt = AA_MASS.get(true[i], 0.0)
        mp = AA_MASS.get(pred[j], 0.0)
        if abs(cum_t + mt - cum_p - mp) < cum_thr:
            hits[max(i, j)] = abs(mt - mp) < ind_thr
            i += 1
            j += 1
            cum_t += mt
            cum_p += mp
        elif cum_p + mp > cum_t + mt:
            i += 1
            cum_t += mt
        else:
            j += 1
            cum_p += mp
    return hits, i, j


def aa_match(true, pred, cum_thr=0.5, ind_thr=0.1):
    """前缀 + 后缀双向质量匹配，返回 (命中数, 是否完全匹配)。"""
    if len(pred) == 0:
        return 0, False
    hits, i, j = match_prefix(true, pred, cum_thr, ind_thr)
    full = (len(true) == len(pred))
    if not full:
        # 最长质量匹配后缀
        stop = np.argwhere(~hits)[0] if (~hits).any() else 0
        ii, jj = len(true) - 1, len(pred) - 1
        cum_t = cum_p = 0.0
        while ii >= stop and jj >= stop:
            mt = AA_MASS.get(true[ii], 0.0)
            mp = AA_MASS.get(pred[jj], 0.0)
            if abs(cum_t + mt - cum_p - mp) < cum_thr:
                if abs(mt - mp) < ind_thr:
                    hits[max(ii, jj)] = True
                ii -= 1
                jj -= 1
                cum_t += mt
                cum_p += mp
            elif cum_p + mp > cum_t + mt:
                ii -= 1
                cum_t += mt
            else:
                jj -= 1
                cum_p += mp
    n_correct = int(hits.sum())
    is_full = (n_correct == len(true) == len(pred))
    return n_correct, is_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="denovo2.py 输出的 TSV")
    ap.add_argument("--json", default=None, help="可选：把指标写入该 JSON 文件")
    args = ap.parse_args()

    df = pd.read_csv(args.input, sep="\t").fillna("")
    n_true = n_pred = n_correct = n_full = 0

    for _, row in df.iterrows():
        true = norm_pep(row["TITLE"])
        pred = norm_pep(row["DENOVO"])
        if len(true) == 0:
            continue
        correct, is_full = aa_match(true, pred)
        n_correct += correct
        n_true += len(true)
        n_pred += len(pred)
        n_full += int(is_full)

    n_pep = sum(1 for _, r in df.iterrows() if len(norm_pep(r["TITLE"])) > 0)

    aa_precision = n_correct / (n_pred + 1e-8)
    aa_recall = n_correct / (n_true + 1e-8)
    peptide_recall = n_full / (n_pep + 1e-8)

    result = {
        "肽段总数": n_pep,
        "真实氨基酸总数": n_true,
        "预测氨基酸总数": n_pred,
        "正确氨基酸数": n_correct,
        "完全匹配肽段数": n_full,
        "AA_precision": round(aa_precision, 4),
        "AA_recall": round(aa_recall, 4),
        "Peptide_recall": round(peptide_recall, 4),
    }
    for k, v in result.items():
        print(f"{k}: {v}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
