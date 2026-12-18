"""Bootstrap 置信区间（P3-2 统计稳定性）：给 holdout 指标补上 95% 区间。

为什么做
--------
holdout 测试集只有 98 笔欺诈。PR-AUC / 美元捕获率 / 净收益 这些数字都是
"这一份抽样上的点估计"——换一批抽样，数字可能差不少。Bootstrap 用有放回
重抽样模拟"如果重来一次测试集，指标大概落在什么范围"。

做法（分层 bootstrap，保持正负样本比例不变）
------------------------------------------
1. 把 holdout 拆成正例（98 笔欺诈）和负例（56,864 笔正常）；
2. 正例有放回抽 98 个、负例有放回抽 56,864 个，拼成一个"新测试集"；
3. 在"新测试集"上重算指标；重复 B 次（默认 1000）；
4. 取 2.5% / 97.5% 分位数作为 95% 置信区间。

只读现有产物，不改动任何其他报告。
输出：reports/bootstrap_ci.json
用法：.\\.venv\\Scripts\\python.exe -m src.models.bootstrap_ci
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.analytics import business_metrics as bm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = PROJECT_ROOT / "reports" / "bootstrap_ci.json"
N_BOOT = 1000
SEED = 42


def main() -> None:
    threshold = bm.load_optimum_threshold()
    cost_fp = bm.DEFAULTS["cost_fp_usd"]
    model = joblib.load(bm.MODEL_PATH)
    X_test, y_test = bm.reconstruct_holdout()
    scored = bm.score_holdout(model, X_test, y_test)

    # ---- 点估计（全量 holdout） ----
    point_m = bm.metrics_at_threshold(scored, threshold, cost_fp)
    point_pr_auc = float(average_precision_score(scored["y_true"], scored["score"]))
    point_top = bm.decile_lift_table(scored)[0]
    print(
        f"Point estimates @ thr={threshold:.2f}: PR-AUC={point_pr_auc:.4f} "
        f"catch$={point_m['catch_rate_dollar']*100:.1f}% "
        f"net=${point_m['net_financial_benefit']:,.0f} "
        f"top-decile={point_top['pct_of_total_fraud_count']:.1f}%"
    )

    # ---- 分层 bootstrap：正例、负例分别有放回重抽样 ----
    pos = scored[scored["y_true"] == 1].reset_index(drop=True)
    neg = scored[scored["y_true"] == 0].reset_index(drop=True)
    rng = np.random.default_rng(SEED)

    pr_aucs, catch_dollars, nets, top_caps = [], [], [], []
    for i in range(N_BOOT):
        idx_p = rng.integers(0, len(pos), len(pos))
        idx_n = rng.integers(0, len(neg), len(neg))
        sample = pd.concat([pos.iloc[idx_p], neg.iloc[idx_n]], ignore_index=True)
        pr_aucs.append(float(average_precision_score(sample["y_true"], sample["score"])))
        m = bm.metrics_at_threshold(sample, threshold, cost_fp)
        catch_dollars.append(float(m["catch_rate_dollar"]))
        nets.append(float(m["net_financial_benefit"]))
        top_caps.append(float(bm.decile_lift_table(sample)[0]["pct_of_total_fraud_count"]))
        if (i + 1) % 200 == 0:
            print(f"  bootstrap {i + 1}/{N_BOOT} ...")

    def summarize(arr: list[float], point: float) -> dict:
        a = np.asarray(arr, dtype=float)
        return {
            "point": float(point),
            "bootstrap_mean": float(a.mean()),
            "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)),
            "ci95_half_width": float((np.percentile(a, 97.5) - np.percentile(a, 2.5)) / 2),
        }

    payload = {
        "method": "stratified bootstrap (positives and negatives resampled with replacement separately)",
        "n_boot": N_BOOT,
        "seed": SEED,
        "threshold": threshold,
        "holdout": {
            "n_transactions": int(len(scored)),
            "n_fraud": int((scored["y_true"] == 1).sum()),
        },
        "metrics": {
            "pr_auc": summarize(pr_aucs, point_pr_auc),
            "catch_rate_dollar": summarize(catch_dollars, float(point_m["catch_rate_dollar"])),
            "net_financial_benefit": summarize(nets, float(point_m["net_financial_benefit"])),
            "top_decile_capture_pct": summarize(top_caps, float(point_top["pct_of_total_fraud_count"])),
        },
        "note": (
            "95% CI = 2.5%/97.5% percentile of bootstrap distribution. "
            "Wide intervals reflect only 98 fraud cases in the holdout; "
            "intervals describe sampling uncertainty, not model drift."
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== 95% bootstrap CI ===")
    for k, v in payload["metrics"].items():
        print(
            f"{k:>26}: point={v['point']:.4f}  CI=[{v['ci95_low']:.4f}, {v['ci95_high']:.4f}]"
        )
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
