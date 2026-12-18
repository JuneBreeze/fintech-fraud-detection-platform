"""为 XGBoost 冠军模型计算净收益最优决策阈值。

背景：原项目用 cost_threshold_optimiser.py 在「逻辑回归基线」的扫描结果上
按成本公式（FP×5 + FN×500）算出 0.97，再把 0.97 硬编码进业务指标层套用到
XGBoost 上——两个模型共用了一个不是自己算出来的阈值。

本脚本改为：让 XGBoost 基于自己的分数独立寻优，按「净收益最大」口径
（净收益 = 抓到金额 − 告警×$5 − 漏损金额）选出最优阈值，输出
reports/xgb_threshold_optimum.json，供 business_metrics.py 与看板读取。

复用 business_metrics 的 holdout 重建与阈值扫描函数，不重训模型。

用法：
    .\\.venv\\Scripts\\python.exe -m src.models.optimise_xgb_threshold
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.analytics import business_metrics as bm

MODEL_PATH = bm.MODEL_PATH                      # models/xgb.joblib
REPORTS_DIR = bm.REPORTS_DIR
OUT_JSON = REPORTS_DIR / "xgb_threshold_optimum.json"
COST_FP = bm.DEFAULTS["cost_fp_usd"]            # 告警人工成本，与业务层一致


def main() -> None:
    print("Loading XGBoost champion model...")
    model = joblib.load(MODEL_PATH)
    X_test, y_test = bm.reconstruct_holdout()
    df = bm.score_holdout(model, X_test, y_test)

    print("Computing 101-point sweep and selecting max net benefit...")
    sweep = bm.threshold_sweep(df, COST_FP, n_steps=101)

    # 净收益最大者胜出；sweep 每行的 net_financial_benefit 已按减漏损口径计算
    best = max(sweep, key=lambda r: r["net_financial_benefit"])

    payload = {
        "model": "xgb.joblib",
        "objective": "maximize net financial benefit = caught - alert*cost_fp - leaked",
        "cost_fp_usd": COST_FP,
        "best_threshold": float(best["threshold"]),
        "best_net_benefit": float(best["net_financial_benefit"]),
        "metrics_at_best": {
            "tp": int(best["tp"]),
            "fp": int(best["fp"]),
            "fn": int(best["fn"]),
            "alert_volume": int(best["alert_volume"]),
            "fraud_amount_caught": float(best["fraud_amount_caught"]),
            "fraud_amount_leaked": float(best["fraud_amount_leaked"]),
            "operational_cost": float(best["operational_cost"]),
            "catch_rate_dollar": float(best["catch_rate_dollar"]),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))

    print(
        f"Best threshold: {payload['best_threshold']:.2f} "
        f"| net benefit: ${payload['best_net_benefit']:,.0f} "
        f"| TP/FP/FN: {payload['metrics_at_best']['tp']} "
        f"{payload['metrics_at_best']['fp']} {payload['metrics_at_best']['fn']} "
        f"| alerts: {payload['metrics_at_best']['alert_volume']}"
    )
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
