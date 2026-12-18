"""OOT（Out-Of-Time）时间切分对照实验（只读验证，不改动任何现有产物）。

目的
----
现有主线用「随机分层 80/20」评估模型（train_xgb.py / business_metrics.py，
random_state=42, stratify=y）。随机切分把 0~48 小时的交易打乱后分到训练/测试，
训练集里含有大量"未来时段"的样本，评估结果可能偏乐观（时间泄漏）。

本脚本只读数据、只写一份新报告 `reports/oot_validation.json`，用来量化：
  ① 随机分层 holdout（现有产物）的指标
  ② 严格按时间：第 1 天（Time <= 24h）训练，第 2 天（Time > 24h）测试的 OOT 指标

实验设计（防止任何测试日信息泄漏）
----------------------------------
- 测试集（OOT）：Time > 86400s 的全部交易，**只在最后评估时用一次**。
- 训练池：Time <= 86400s 的第 1 天交易（约 14.5 万行、281 笔欺诈）。
- 阈值选择：第 1 天内部做 5 折分层 CV 得到袋外（OOF）分数，在 OOF 上做
  101 点扫描、按净收益最大选阈值——**不碰第 2 天标签**。
- 最终模型：用第 1 天全量数据重训一个同超参 XGBoost，在第 2 天 OOT 上评估。
- 另同时报告「OOT 上用固定 0.44 阈值」与「OOT 自身最优阈值（仅作诊断上限，
  生产中不可用，因为需要测试集标签）」。

超参与 train_xgb.py 完全一致，唯一区别是数据切分方式与规模。

用法：
    .\\.venv\\Scripts\\python.exe -m src.models.validate_oot
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

from src.analytics import business_metrics as bm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "creditcard_features.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS_DIR / "oot_validation.json"

COST_FP = bm.DEFAULTS["cost_fp_usd"]
DAY_SECONDS = 86400.0          # 24 小时 = 86400 秒（Time 列单位为秒）
RANDOM_THRESHOLD = 0.44        # 随机 holdout 上算出的阈值，用作对照


def build_model(scale_pos_weight: float, seed: int = 42) -> xgb.XGBClassifier:
    """与 train_xgb.py 完全一致的 XGBoost 超参。"""
    return xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1,
        gamma=0.0,
        objective="binary:logistic",
        tree_method="hist",
        n_jobs=-1,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
    )


def to_scored_df(X: pd.DataFrame, y: pd.Series, score: np.ndarray) -> pd.DataFrame:
    """构造 business_metrics 需要的最小打分表：score / y_true / Amount。"""
    out = pd.DataFrame({"Amount": X["Amount"].to_numpy(), "score": score, "y_true": y.to_numpy()})
    return out


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    X_all = df.drop(columns=["Class"])
    y_all = df["Class"].astype(int)

    # ---- 1. 时间切分：第 1 天训练，第 2 天 OOT 测试 ----
    train_mask = df["Time"] <= DAY_SECONDS
    X_tr, y_tr = X_all[train_mask].copy(), y_all[train_mask].copy()
    X_oot, y_oot = X_all[~train_mask].copy(), y_all[~train_mask].copy()
    print(
        f"Day-1 train pool: {len(X_tr):,} rows / {int(y_tr.sum())} fraud | "
        f"Day-2 OOT test: {len(X_oot):,} rows / {int(y_oot.sum())} fraud"
    )

    # 只用第 1 天数据算类别权重（不看第 2 天）
    spw_tr = float((y_tr == 0).sum() / max(int(y_tr.sum()), 1))

    # ---- 2. 第 1 天内部 5 折分层 CV，产出 OOF 分数用于选阈值 ----
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X_tr), dtype=float)
    for fold, (fit_idx, val_idx) in enumerate(skf.split(X_tr, y_tr), start=1):
        X_fit, y_fit = X_tr.iloc[fit_idx], y_tr.iloc[fit_idx]
        spw_fold = float((y_fit == 0).sum() / max(int(y_fit.sum()), 1))
        m = build_model(spw_fold)
        m.fit(X_fit, y_fit)
        oof[val_idx] = m.predict_proba(X_tr.iloc[val_idx])[:, 1]
        print(f"  CV fold {fold}/5 done")

    oof_df = to_scored_df(X_tr, y_tr, oof)
    cv_pr_auc = float(average_precision_score(y_tr, oof))
    cv_roc_auc = float(roc_auc_score(y_tr, oof))
    sweep = bm.threshold_sweep(oof_df, COST_FP, n_steps=101)
    best = max(sweep, key=lambda r: r["net_financial_benefit"])
    thr_oot = float(best["threshold"])
    print(f"CV OOF PR-AUC={cv_pr_auc:.4f} ROC-AUC={cv_roc_auc:.4f} | selected threshold={thr_oot:.2f}")

    # ---- 3. 用第 1 天全量重训最终模型，第 2 天 OOT 测试一次 ----
    final_model = build_model(spw_tr)
    final_model.fit(X_tr, y_tr)
    oot_score = final_model.predict_proba(X_oot)[:, 1]
    oot_pr_auc = float(average_precision_score(y_oot, oot_score))
    oot_roc_auc = float(roc_auc_score(y_oot, oot_score))
    oot_df = to_scored_df(X_oot, y_oot, oot_score)

    def eval_at(thr: float) -> dict:
        return bm.metrics_at_threshold(oot_df, thr, COST_FP)

    oot_at_oot_thr = eval_at(thr_oot)          # 阈值来自第 1 天 OOF，无泄漏
    oot_at_random_thr = eval_at(RANDOM_THRESHOLD)  # 随机口径阈值拿来对照
    oot_sweep = bm.threshold_sweep(oot_df, COST_FP, n_steps=101)
    oot_oracle = max(oot_sweep, key=lambda r: r["net_financial_benefit"])  # 仅诊断上限

    # ---- 4. 读取现有随机分层 holdout 产物做对照（只读） ----
    xgb_metrics = json.loads((REPORTS_DIR / "xgb_metrics.json").read_text())
    opt = json.loads((REPORTS_DIR / "xgb_threshold_optimum.json").read_text())
    bm_json = json.loads((REPORTS_DIR / "business_metrics.json").read_text())
    rand_m = bm_json["thresholds"]["cost_optimum"]

    def brief(m: dict) -> dict:
        keys = [
            "threshold", "tp", "fp", "fn", "alert_volume", "alert_rate_pct",
            "catch_rate_count", "catch_rate_dollar", "fraud_amount_total",
            "fraud_amount_caught", "fraud_amount_leaked", "operational_cost",
            "net_financial_benefit", "precision_count",
        ]
        return {k: (float(m[k]) if isinstance(m[k], float) else int(m[k])) for k in keys if k in m}

    payload = {
        "experiment": "out-of-time validation vs random stratified 80/20 holdout",
        "design": {
            "split": "Day-1 train: Time <= 86400s; Day-2 OOT test: Time > 86400s (no shuffle)",
            "threshold_selection": "5-fold stratified CV OOF on Day-1 only; 101-point sweep, maximize net benefit = caught - alert*$5 - leaked",
            "final_model": "XGBoost, same hyperparameters as train_xgb.py, trained on full Day-1",
            "cost_fp_usd": COST_FP,
            "leakage_guard": "Day-2 labels used only in the final OOT evaluation, never for model fit or threshold selection",
        },
        "data": {
            "total_rows": int(len(df)),
            "time_span_hours": float((df["Time"].max() - df["Time"].min()) / 3600),
            "day1_train_rows": int(len(X_tr)),
            "day1_train_fraud": int(y_tr.sum()),
            "day2_oot_rows": int(len(X_oot)),
            "day2_oot_fraud": int(y_oot.sum()),
        },
        "random_holdout_reference": {
            "split": "stratified 80/20 random, random_state=42 (existing artifacts)",
            "test_rows": int(xgb_metrics["n_test"]),
            "test_fraud": int(xgb_metrics["positives_test"]),
            "pr_auc": float(xgb_metrics["pr_auc"]),
            "roc_auc": float(xgb_metrics["roc_auc"]),
            "threshold": float(opt["best_threshold"]),
            "metrics_at_threshold": brief(rand_m),
        },
        "oot": {
            "cv_oof_pr_auc_day1": cv_pr_auc,
            "cv_oof_roc_auc_day1": cv_roc_auc,
            "selected_threshold": thr_oot,
            "pr_auc": oot_pr_auc,
            "roc_auc": oot_roc_auc,
            "metrics_at_selected_threshold": brief(oot_at_oot_thr),
            "metrics_at_random_threshold_0_44": brief(oot_at_random_thr),
            "oracle_on_oot_diagnostic_only": {
                "threshold": float(oot_oracle["threshold"]),
                "net_financial_benefit": float(oot_oracle["net_financial_benefit"]),
                "note": "uses OOT labels, upper-bound diagnostic only, NOT usable in production",
            },
        },
        "gap_random_minus_oot": {
            "pr_auc_delta": float(xgb_metrics["pr_auc"] - oot_pr_auc),
            "roc_auc_delta": float(xgb_metrics["roc_auc"] - oot_roc_auc),
            "net_benefit_delta_at_own_thresholds": float(
                rand_m["net_financial_benefit"] - oot_at_oot_thr["net_financial_benefit"]
            ),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Random stratified holdout (existing) ===")
    print(f"PR-AUC={xgb_metrics['pr_auc']:.4f} ROC-AUC={xgb_metrics['roc_auc']:.4f} thr={opt['best_threshold']:.2f}")
    print(
        f"alerts={rand_m['alert_volume']} caught=${rand_m['fraud_amount_caught']:,.0f} "
        f"leaked=${rand_m['fraud_amount_leaked']:,.0f} net=${rand_m['net_financial_benefit']:,.0f} "
        f"catch$={rand_m['catch_rate_dollar']*100:.1f}%"
    )
    print("\n=== OOT (Day-1 train -> Day-2 test) ===")
    print(f"PR-AUC={oot_pr_auc:.4f} ROC-AUC={oot_roc_auc:.4f} selected_thr={thr_oot:.2f}")
    print(
        f"alerts={oot_at_oot_thr['alert_volume']} caught=${oot_at_oot_thr['fraud_amount_caught']:,.0f} "
        f"leaked=${oot_at_oot_thr['fraud_amount_leaked']:,.0f} net=${oot_at_oot_thr['net_financial_benefit']:,.0f} "
        f"catch$={oot_at_oot_thr['catch_rate_dollar']*100:.1f}%"
    )
    print(f"Saved: {OUT_JSON}")
    print(
        f"\nGap (random - oot): PR-AUC {payload['gap_random_minus_oot']['pr_auc_delta']:+.4f}, "
        f"ROC-AUC {payload['gap_random_minus_oot']['roc_auc_delta']:+.4f}, "
        f"net ${payload['gap_random_minus_oot']['net_benefit_delta_at_own_thresholds']:+,.0f}"
    )


if __name__ == "__main__":
    main()
