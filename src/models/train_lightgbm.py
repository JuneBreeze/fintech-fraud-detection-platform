"""LightGBM 同口径对照模型。

目的：验证 XGBoost 冠军不是"单一实现"的偶然。

重要说明（第一次试跑后的修正）：
- LightGBM 对 scale_pos_weight 的敏感度与 XGBoost 不同：直接把 XGB 的
  scale_pos_weight≈577 套过来，PR-AUC 会从 ~0.85 掉到 0.67（leaf-wise 树
  在极端正类权重下容易过拟合）。
- 因此这里不在测试集上调参，而是只在训练集内部做 5 折分层 CV，从候选权重
  [1, 5, 20, 50, 100] 中按 CV PR-AUC 选一个（规则：均值最高，1 个标准差内
  取更小的权重），再用全训练集重训、只在测试集上评估一次。

其余口径与 train_xgb.py 一致：
- 同一份特征 parquet、同一个分层 80/20 切分（random_state=42, stratify=y）
- 同样输出 PR-AUC / ROC-AUC / @0.5 混淆矩阵
- 额外按净收益口径（caught - alert*$5 - leaked）独立扫描 101 个阈值

产物：
- models/lightgbm.joblib
- reports/lightgbm_metrics.json

用法：
    .\\.venv\\Scripts\\python.exe -m src.models.train_lightgbm
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

try:
    import lightgbm as lgb
except ImportError as e:
    raise SystemExit("lightgbm is not installed. Run: pip install lightgbm") from e

from src.analytics import business_metrics as bm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "creditcard_features.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
COST_FP = bm.DEFAULTS["cost_fp_usd"]


def build_model(scale_pos_weight: float) -> lgb.LGBMClassifier:
    """超参与 XGBoost 尽量对齐（树数/深度/学习率/采样/正则）。"""
    return lgb.LGBMClassifier(
        n_estimators=400,
        max_depth=4,
        num_leaves=15,              # 2^max_depth - 1，避免 leaf-wise 叶子过多
        learning_rate=0.05,
        subsample=0.9,
        subsample_freq=1,           # LightGBM 需显式打开 bagging_freq 才会做行采样
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_samples=20,
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def main() -> None:
    if not FEATURES_PATH.exists():
        raise SystemExit(f"Missing features file: {FEATURES_PATH}. Run: python src/features/build_features.py")

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = pd.read_parquet(FEATURES_PATH)
    if "Class" not in df.columns:
        raise SystemExit("Expected 'Class' column in features parquet.")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # 与 train_xgb.py 完全相同的分层切分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1) 在训练集内部做 5 折分层 CV 选择 scale_pos_weight（不碰测试集）
    #    5 折比单次 20% 验证更稳（训练集只有 ~394 笔欺诈，单次验证集正例太少）
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = [1.0, 5.0, 20.0, 50.0, 100.0]
    cv_results: dict[str, dict] = {}
    print("Selecting scale_pos_weight via 5-fold CV on training split...")
    for w in candidates:
        fold_scores = []
        for fit_idx, val_idx in skf.split(X_train, y_train):
            m = build_model(w)
            m.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
            p = m.predict_proba(X_train.iloc[val_idx])[:, 1]
            fold_scores.append(float(average_precision_score(y_train.iloc[val_idx], p)))
        mean_pr, std_pr = float(np.mean(fold_scores)), float(np.std(fold_scores))
        cv_results[f"{w:.1f}"] = {"mean_pr_auc": round(mean_pr, 4), "std_pr_auc": round(std_pr, 4)}
        print(f"  spw={w:6.1f} -> CV PR-AUC={mean_pr:.4f} +/- {std_pr:.4f}")

    # 选择规则：均值最高者；若与最高者差距在 1 个标准差内，选更小的权重（更简单）
    best_w_raw = max(candidates, key=lambda w: cv_results[f"{w:.1f}"]["mean_pr_auc"])
    best_mean = cv_results[f"{best_w_raw:.1f}"]["mean_pr_auc"]
    best_std = cv_results[f"{best_w_raw:.1f}"]["std_pr_auc"]
    eligible = [w for w in candidates if best_mean - cv_results[f"{w:.1f}"]["mean_pr_auc"] <= best_std]
    best_w = float(min(eligible))
    print(f"Selected scale_pos_weight={best_w:.1f} (tie-break: within 1 std -> smaller weight)")

    # 2) 用全训练集重训最终模型
    model = build_model(best_w)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, proba))
    roc_auc = float(roc_auc_score(y_test, proba))

    preds = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds).tolist()

    # 3) 净收益口径独立寻优（与 XGB 的 optimise_xgb_threshold.py 同逻辑）
    scored = X_test.copy()
    scored["score"] = proba
    scored["y_true"] = y_test.values
    sweep = bm.threshold_sweep(scored, COST_FP, n_steps=101)
    best = max(sweep, key=lambda r: r["net_financial_benefit"])

    report = {
        "model": "lightgbm",
        "features_path": str(FEATURES_PATH),
        "test_size": 0.2,
        "random_state": 42,
        "scale_pos_weight_selected": float(best_w),
        "scale_pos_weight_cv_results": cv_results,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix_threshold_0_5": cm,
        "threshold": 0.5,
        "n_test": int(len(y_test)),
        "positives_test": int(y_test.sum()),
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

    model_path = MODELS_DIR / "lightgbm.joblib"
    report_path = REPORTS_DIR / "lightgbm_metrics.json"
    joblib.dump(model, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved model: {model_path}")
    print(f"Saved report: {report_path}")
    print(f"PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
    print(f"Confusion Matrix @0.5: {cm}")
    print(
        f"Best threshold (net-benefit): {report['best_threshold']:.2f} "
        f"| net benefit: ${report['best_net_benefit']:,.0f} "
        f"| TP/FP/FN: {report['metrics_at_best']['tp']} "
        f"{report['metrics_at_best']['fp']} {report['metrics_at_best']['fn']} "
        f"| alerts: {report['metrics_at_best']['alert_volume']}"
    )


if __name__ == "__main__":
    main()
