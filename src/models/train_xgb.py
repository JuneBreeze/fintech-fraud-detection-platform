from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

try:
    import xgboost as xgb
except ImportError as e:
    raise SystemExit("xgboost is not installed. Run: pip install xgboost") from e


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "creditcard_features.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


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

    # Use stratified split because fraud is rare
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Class imbalance handling   处理不平衡的数据（欺诈的样本相较正常样本少很多）
    pos = int(y_train.sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=400,       #预测器，，即树的个数为400
        max_depth=4,            #最大深度，每棵树最深为4层
        learning_rate=0.05,     #学习率
        subsample=0.9,          #子样本，每棵树用 90% 的样本训练
        colsample_bytree=0.9,   #每棵树用 90% 的特征
        reg_lambda=1.0,         #L2正则化
        min_child_weight=1,     #叶子节点最小样本权重和
        gamma=0.0,              #分裂所需的最小损失减少
        objective="binary:logistic",
        tree_method="hist",     #直方图算法，训练更快
        n_jobs=-1,              #用所有 CPU 核心
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pr_auc = float(average_precision_score(y_test, proba))
    roc_auc = float(roc_auc_score(y_test, proba))

    # default threshold 0.5
    preds = (proba >= 0.5).astype(int)
    cm = confusion_matrix(y_test, preds).tolist()   #这里只是顺便算一下 0.5 阈值的结果。真正的成本优化阈值在下一个脚本

    report = {
        "model": "xgboost",
        "features_path": str(FEATURES_PATH),
        "test_size": 0.2,
        "random_state": 42,
        "scale_pos_weight": float(scale_pos_weight),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix_threshold_0_5": cm,
        "threshold": 0.5,
        "n_test": int(len(y_test)),
        "positives_test": int(y_test.sum()),
    }

    model_path = MODELS_DIR / "xgb.joblib"
    report_path = REPORTS_DIR / "xgb_metrics.json"

    joblib.dump(model, model_path)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved model: {model_path}")
    print(f"Saved report: {report_path}")
    print(f"PR-AUC: {pr_auc}")
    print(f"ROC-AUC: {roc_auc}")
    print(f"Confusion Matrix @0.5: {cm}")


if __name__ == "__main__":
    main()
