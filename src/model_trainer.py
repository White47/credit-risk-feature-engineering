# src/model_trainer.py
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

def train_and_evaluate(X, y):
    """
    使用5折交叉验证评估XGBoost模型AUC
    注意：禁用 early_stopping，避免与 cross_val_score 冲突
    """
    model = XGBClassifier(
        max_depth=6,
        learning_rate=0.05,
        n_estimators=500,
        eval_metric='auc',
        early_stopping_rounds=None,  # ← 关键！显式关闭
        random_state=42,
        use_label_encoder=False
    )
    scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc', n_jobs=-1)
    return scores.mean(), scores.std()