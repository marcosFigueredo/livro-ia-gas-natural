import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Dados sintéticos de monitoramento de gasoduto (0 = normal, 1 = anômalo)
rng = np.random.default_rng(42)
n = 800
y = rng.choice([0, 1], size=n, p=[0.82, 0.18])
queda_p = 1.2 + 0.9 * y + rng.normal(0, 0.45, n)
desvio_q = 0.0 + 3.2 * y + rng.normal(0, 2.0, n)
ruido_ac = 0.35 + 0.25 * y + rng.normal(0, 0.16, n)
temp_c = 24.0 - 0.6 * y + rng.normal(0, 2.5, n)

X = pd.DataFrame({
    "queda_p": queda_p, "desvio_q": desvio_q,
    "ruido_ac": ruido_ac, "temp_c": temp_c,
})
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, shuffle=False)

rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
y_pred = rf.predict(X_te)
y_prob = rf.predict_proba(X_te)[:, 1]

acc, prec = accuracy_score(y_te, y_pred), precision_score(y_te, y_pred)
rec, f1 = recall_score(y_te, y_pred), f1_score(y_te, y_pred)
auc = roc_auc_score(y_te, y_prob)

print(f"Obs. 0 (teste) | Prob.: {y_prob[0]:.2f} | Prev.: {y_pred[0]} | Real: {y_te[0]}")
print(f"Acc: {acc:.3f} | Prec: {prec:.3f} | Sens: {rec:.3f} | F1: {f1:.3f} | AUC: {auc:.4f}")
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Importância:", " | ".join(f"{k}: {v:.3f}" for k, v in imp.items()))
