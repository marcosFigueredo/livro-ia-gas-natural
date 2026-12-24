import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# Dados sintéticos de consumo horário de gás natural (m³/h)
rng = np.random.default_rng(42)
n = 600
prod = rng.uniform(40, 120, n)
temp = rng.uniform(15, 34, n)
press = rng.uniform(14, 22, n)
util = rng.choice([0, 1], size=n, p=[0.28, 0.72])
y = (42 + 0.95*prod + 10*np.sin((prod - 40)/18)
     - 0.75*(temp - 22) + 0.8*(press - 18) + 14*util + rng.normal(0, 4.5, n))

X = pd.DataFrame({"prod": prod, "temp": temp, "press": press, "util": util})
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)

# reg_lambda: regularização L2 das folhas; gamma: ganho mínimo por divisão
xgb = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                   reg_lambda=1.0, gamma=0.0, random_state=42).fit(X_tr, y_tr)
y_pred = xgb.predict(X_te)

mae = mean_absolute_error(y_te, y_pred)
rmse = np.sqrt(mean_squared_error(y_te, y_pred))
mape = np.mean(np.abs((y_te - y_pred) / y_te)) * 100
r2 = r2_score(y_te, y_pred)

print(f"Obs. 0 (teste) | Previsto: {y_pred[0]:.2f} | Real: {y_te[0]:.2f} m³/h")
print(f"MAE: {mae:.2f} m³/h | RMSE: {rmse:.2f} m³/h | MAPE: {mape:.2f}% | R²: {r2:.4f}")
imp = pd.Series(xgb.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Importância:", " | ".join(f"{k}: {v:.3f}" for k, v in imp.items()))
