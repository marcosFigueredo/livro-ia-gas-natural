import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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

# Padronização das entradas e da saída, seguida da rede 4-32-16-1 com ReLU
rede = make_pipeline(StandardScaler(), MLPRegressor(
    hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
    learning_rate_init=0.001, max_iter=2000, random_state=42))
mlp = TransformedTargetRegressor(regressor=rede, transformer=StandardScaler())
mlp.fit(X_tr, y_tr)
y_pred = mlp.predict(X_te)

mae = mean_absolute_error(y_te, y_pred)
rmse = np.sqrt(mean_squared_error(y_te, y_pred))
mape = np.mean(np.abs((y_te - y_pred) / y_te)) * 100
r2 = r2_score(y_te, y_pred)

print(f"Obs. 0 (teste) | Previsto: {y_pred[0]:.2f} | Real: {y_te[0]:.2f} m³/h")
print(f"MAE: {mae:.2f} m³/h | RMSE: {rmse:.2f} m³/h | MAPE: {mape:.2f}% | R²: {r2:.4f}")
camadas = mlp.regressor_[-1]
n_par = sum(w.size for w in camadas.coefs_ + camadas.intercepts_)
print(f"Parâmetros: {n_par} | Épocas: {camadas.n_iter_} | Perda final: {camadas.loss_:.4f}")
