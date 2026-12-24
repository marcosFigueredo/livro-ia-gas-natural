import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn

# Série horária sintética de consumo de gás natural (m³/h): 100 dias
rng = np.random.default_rng(42)
torch.manual_seed(42)
torch.set_num_threads(1)
n, L = 2400, 24
h = np.arange(n)
util = ((h // 24) % 7 < 5).astype(float)
temp = 25 + 4*np.sin(2*np.pi*(h - 9)/24) + rng.normal(0, 1, n)
ruido = np.zeros(n)
for t in range(1, n):
    ruido[t] = 0.8*ruido[t-1] + rng.normal(0, 3)
q = 110 + 14*np.sin(2*np.pi*(h - 8)/24) + 14*util - 0.75*(temp - 25) + ruido

# Janelas de 24 h: consumo, temperatura e dia útil da hora a ser prevista
Z = np.column_stack([q[:-1], temp[:-1], util[1:]])
n_tr = int(0.8*n)
esc_x = StandardScaler().fit(Z[:n_tr-1])
esc_y = StandardScaler().fit(q[:n_tr].reshape(-1, 1))
Z = esc_x.transform(Z)
X = np.stack([Z[t-L:t] for t in range(L, n)])
y = esc_y.transform(q[L:].reshape(-1, 1))
X, y = (torch.tensor(a, dtype=torch.float32) for a in (X, y))
corte = n_tr - L
X_tr, X_te, y_tr, y_te = X[:corte], X[corte:], y[:corte], q[n_tr:]


class Rede(nn.Module):
    def __init__(self, entradas=3, unidades=32):
        super().__init__()
        self.rec = nn.LSTM(entradas, unidades, batch_first=True)
        self.saida = nn.Linear(unidades, 1)

    def forward(self, x):
        estados, _ = self.rec(x)
        return self.saida(estados[:, -1])  # último estado oculto


rede, perda = Rede(), nn.MSELoss()
otim = torch.optim.Adam(rede.parameters(), lr=0.001)
epocas, historico = 60, []
for _ in range(epocas):
    soma = 0.0
    for lote in torch.randperm(corte).split(64):
        otim.zero_grad()
        erro = perda(rede(X_tr[lote]), y_tr[lote])
        erro.backward()
        otim.step()
        soma += erro.item()*len(lote)
    historico.append(soma/corte)

with torch.no_grad():
    y_pred = esc_y.inverse_transform(rede(X_te).numpy()).ravel()

mae = mean_absolute_error(y_te, y_pred)
rmse = np.sqrt(mean_squared_error(y_te, y_pred))
mape = np.mean(np.abs((y_te - y_pred) / y_te)) * 100
r2 = r2_score(y_te, y_pred)
rmse_pers = np.sqrt(mean_squared_error(y_te, q[n_tr-1:-1]))
n_par = sum(p.numel() for p in rede.parameters())

print(f"Obs. 0 (teste) | Previsto: {y_pred[0]:.2f} | Real: {y_te[0]:.2f} m³/h")
print(f"MAE: {mae:.2f} m³/h | RMSE: {rmse:.2f} m³/h | MAPE: {mape:.2f}% | R²: {r2:.4f}")
print(f"Parâmetros: {n_par} | Épocas: {epocas} | Perda final: {historico[-1]:.4f}")
print(f"Referência (persistência) | RMSE: {rmse_pers:.2f} m³/h")
