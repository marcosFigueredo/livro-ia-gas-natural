"""Gera as figuras P&B (300 dpi) para as implementações de Random Forest."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

CODIGOS_DIR = Path(__file__).resolve().parent
FIGURAS_DIR = CODIGOS_DIR.parent / "figuras"
FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODIGOS_DIR))

import rf_classificacao as rf_clf  # noqa: E402
import rf_regressao as rf_reg  # noqa: E402


def fmt_br(valor: float, casas: int = 2) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# --- Figura 1: Avaliação da regressão (série + dispersão) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

janela = 60
t = np.arange(janela)
ax1.plot(t, rf_reg.y_te[:janela], color="black", lw=1.4, label="Observado")
ax1.plot(
    t, rf_reg.y_pred[:janela], color="#555555", lw=1.2, ls="--", label="Previsto (RF)"
)
ax1.set_title("(a) Série temporal no conjunto de teste", fontsize=10.5, pad=8)
ax1.set_xlabel("Instante no conjunto de teste (h)")
ax1.set_ylabel("Consumo de gás (m³/h)")
ax1.grid(True, linestyle=":", color="#AAAAAA", alpha=0.7)
ax1.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)

lim_min = min(rf_reg.y_te.min(), rf_reg.y_pred.min()) - 4
lim_max = max(rf_reg.y_te.max(), rf_reg.y_pred.max()) + 4
ax2.scatter(
    rf_reg.y_te, rf_reg.y_pred, s=22, color="#333333", alpha=0.75,
    edgecolors="black", linewidths=0.35, label="Amostras de teste",
)
ax2.plot(
    [lim_min, lim_max], [lim_min, lim_max],
    color="black", lw=1.2, ls="--", label=r"Referência ($y = \widehat{y}$)",
)
ax2.set_xlim(lim_min, lim_max)
ax2.set_ylim(lim_min, lim_max)
ax2.set_title("(b) Valores observados e previstos", fontsize=10.5, pad=8)
ax2.set_xlabel("Consumo observado (m³/h)")
ax2.set_ylabel("Consumo previsto (m³/h)")
ax2.grid(True, linestyle=":", color="#AAAAAA", alpha=0.7)
ax2.text(
    0.05, 0.93,
    f"RMSE = {fmt_br(rf_reg.rmse, 2)} m³/h\n$R^2$ = {fmt_br(rf_reg.r2, 4)}",
    transform=ax2.transAxes, va="top", ha="left", fontsize=9,
    bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor="#BBBBBB", lw=0.7),
)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)

fig.tight_layout(w_pad=2.4)
fig.savefig(FIGURAS_DIR / "rf_regressao.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Figura 2: Curva ROC da classificação ---
fpr, tpr, thresholds = roc_curve(rf_clf.y_te, rf_clf.y_prob)
idx_05 = int(np.argmin(np.abs(thresholds - 0.5)))
fpr_05, tpr_05 = fpr[idx_05], tpr[idx_05]

fig, ax = plt.subplots(figsize=(6.0, 4.6))
ax.plot(
    fpr, tpr, color="black", lw=2.0,
    label=f"Random Forest (AUC = {fmt_br(rf_clf.auc, 4)})",
)
ax.plot(
    [0, 1], [0, 1], color="#666666", lw=1.1, ls="--",
    label="Classificador aleatório (AUC = 0,50)",
)
ax.scatter(
    [fpr_05], [tpr_05], s=60, facecolor="white",
    edgecolor="black", linewidth=1.6, zorder=5,
)

# Posição limpa para a anotação do limiar 0,5
text_x = min(fpr_05 + 0.14, 0.72)
text_y = max(tpr_05 - 0.14, 0.15)
ax.annotate(
    "Limiar = 0,5",
    xy=(fpr_05, tpr_05), xytext=(text_x, text_y),
    fontsize=9, color="#111111",
    arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
)

ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Taxa de falsos positivos (1 − Especificidade)")
ax.set_ylabel("Taxa de verdadeiros positivos (Sensibilidade)")
ax.grid(True, linestyle=":", color="#AAAAAA", alpha=0.7)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)

fig.tight_layout()
fig.savefig(FIGURAS_DIR / "rf_roc.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Figuras salvas em {FIGURAS_DIR}: rf_regressao.png, rf_roc.png")
print(f"Ponto limiar ~0,5 ({thresholds[idx_05]:.2f}): FPR={fpr_05:.3f}, TPR={tpr_05:.3f}")
