"""Gera as figuras P&B (300 dpi) para a implementação da LSTM."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

CODIGOS_DIR = Path(__file__).resolve().parent
FIGURAS_DIR = CODIGOS_DIR.parent / "figuras"
FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODIGOS_DIR))

import lstm_regressao as lstm_reg  # noqa: E402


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

# --- Avaliação da regressão (série + dispersão) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2))

janela = 168  # uma semana
t = np.arange(janela)
ax1.plot(t, lstm_reg.y_te[:janela], color="black", lw=1.4, label="Observado")
ax1.plot(
    t, lstm_reg.y_pred[:janela], color="#555555", lw=1.2, ls="--", label="Previsto (LSTM)"
)
ax1.set_title("(a) Primeira semana do conjunto de teste", fontsize=10.5, pad=8)
ax1.set_xlabel("Instante no conjunto de teste (h)")
ax1.set_ylabel("Consumo de gás (m³/h)")
ax1.grid(True, linestyle=":", color="#AAAAAA", alpha=0.7)
ax1.set_ylim(top=ax1.get_ylim()[1] + 8)  # espaço para a legenda
ax1.legend(
    loc="upper center", ncol=2, frameon=True, facecolor="white",
    edgecolor="#CCCCCC", fontsize=8, columnspacing=1.2, handlelength=1.6,
)

lim_min = min(lstm_reg.y_te.min(), lstm_reg.y_pred.min()) - 4
lim_max = max(lstm_reg.y_te.max(), lstm_reg.y_pred.max()) + 4
ax2.scatter(
    lstm_reg.y_te, lstm_reg.y_pred, s=22, color="#333333", alpha=0.75,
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
    f"RMSE = {fmt_br(lstm_reg.rmse, 2)} m³/h\n$R^2$ = {fmt_br(lstm_reg.r2, 4)}",
    transform=ax2.transAxes, va="top", ha="left", fontsize=9,
    bbox=dict(boxstyle="square,pad=0.35", facecolor="white", edgecolor="#BBBBBB", lw=0.7),
)
ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=9)

fig.tight_layout(w_pad=2.4)
fig.savefig(FIGURAS_DIR / "lstm_regressao.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Figura salva em {FIGURAS_DIR}: lstm_regressao.png")
