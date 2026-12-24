"""Gera a figura P&B (300 dpi) para a implementação de SVM."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

CODIGOS_DIR = Path(__file__).resolve().parent
FIGURAS_DIR = CODIGOS_DIR.parent / "figuras"
FIGURAS_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODIGOS_DIR))

import svm_classificacao as svm_clf  # noqa: E402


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

# --- Curva ROC da classificação ---
fpr, tpr, _ = roc_curve(svm_clf.y_te, svm_clf.escore)
# Ponto de operação do classificador: limiar f(x) = 0
fpr_0 = np.mean(svm_clf.y_pred[svm_clf.y_te == 0])
tpr_0 = np.mean(svm_clf.y_pred[svm_clf.y_te == 1])

fig, ax = plt.subplots(figsize=(4.9, 3.75))
ax.plot(
    fpr, tpr, color="black", lw=2.0,
    label=f"SVM (AUC = {fmt_br(svm_clf.auc, 4)})",
)
ax.plot(
    [0, 1], [0, 1], color="#666666", lw=1.1, ls="--",
    label="Classificador aleatório (AUC = 0,50)",
)
ax.scatter(
    [fpr_0], [tpr_0], s=60, facecolor="white",
    edgecolor="black", linewidth=1.6, zorder=5,
)

# Posição limpa para a anotação do limiar
text_x = min(fpr_0 + 0.14, 0.72)
text_y = max(tpr_0 - 0.14, 0.15)
ax.annotate(
    r"Limiar $f(\mathbf{x}) = 0$",
    xy=(fpr_0, tpr_0), xytext=(text_x, text_y),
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
fig.savefig(FIGURAS_DIR / "svm_roc.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Figura salva em {FIGURAS_DIR}: svm_roc.png")
print(f"Ponto f(x) = 0: FPR={fpr_0:.3f}, TPR={tpr_0:.3f}")
