# Inteligência artificial aplicada ao gás natural: códigos

Scripts Python reproduzíveis de aprendizado de máquina aplicado ao gás natural. Todos os dados são sintéticos e têm finalidade didática.

## Dependências

- Python 3.10+
- `numpy`
- `pandas`
- `scikit-learn`
- `xgboost`
- `torch` (LSTM, RNN e GRU)
- `matplotlib`

Instalação, com as versões usadas para gerar as saídas do livro:

```powershell
pip install -r codigos/requirements.txt
```

## Execução

Na raiz do projeto, execute o script desejado:

```powershell
python codigos/rf_regressao.py
python codigos/rf_classificacao.py
python codigos/gb_regressao.py
python codigos/xgb_regressao.py
python codigos/svm_classificacao.py
python codigos/svr_regressao.py
python codigos/mlp_regressao.py
python codigos/lstm_regressao.py
python codigos/rnn_regressao.py
python codigos/gru_regressao.py
python codigos/rf_figuras.py
python codigos/gb_figuras.py
python codigos/xgb_figuras.py
python codigos/svm_figuras.py
python codigos/svr_figuras.py
python codigos/mlp_figuras.py
python codigos/lstm_figuras.py
```

Para salvar a saída utilizada pelo LaTeX:

```powershell
python codigos/rf_regressao.py > codigos/saidas/rf_regressao.txt
python codigos/rf_classificacao.py > codigos/saidas/rf_classificacao.txt
python codigos/gb_regressao.py > codigos/saidas/gb_regressao.txt
python codigos/xgb_regressao.py > codigos/saidas/xgb_regressao.txt
python codigos/svm_classificacao.py > codigos/saidas/svm_classificacao.txt
python codigos/svr_regressao.py > codigos/saidas/svr_regressao.txt
python codigos/mlp_regressao.py > codigos/saidas/mlp_regressao.txt
python codigos/lstm_regressao.py > codigos/saidas/lstm_regressao.txt
python codigos/rnn_regressao.py > codigos/saidas/rnn_regressao.txt
python codigos/gru_regressao.py > codigos/saidas/gru_regressao.txt
```

## Índice

| Script | Capítulo | Descrição |
| --- | --- | --- |
| `rf_regressao.py` | 1 | Regressão com `RandomForestRegressor` em série sintética de consumo industrial de gás natural (métricas e importância dos atributos). |
| `rf_classificacao.py` | 1 | Classificação binária com `RandomForestClassifier` para detecção sintética de condições operacionais anômalas em gasoduto (métricas e ROC-AUC). |
| `gb_regressao.py` | 1 | Regressão com `GradientBoostingRegressor` nos mesmos dados de `rf_regressao.py`. |
| `xgb_regressao.py` | 1 | Regressão com `XGBRegressor` nos mesmos dados de `rf_regressao.py`. |
| `svm_classificacao.py` | 1 | Classificação com `SVC` (kernel RBF, entradas padronizadas) nos mesmos dados de `rf_classificacao.py`. |
| `svm_figuras.py` | 1 | Gera `figuras/svm_roc.png` em P&B (300 dpi). |
| `svr_regressao.py` | 1 | Regressão com `SVR` (kernel RBF, entradas padronizadas) nos mesmos dados de `rf_regressao.py`. |
| `gb_figuras.py` | 1 | Gera `figuras/gb_regressao.png` em P&B (300 dpi). |
| `xgb_figuras.py` | 1 | Gera `figuras/xgb_regressao.png` em P&B (300 dpi). |
| `svr_figuras.py` | 1 | Gera `figuras/svr_regressao.png` em P&B (300 dpi). |
| `mlp_regressao.py` | 1 | Regressão com `MLPRegressor` (rede 4-32-16-1) nos mesmos dados de `rf_regressao.py`. |
| `mlp_figuras.py` | 1 | Gera `figuras/mlp_regressao.png` em P&B (300 dpi). |
| `lstm_regressao.py` | 1 | Previsão do consumo na próxima hora com LSTM (PyTorch), a partir de janelas de 24 h de uma série horária sintética. |
| `lstm_figuras.py` | 1 | Gera `figuras/lstm_regressao.png` em P&B (300 dpi). |
| `rnn_regressao.py` | 1 (somente no repositório) | Mesma previsão e mesmos dados de `lstm_regressao.py`, com RNN convencional. |
| `gru_regressao.py` | 1 (somente no repositório) | Mesma previsão e mesmos dados de `lstm_regressao.py`, com GRU. |
| `rf_figuras.py` | 1 | Gera `figuras/rf_regressao.png` e `figuras/rf_roc.png` em P&B (300 dpi) a partir dos resultados dos dois scripts acima. |

## Licença

Distribuído sob a licença MIT. Consulte o arquivo [LICENSE](LICENSE).
