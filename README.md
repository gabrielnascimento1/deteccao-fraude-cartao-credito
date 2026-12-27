# Detecção de Anomalias em Transações de Cartão de Crédito

Notebook desenvolvido no Google Colab para detectar fraudes em transações de cartão de crédito a partir da base pública hospedada pelo TensorFlow (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), lida diretamente via URL sem versionar o arquivo CSV no repositório.

## O problema e por que o desbalanceamento muda a avaliação
A base contém **284.807 transações** e **31 colunas** (`Time`, `Amount`, `Class` e as variáveis anonimizadas por PCA `V1` a `V28`). O desbalanceamento é extremo: cerca de **99,83%** das transações são normais (`0`) e apenas **0,17%** são fraudes (`1`).

Em cenários assim, a **acurácia engana**: um modelo trivial que classifica tudo como normal já passa de 99% de acerto, mas não protege contra fraude. Por isso, a avaliação foca na classe `1` (fraude), além das curvas ROC e Precision-Recall (a mais informativa para bases desbalanceadas):
- **Recall:** quantas fraudes reais o modelo conseguiu capturar.
- **Precisão:** quantas das transações marcadas como fraude eram de fato fraude.
- **F1-score:** equilíbrio entre precisão e recall.

## Preparação dos dados
- Leitura direta do CSV pela URL pública no `pandas`.
- Criação de `Amount_log` com `np.log1p(df["Amount"])` e remoção da coluna `Amount` original.
- Separação estratificada (`stratify=y`, `test_size=0.2`, `random_state=42`): **227.845** linhas no treino (**394** fraudes) e **56.962** linhas no teste (**98** fraudes).
- Uso de `Pipeline` com `StandardScaler` no baseline de Regressão Logística.

## Comparação dos modelos (classe 1 — fraude)
| Modelo | Limiar | Precisão | Recall | F1-score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (baseline) | 0.5 | 0.8312 | 0.6531 | 0.7314 | 0.9595 | 0.7386 |
| Random Forest (`class_weight="balanced"`) | 0.3 | 0.9222 | 0.8469 | 0.8830 | 0.9529 | 0.8543 |
| XGBoost (`scale_pos_weight=577.29`) | 0.3 | 0.3257 | 0.8673 | 0.4735 | 0.9842 | 0.8450 |

- **Random Forest** (limiar `0.3`) teve o melhor equilíbrio geral (**F1 `0.8830`** e **PR-AUC `0.8543`**).
- **XGBoost** (limiar `0.3`) alcançou o maior recall no teste (**`0.8673`**), porém com queda forte de precisão (**`0.3257`**, mais alertas falsos).

## Limiar de decisão, ajuste e explicabilidade (SHAP)
- O limiar foi reduzido para **`0.3`** nos modelos baseados em árvore para priorizar a captura de fraudes, evidenciando o trade-off entre recall e falsos positivos.
- O `GridSearchCV` (`scoring="recall"`, `cv=3`) sobre o `XGBClassifier` encontrou **`learning_rate=0.05`** e **`max_depth=3`**, com **Recall CV de `0.8782`**.
- O `shap.summary_plot` (calculado em amostra do conjunto de teste com `TreeExplainer`) permitiu inspecionar o impacto das variáveis PCA na decisão do modelo.

## O que mudei em relação à aula
- Grade enxuta no `GridSearchCV` (`max_depth=[3, 5]`, `learning_rate=[0.05, 0.1]`) para evitar travamentos no Colab.
- Cálculo do `SHAP` em uma amostra de até 1.500 linhas do conjunto de teste para agilizar a execução.
- `Pipeline` com `StandardScaler` aplicado no baseline de Regressão Logística, mantendo o foco da comparação final nas métricas da classe de fraude.

## Arquivos do repositório
- `deteccao_fraudes.ipynb`: notebook completo com código e saídas (tabelas, curvas ROC/Precision-Recall, `GridSearchCV` e `SHAP`) salvas.
- `README.md`: documentação do desafio, decisões e resultados.
