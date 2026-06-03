# OvA vs OvO para Classificação de Espécies de Peixes

## Descrição

Este projeto compara duas estratégias de classificação multiclasse utilizando Regressão Logística:

* One-vs-All (OvA)
* One-vs-One (OvO)

O conjunto de dados contém diferentes espécies de peixes descritas por atributos morfológicos. Neste estudo foram utilizados apenas os atributos:

* Length
* Weight

## Objetivos

* Classificar automaticamente espécies de peixes.
* Comparar o desempenho das abordagens OvA e OvO.
* Avaliar os resultados utilizando métricas de classificação.
* Visualizar as regiões de decisão aprendidas pelos modelos.

## Etapas da Análise

### 1. Exploração dos Dados

É gerado um pairplot para visualizar a distribuição das espécies e a separação entre os atributos utilizados.

Arquivo gerado:

```text
pairplot_fish.png
```

### 2. Treinamento dos Modelos

Foram treinados dois classificadores:

* Logistic Regression (OvA)
* Logistic Regression com OneVsOneClassifier (OvO)

### 3. Avaliação

Os modelos são avaliados utilizando:

* Accuracy
* Precision
* Recall
* F1-score
* Matrizes de confusão

Arquivo gerado:

```text
cm_fish.png
```

### 4. Fronteiras de Decisão

As classes são codificadas numericamente e as regiões de decisão dos modelos são visualizadas no espaço formado pelos atributos Length e Weight.

Arquivo gerado:

```text
decision_boundaries.png
```

## Principais Resultados

Os modelos apresentaram desempenhos semelhantes em termos de acurácia global. Entretanto, a análise do Classification Report mostrou diferenças importantes em determinadas espécies, especialmente nas classes com maior sobreposição no espaço de atributos.

O OvO apresentou melhor capacidade de identificar algumas espécies difíceis, enquanto o OvA apresentou desempenho geral ligeiramente superior.

## Bibliotecas Utilizadas

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Execução

Instale as dependências:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Execute o script:

```bash
python fish_classification.py
```

Os gráficos e métricas serão gerados automaticamente.
