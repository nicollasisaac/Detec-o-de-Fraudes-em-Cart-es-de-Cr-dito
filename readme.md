# Detecção de Fraude em Cartões de Crédito — Entrega

Este repositório contém o notebook que treina um modelo de rede neural para classificar transações como fraude ou não fraude. Eu medi accuracy, precision, recall, F1 e AUC-ROC, fiz ajuste de hiperparâmetros (random search e um grid mais fino) e comparei com o baseline. Também tratei duplicados, desbalanceamento e escala das variáveis.

## Estrutura
- `./Fraude_Cartao.ipynb` — notebook principal (na raiz).
- `./outputs/resultados_metricas.csv` — arquivo gerado com as métricas finais.
- `./data/creditcard.csv` — dataset (não está versionado aqui).

## Como rodar
1. Clone este repositório e entre na pasta.
2. Tenha Python 3.10+ em um ambiente isolado (venv/conda).
3. Instale as dependências mínimas:
   ```bash
   pip install -U numpy pandas matplotlib scikit-learn tensorflow imbalanced-learn
   ```
   Se quiser usar a versão com SciKeras:
   ```bash
   pip install -U scikeras==0.13.0 scikit-learn==1.4.2
   ```
   Obs.: se houver conflito de versões, o notebook já tem uma alternativa sem SciKeras (random + grid “na unha”).
4. Abra `Fraude_Cartao.ipynb` e ajuste `DATA_PATH` para o caminho do `creditcard.csv`.
5. Execute as células na ordem. No final, confira as métricas e gráficos. As métricas consolidadas são salvas em `./outputs/resultados_metricas.csv`.

## O que eu fiz e por quê
### 1) Setup e contexto
- Bibliotecas, seed e configuração básica. O problema é altamente desbalanceado, então não dá para confiar só em accuracy. Foquei também em recall, precision, F1 e AUC-ROC.

### 2) Carregamento dos dados
- Dataset padrão com `V1..V28`, `Amount`, `Time` e `Class`. Conferi o esquema e um head inicial para garantir que leu tudo certo.

### 3) Análise inicial
- Nulos: zero em todas as colunas.
- Duplicados: 1.081 linhas. Removi para evitar viés.
- Classe alvo: cerca de 0,17% de fraudes (razão ~578:1). Isso justifica class_weight/SMOTE e o foco em métricas além da accuracy.
- `Amount` tem cauda longa; `Time` cobre cerca de 48 horas.
- `V1..V28` com média ~0 e desvio ~1, compatível com componentes transformados (ex.: PCA).
- Correlações com a classe são baixas/moderadas, o que é esperado. O ganho vem de combinações não lineares.

### 4) Pré-processamento
- Split estratificado treino/teste.
- Escalonamento com StandardScaler (especialmente útil para `Amount` e `Time`).
- Tratamento do desbalanceamento:
  - Usei `class_weight` quando não aplico SMOTE.
  - SMOTE aparece como alternativa, mas somente no conjunto de treino (para não contaminar o teste).

### 5) Baseline
- MLP simples com Dropout e EarlyStopping. Objetivo: ter um ponto de referência honesto antes do tuning.

### 6) Métricas e diagnósticos
- Cálculo de accuracy, precision, recall, F1 e AUC-ROC no conjunto de teste.
- Matriz de confusão e curva ROC.
- Curva Precision-Recall e varredura de threshold para mostrar que 0.5 não é necessariamente o melhor corte.

### 7) Tuning de hiperparâmetros
- Random Search para explorar o espaço (hidden_units, dropout, learning rate, epochs, batch_size).
- Grid mais fino em torno do melhor resultado do random.
- Duas formas de rodar:
  - Com SciKeras (`RandomizedSearchCV` e `GridSearchCV`).
  - Sem SciKeras (validação cruzada manual com StratifiedKFold).

### 8) Melhor modelo no teste
- Re-treino com os melhores hiperparâmetros e avaliação no teste.
- Comparação com o baseline (tabela e gráfico). Resultados também salvos em CSV.

### 9) Reprodutibilidade
- O notebook está comentado em português, passo a passo.
- Há uma célula que imprime versões de Python e bibliotecas para facilitar reexecução em outro ambiente.

## Leituras rápidas sobre o baseline
- Recall alto: priorizei capturar fraudes.
- Precision mais baixa: trouxe falsos positivos, o que é comum quando empurramos o recall.
- AUC-ROC alta: o ranqueamento está bom; faz sentido ajustar o threshold.
- Accuracy sozinha não diz muito, porque a maioria esmagadora é classe 0.

## Dicas se o treino ficar pesado
- Reduza `n_iter` do Random Search.
- Enxugue a grade do Grid.
- Ajuste `epochs` e `batch_size` para caber melhor na máquina.
- Fique só com `class_weight` e deixe SMOTE para outro teste.

## Resultados (preencher quando o Grid terminar)
Aqui entram os números finais do baseline e do modelo otimizado (accuracy, precision, recall, F1 e AUC-ROC), seguidos de um comentário curto sobre o que melhorou, o que piorou e como os hiperparâmetros influenciaram. Se tiver escolhido um threshold diferente de 0.5, vale anotar o motivo.

