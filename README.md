# 🧠 Visão Geral do Código

Este módulo implementa um pipeline completo de transformação, modelagem e avaliação de dados voltado para problemas de classificação e clusterização.
Inclui desde o pré-processamento, engenharia de features e remoção de outliers até métricas avançadas (entropia, densidade, KS, ROC-AUC) e persistência de artefatos em S3.

# ⚙️ Dependências Principais

O código utiliza:

- Pandas / NumPy — manipulação e cálculo numérico;

- scikit-learn — modelagem, pré-processamento e métricas;

- SciPy — funções estatísticas e distâncias;

- Boto3 — integração com AWS S3;

- Joblib / YAML / JSON — serialização e persistência;

- Datetime / Time / OS — utilidades de execução e logging.

# 🧩 Classes

## 1. FeatureWeightTransformer

Extende BaseEstimator e TransformerMixin.

## 🧭 Objetivo

Aplica pesos personalizados a subconjuntos de features com base em prefixos de nomes de colunas.

## Principais métodos

__init__(feature_weight, feature_names) — define pesos e lista de features.

fit(X, y=None) — compatível com scikit-learn (sem ajuste necessário).

transform(X) — multiplica colunas correspondentes aos prefixos definidos pelos pesos fornecidos.

## 2. BestClusterTransformer

Seleciona automaticamente o número ótimo de clusters via GaussianMixture (GMM) utilizando o Silhouette Score como métrica de qualidade.

## 🧭 Objetivo

Avaliar o melhor número de clusters com base no Silhouette Score e gerar novas features com as probabilidades de pertencimento a cada cluster.

## Métodos

fit(X, y=None): testa n_clusters entre min_clusters e max_clusters; calcula o Silhouette Score para cada valor; escolhe o que maximiza a separabilidade entre clusters.

transform(X): adiciona ao dataset as probabilidades de pertencimento a cada cluster (predict_proba do GMM).

![alt text](image.png)

## 3. IsolationForestTransformer

Implementa um filtro de outliers baseado em árvores de isolamento (IsolationForest).

## 🧭 Objetivo

Detectar e marcar observações anômalas com base em profundidades médias de partições em subamostragens aleatórias.

## Métodos

fit(X, y=None) — treina o modelo.

transform(X, y=None) — retorna o conjunto original com uma coluna adicional indicando se cada ponto é outlier.

## 📊 Método estatístico:

O Isolation Forest estima a anomalia com base no comprimento médio do caminho até o isolamento.
Quanto menor o caminho, maior a probabilidade de ser outlier.

## 4. DistanceToCentroidTransformer

Calcula a distância de cada amostra ao centróide de um conjunto.

## 🧭 Objetivo

Medir quão “representativa” ou “próxima” cada instância está do centro geométrico dos dados.

## Métodos

fit(X, y=None) — ajusta um KMeans(n_clusters=1) para calcular o centróide.

transform(X) — adiciona (ou retorna) a distância entre cada ponto e o centróide, com métrica configurável (euclidean, cosine, etc.).

![alt text](image-1.png)

# 🧮 Principais Funções Utilitárias

## Validação e Treinamento

custom_cross_val_predict(model, X, y, cv)
Executa validação cruzada manual, retornando previsões e probabilidades para cada fold (mantendo consistência entre folds).

## transform_input_train_data(df, drop_features, class_name, feature_weight)

### Pipeline de pré-processamento de treino:

- Split train/test (com balanceamento estratificado);

- Detecção de outliers (IsolationForestTransformer);

- Clusterização probabilística (BestClusterTransformer);

- Normalização (StandardScaler);

- Aplicação de pesos (FeatureWeightTransformer);

- Seleção de features (SelectKBest).

### Retorna:

- Transformadores treinados;

- DataFrames de treino/teste;

- Nomes finais das features;

- Flag de balanceamento.

## transform_input_test_data(df, dict_objects, features_name, keys)

Aplica o mesmo pipeline de transformação nos dados de teste, usando os transformadores salvos no dicionário dict_objects.

## train_classifier_model(train_df, test_df, class_name)

Treina um classificador AdaBoost com base em Logistic Regression como estimador base.

O AdaBoost repondera amostras mal classificadas a cada iteração;

O Logistic Regression é configurado com class_weight='balanced' para lidar com desbalanceamento.

### 📊 Detalhe matemático:

A ponderação das instâncias segue:

![alt text](image-2.png)

onde 𝛼𝑡 é o peso do classificador fraco e I é a função indicadora de erro.

### Retorna:

Modelo treinado;

Previsões (cross-val e teste);

Probabilidades;

Tempo total de execução.

## train_cluster_model(train_df, test_df, class_name)

Cria um modelo de clusterização unidimensional (distância ao centróide da classe positiva).
Usa DistanceToCentroidTransformer para mensurar a densidade e dispersão da classe-alvo.

# Métricas e Avaliação

## generate_metrics_classifier(...)

Gera relatório completo de desempenho do classificador:

Classification report (precisão, recall, f1-score);

ROC AUC e KS;

Entropia intra e entre classes;

Importância de features (Permutation Importance);

Matrizes de confusão;

Distribuição da variável alvo;

Metadados de execução.

## generate_metrics_clusterizer(...)

Mede qualidade de clusterização via:

Densidade por classe;

Entropia entre clusters;

Distribuição e volume dos dados;

Tempo de treinamento.

## roc_auc(real, pred_probs)

Calcula e retorna ROC AUC, FPR e TPR em formato de dicionário.

## calculate_ks(y_true, y_pred_probs)

Calcula a estatística KS (Kolmogorov-Smirnov) e o threshold ótimo.


## generate_feature_importance(model, X_test, y_test)

Usa Permutation Importance para estimar a relevância de cada feature.

## generate_confusion_matrix_dict(real, pred, classes)

Retorna uma matriz de confusão estruturada como dicionário.

## generate_entropy(X, y)

Calcula a entropia média das classes, entropia conjunta e entropia condicional.

## calculate_density(data)

Estima a densidade amostral com base em distância média ao centróide e volume em espaço n-dimensional.

# Transformações e Engenharia de Features

## add_user_action_data(df, exhibitor_id, tables)

Agrega métricas de comportamento do usuário (exibição e bookmark de expositores/produtos).

## add_user_information(df, table)

Realiza pivot de tabelas auxiliares (usuário vs atributos) e agrega ao dataset principal.

## create_dummies(df, keys, main_features)

Gera variáveis dummies para colunas categóricas com base em um dicionário de categorias principais.

## concatenade_columns_from_dataframes(dict_tables, columns)

Concatena colunas específicas de múltiplos DataFrames em um único conjunto sem duplicatas.

# Funções de Persistência (Arquivos / S3)

## save_to_file(file_path, data, timestamp=None)

Salva dados (YAML, JSON, CSV, Parquet, Joblib, PKL) localmente ou no S3, adicionando timestamp opcional.

## read_file(file_path)

Lê arquivos de diversos formatos (YAML, JSON, Parquet, Joblib, PKL) localmente ou do S3.

# Funções Auxiliares

- convert_values(data) — normaliza tipos numéricos e NaN para formatos serializáveis;

- combine_dictionaries(dict1, dict2) — mescla dicionários recursivamente;

- scale_from(serie) — aplica MinMaxScaler;

- filter_evaluated_by_exhibitor() — filtra registros avaliados por um expositor específico;

- adjust_rating() — transforma escala de avaliação em binária (positiva/negativa);

- find_most_important_features() — identifica valores mais frequentes por feature;

- switch_to_class_others() — recategorização de valores raros em “outros”;

- calculate_cluster_distance() — calcula e normaliza distâncias ao centróide;

- predict_score() — gera e ranqueia scores previstos.

# 🧾 Fluxo Geral de Uso

- Pré-processar dados de entrada → transform_input_train_data

- Treinar modelo → train_classifier_model ou train_cluster_model

- Avaliar métricas → generate_metrics_classifier ou generate_metrics_clusterizer

- Salvar resultados e artefatos → save_to_file

- Aplicar em novos dados → transform_input_test_data + predict_score

# 🚀 Resumo

Este módulo foi desenhado para pipelines automatizados de ciência de dados com foco em:

Pré-processamento robusto (outliers, clusters, normalização);

Modelagem supervisionada e não supervisionada;

Métricas estatísticas avançadas (entropia, densidade, KS, ROC);

Reprodutibilidade (armazenamento de transformadores e modelos);

Integração nativa com AWS S3.
