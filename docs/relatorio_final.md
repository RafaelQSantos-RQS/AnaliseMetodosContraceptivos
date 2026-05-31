---
title: "Trabalho 2: Aprendizagem de Máquina Clássica"
subtitle: "Análise do Dataset Contraceptive Method Choice (CMC)"
author:
  - Brunna Moura
  - Carlos Cruz
  - Rafael Queiroz
  - Victor Bitencourt
date: "Junho de 2026"
geometry: margin=2.5cm
numbersections: true
---

# Apresentação do dataset

**Descrição do Problema e Origem:**  
O problema abordado consiste em prever a escolha do método contraceptivo por mulheres indonésias casadas, utilizando dados demográficos e socioeconômicos. O conjunto de dados utilizado é o **Contraceptive Method Choice (CMC)**, proveniente do UCI Machine Learning Repository, coletado originalmente a partir da *National Indonesia Contraceptive Prevalence Survey* de 1987. O dataset contém 1.473 instâncias e não possui valores faltantes.

**Significado dos Atributos e Natureza do Rótulo:**  
O dataset possui 9 atributos (features) preditivos, sendo 2 numéricos e 7 categóricos/binários:

*   `idade_esposa` (Numérica): Idade da esposa (16 a 49 anos).
*   `educacao_esposa` (Categórica, 1-4): Nível de escolaridade da esposa (baixa a alta).
*   `educacao_marido` (Categórica, 1-4): Nível de escolaridade do marido (baixa a alta).
*   `num_filhos` (Numérica): Número de filhos já nascidos (0 a 16).
*   `religiao` (Binária): 0 = Religião não islâmica, 1 = Islâmica.
*   `trabalhando` (Binária): 0 = Trabalhando, 1 = Não trabalhando.
*   `ocupacao_marido` (Categórica, 1-4): Categoria ocupacional do marido.
*   `nivel_vida` (Categórica, 1-4): Índice de padrão de vida (baixo a alto).
*   `exposicao_midia` (Binária): 0 = Boa exposição à mídia, 1 = Exposição não boa.

O **rótulo (target)** é a variável `metodo_contraceptivo`, de natureza multiclasse (3 classes), distribuída da seguinte forma:
1.  **Nenhum uso:** 629 amostras (42,7%)
2.  **Longo prazo:** 333 amostras (22,6%)
3.  **Curto prazo:** 511 amostras (34,7%)

# Análise e preparação dos dados

**Qualidade dos Dados e Valores Faltantes:**  
A análise exploratória confirmou a integridade do dataset, não apresentando nenhum valor ausente (missing values). Logo, não foi necessária a aplicação de técnicas de imputação.

**Codificação de Atributos:**  
As variáveis categóricas (como nível de educação e padrão de vida) foram originalmente codificadas numericamente (1 a 4). Contudo, essa codificação induz algoritmos matemáticos a assumirem uma equidistância artificial entre os níveis (ex: a diferença entre o nível 1 e 2 seria a mesma que entre o 3 e 4). Para corrigir este viés, aplicamos a técnica de **One-Hot Encoding** nas 7 features categóricas/binárias, transformando-as em 22 novas colunas estritamente binárias (0 ou 1). O dataset final passou a ter 24 colunas preditivas (2 numéricas e 22 dummies).

**Normalização:**  
As features numéricas (`idade_esposa` e `num_filhos`) possuíam escalas distintas (idade até 49; filhos até 16). 
*   Para o **KNN**, que é sensível a magnitudes por ser baseado em distância euclidiana, aplicamos o `StandardScaler` (média zero, variância unitária) **apenas** nas features numéricas. As colunas derivadas do One-Hot Encoding não foram escaladas para preservar sua representatividade de coordenadas binárias em hipercubos.
*   Para a **Rede Neural (MLP)** e para o agrupamento com **K-Means**, aplicamos o `StandardScaler` em todas as colunas simultaneamente, o que é um requisito técnico para a estabilidade da convergência do gradiente e da inércia, respectivamente.

**Balanceamento de Classes:**  
Apesar de um leve desbalanceamento (a classe 2 possui aproximadamente metade das amostras da classe 1), optamos por não gerar dados sintéticos nesta fase, mitigando o viés do modelo pela adoção da métrica *F1-score weighted* durante a validação cruzada.

# Definição do protocolo experimental

Para avaliar os modelos e garantir que não houvesse *Data Leakage* (vazamento de dados), o conjunto total foi particionado utilizando `train_test_split`:
*   **Treinamento (70%) e Teste (30%)**: Mantendo a proporção de cada classe intacta através do parâmetro `stratify=y`.

Todos os modelos supervisionados passaram por uma sintonia de hiperparâmetros (*Hyperparameter Tuning*) utilizando o `GridSearchCV`. Dentro do conjunto de treinamento, foi aplicada **Validação Cruzada (Cross-Validation)** com $k=5$ (para KNN e Árvore) ou $k=3$ (para MLP, dado o alto custo computacional). A métrica principal de otimização escolhida no GridSearch foi a *Acurácia*, mas a avaliação nos dados de teste contemplou o relatório completo.

O K-Means foi executado diretamente no conjunto de dados completo (sem os rótulos originais), avaliando $k$ de 2 a 10 com 10 inicializações aleatórias em cada passo para evitar ótimos locais.

# Modelagem supervisionada

Foram treinados três modelos principais, cujos hiperparâmetros foram definidos exaustivamente em busca de otimização entre viés e variância.

1.  **KNN (K-Nearest Neighbors):**
    *   **Hiperparâmetros otimizados:** Testamos o número de vizinhos (`n_neighbors` de 3 a 41), o algoritmo subjacente (`kd_tree`, `auto`), a métrica (`minkowski` com p=1 e p=2) e o sistema de peso (`uniform` ou `distance`).
    *   **Melhor configuração escolhida pelo GridSearch:** `algorithm='kd_tree'`, `leaf_size=20`, `metric='minkowski'` ($p=2$, euclidiana), `n_neighbors=31` e `weights='uniform'`.
2.  **Árvore de Decisão:**
    *   **Hiperparâmetros otimizados:** Variamos a profundidade máxima (`max_depth`), critério de impureza (`gini` vs `entropy`), número mínimo de amostras por folha (`min_samples_leaf`) e parâmetro de poda de complexidade (`ccp_alpha`).
    *   **Melhor configuração escolhida pelo GridSearch:** `criterion='gini'`, `max_depth=5`, `min_samples_leaf=2`, `min_samples_split=20`. A profundidade 5 impediu o sobreajuste (overfitting).
3.  **Rede Neural Artificial (MLP):**
    *   **Hiperparâmetros otimizados:** Testamos camadas ocultas (`hidden_layer_sizes`), funções de ativação (`relu`, `tanh`), penalidade de regularização L2 (`alpha`) e taxas de aprendizado usando `adam`.
    *   **Melhor configuração escolhida pelo GridSearch:** `activation='relu'`, `hidden_layer_sizes=(150, 100, 50)`, `solver='adam'`, `alpha=0.0001`, `max_iter=500` com parada antecipada (`early_stopping=True`).

# Modelagem não supervisionada

A tarefa consistiu em submeter os mesmos dados (escalados via StandardScaler globalmente e sem o rótulo da classe) ao algoritmo de agrupamento **K-Means**.
Para justificar a escolha do número ideal de clusters ($k$), executamos um iterador com $k \in [2, 10]$.
As métricas utilizadas para medir a qualidade dos grupos foram o método do cotovelo (inércia), o *Silhouette Score* (para medir o grau de coesão e separação) e o Índice de *Davies-Bouldin* (onde valores menores indicam melhor separação). 
O valor ótimo matemático apontado pelo *Silhouette* foi **$k = 7$**.

# Resultados

Os resultados detalhados obtidos no conjunto de teste para a modelagem supervisionada foram:

| Modelo | Acurácia | Precisão (w) | Recall (w) | F1-Score (w) | CV Score (Treino) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN** | 0,5475 | 0,5465 | 0,5475 | 0,5466 | 0,5373 |
| **Árvore de Decisão** | **0,5905** | **0,5879** | **0,5905** | **0,5858** | 0,5451 |
| **MLP (Rede Neural)**| 0,5475 | 0,5427 | 0,5475 | 0,5444 | 0,5160 |

![Comparação dos Modelos e Matrizes de Confusão](output/matrizes_confusao.png){width=80%}

Na modelagem não supervisionada (K-Means com $k=7$), obtivemos:
*   **Silhouette Score:** 0,1745
*   **Índice Davies-Bouldin:** 1,9708
*   **Interpretação Qualitativa:** Os agrupamentos revelaram-se bastante heterogêneos. Por exemplo, o Cluster 1 (abrangendo ~30% da base) possui uma idade média de 33 anos, e abriga quase igualmente pessoas das classes 1, 2 e 3. Não houve isolamento puro de nenhuma classe de método contraceptivo na distribuição das amostras, indicando forte sobreposição do espaço demográfico com a decisão do alvo.

# Análise crítica comparativa

**Qual modelo saiu melhor e por quê?**  
A Árvore de Decisão destacou-se por ter a maior Acurácia e F1-score. Sua limitação rigorosa com `max_depth=5` garantiu generalização, evitando modelar "ruídos" individuais que atrapalharam os métodos KNN e MLP. Além disso, as árvores capturam regras de intersecção complexas ("SE idade < 30 E religião = Islâmica") de maneira nativa, superando modelos puramente embasados em distâncias.

**A influência do Pré-processamento:**  
A abordagem engenhosa de utilizar One-Hot Encoding e segmentar as rotinas do StandardScaler impediu o pior cenário onde as distâncias dominadas pela idade e número de filhos iriam asfixiar os componentes categóricos. A aplicação meticulosa de Scalers justificou-se na diferença computacional do GridSearch.

**Limitações do dataset e Resultados da Literatura:**  
Para iniciantes, uma acurácia de ~59% parece insuficiente. Contudo, essa métrica representa o "teto real" do dataset (a literatura varia de 55% a 62%). A sobreposição revelada pelo K-Means (Silhouette de ínfimos 0,17) nos corrobora que variáveis demográficas simples (idade, educação) não são preditores determinísticos do livre arbítrio na escolha de contracepção. Fatores morais ocultos e renda que não foram coletados afetam visceralmente as três classes. Os clusters descobertos fazem pleno sentido nesse viés: existem perfis sociais análogos (mesmo cluster matemático) fazendo decisões inteiramente díspares de contraceptivos (distribuição multiclasse no interior do cluster).

# Conclusão

Este projeto consolidou a visão da Inteligência Artificial como uma disciplina de experimentação empírica e modelagem arquitetural. Entendemos na prática a extrema relevância da definição de rotinas de validação cruzada para evitar o sobreajuste e validar hiperparâmetros eficientes. O principal aprendizado repousa sobre a desmistificação do algoritmo como uma "bala de prata": até mesmo a arquitetura robusta de uma Rede Neural é severamente balizada pelos atributos dos dados informados. Em domínios de viés psicossocial, limites algorítmicos em torno de 60% evidenciam não a falha do código, mas o reflexo da complexidade comportamental.

# Referências

*   Lim, T.-S., Loh, W.-Y. & Shih, Y.-S. (2000). A Comparison of Prediction Accuracy, Complexity, and Training Time of Thirty-three Old and New Classification Algorithms. *Machine Learning*, 40, 203-228.
*   Dataset Contraceptive Method Choice. UCI Machine Learning Repository. Disponível em: https://archive.ics.uci.edu/ml/datasets/Contraceptive+Method+Choice
*   Scikit-learn documentation. Disponível em: https://scikit-learn.org/stable/

---

## Apêndice: Uso de Ferramentas de GenAI

As ferramentas de Inteligência Artificial Generativa (ex.: Gemini) foram utilizadas pontualmente com os seguintes propósitos, alinhados à ética do desenvolvimento estipulada pela disciplina:

1.  **Suporte de Orquestração**: Fornecimento da estrutura de pastas em Markdown e elaboração visual de slides (formato pandoc-beamer).
2.  **Revisão Textual**: Revisão ortográfica, gramatical e coerência nas descrições de modelos neste relatório, a partir dos resultados brutos gerados pela nossa equipe no `EXEC_LOGS.txt`.
