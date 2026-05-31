---
title: "Análise de Métodos Contraceptivos"
subtitle: "Inteligência Artificial - Trabalho 2: Aprendizagem de Máquina Clássica"
author:
  - Brunna Moura
  - Carlos Cruz
  - Rafael Queiroz
  - Victor Bitencourt
date: "Junho de 2026"
theme: "metropolis"
---

# Introdução e O Problema
<!-- fala: Victor -->

- **Objetivo do Trabalho:** Explorar o dataset real *Contraceptive Method Choice (CMC)* sob as perspectivas supervisionada e não supervisionada.
- **O Problema:** Prever o método contraceptivo (Nenhum, Longo Prazo, Curto Prazo) escolhido por mulheres baseando-se em características demográficas.
- **Desafio Intrínseco:** Comportamento humano. A escolha depende de fatores culturais, crenças e contexto socioeconômico profundo que nem sempre estão explícitos nas variáveis de pesquisa.

---

# O Dataset CMC (UCI)
<!-- fala: Victor -->

- **Amostras:** 1.473 registros
- **Features:** 9 no total (7 categóricas e 2 numéricas)
  - *Exemplos:* Idade, Educação, Número de Filhos, Religião, Nível de Vida.
- **Classes Alvo:**
  1. **Nenhum uso:** 42.7% (629 amostras)
  2. **Longo prazo:** 22.6% (333 amostras)
  3. **Curto prazo:** 34.7% (511 amostras)
- **Baseline da Literatura:** Acurácia máxima histórica reportada com algoritmos clássicos para este dataset fica entre **55% e 62%**.

---

# Arquitetura e Pré-Processamento
<!-- fala: Carlos -->

- **Abordagem de Engenharia:** Criação de um pipeline reprodutível e robusto.
- **Tratamento de Dados Categóricos:**
  - Aplicação de **One-Hot Encoding**. Variáveis ordinais (como nível de educação) foram separadas em variáveis binárias independentes (total de 24 features) para evitar premissas de distâncias lineares incorretas.
- **Tratamento de Numéricas (StandardScaler):**
  - Essencial para algoritmos baseados em distância (KNN) e descida de gradiente (MLP).
  - *Detalhe técnico:* No KNN, escalamos apenas variáveis numéricas para não perder o significado espacial das binárias.

---

# Pipeline Experimental e Automação
<!-- fala: Carlos -->

- **Busca de Hiperparâmetros:** Utilização massiva de `GridSearchCV` com *Cross-Validation* (CV=5) para validar modelos de forma justa, sem *data leakage*.
- **Métricas:** Além de acurácia, medimos *Precision*, *Recall* e *F1-Score* (weighted) para lidar com o leve desbalanceamento do dataset.
- **Persistência de Artefatos:** 
  - Todos os modelos vencedores foram serializados automaticamente via `joblib` (`.pkl`).
  - Geração automatizada de relatórios visuais (matrizes de confusão e gráficos em `output/`).

---

# Modelagem Supervisionada
<!-- fala: Rafael -->

- Foram treinados e testados exaustivamente três modelos principais:
  1. **KNN (K-Nearest Neighbors):**
     - Ajustado algoritmo (`kd_tree`) e número de vizinhos.
  2. **Árvore de Decisão:**
     - Buscou-se profundidade máxima, critérios de cisão e limite de folhas para evitar *overfitting*.
  3. **Rede Neural Artificial (MLP):**
     - Testadas arquiteturas multicamadas, funções de ativação (`relu`) e otimizadores (`adam`).

---

# Resultados: Comparativo de Performance
<!-- fala: Rafael -->

| Modelo | Acurácia (Teste) | F1-Score | Diferença (Teste - Treino) |
|--------|:----------------:|:--------:|:-------------------------:|
| KNN | 54.75% | 0.5466 | +1.02% |
| **Árvore de Decisão** | **59.05%** | **0.5858** | **+4.54%** |
| MLP (Rede Neural) | 54.75% | 0.5444 | +3.15% |

- **O Modelo Vencedor:** Árvore de Decisão com Profundidade=5 limitou a complexidade aos padrões reais dos dados.
- O resultado de 59% atinge o "teto" de performance esperado pela literatura para este dataset.

---

# Análise Visual: Matrizes de Confusão

![Matrizes de Confusão](output/matrizes_confusao.png){width=100%}

---

# Análise Não Supervisionada: K-Means
<!-- Fala: Brunna -->

- **O Experimento:** Removendo os rótulos, aplicamos *K-Means* variando K de 2 a 10.
- **Métricas Encontradas:**
  - Melhor K = 7
  - *Silhouette Score* = 0.1745
  - *Davies-Bouldin* = 1.9708
- **Interpretação Crítica:** Os valores indicam baixa coesão e sobreposição massiva dos clusters. 
- **O que isso nos ensina?** A estrutura puramente matemática (distância euclidiana das variáveis demográficas) não reflete as "gavetas" de classificação de métodos contraceptivos. 

---

# Perspectivas e Limitações (Além do Clássico)
<!-- Fala: Brunna -->

- **A Barreira Oculta:** O comportamento humano apresenta "ruído" impossível de modelar apenas com 9 features categóricas.
- **Onde GenAI pode entrar no futuro?**
  - *Feature Engineering Semântico:* Modelos fundacionais poderiam enriquecer as categorias demográficas com dados de censo.
  - *Agentes de LLM:* Poderiam analisar os perfis de erro da matriz de confusão e sugerir hipóteses comportamentais que modelos puramente estatísticos ignoram.
- O pipeline clássico atinge seu limite (59%), provando que o Gargalo agora são os *Dados*, não o *Algoritmo*.

---

# Conclusão e Encerramento
<!-- fala: Brunna -->

- Cumprimos os requisitos da disciplina tratando o problema como um processo de engenharia ponta a ponta.
- Tomamos decisões conscientes de pré-processamento (One-Hot, Scalers distintos).
- Evitamos *overfitting* através de experimentação rigorosa.
- Compreendemos que, na Inteligência Artificial, interpretar a limitação de um dataset é tão valioso quanto o treinamento do modelo em si.

### Obrigado! Perguntas?
