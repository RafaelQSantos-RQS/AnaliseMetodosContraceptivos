# Análise de Métodos Contraceptivos

Classificação de métodos contraceptivos utilizando o dataset **CMC (Contraceptive Method Choice)** do UCI Machine Learning Repository. O problema consiste em prever o método contraceptivo utilizado por mulheres casadas com base em características demográficas e socioeconômicas.

## Dataset

- **Fonte:** UCI Machine Learning Repository — *Contraceptive Method Choice*
- **Amostras:** 1.473
- **Features:** 9 (7 categóricas, 2 numéricas)
- **Classes alvo (3):**

| Classe | Rótulo | Amostras |
|--------|--------|:--------:|
| 1 | Nenhum uso | 629 |
| 2 | Longo prazo | 333 |
| 3 | Curto prazo | 511 |

### Features

| Feature | Tipo | Descrição |
|---------|:----:|-----------|
| `idade_esposa` | numérica | Idade da esposa (16–49 anos) |
| `educacao_esposa` | categórica | Escolaridade da esposa (1=baixa, 4=alta) |
| `educacao_marido` | categórica | Escolaridade do marido (1=baixa, 4=alta) |
| `num_filhos` | numérica | Número de filhos (0–16) |
| `religiao` | binária | 0=Religião não islâmica, 1=Islâmica |
| `trabalhando` | binária | 0=Trabalhando, 1=Não trabalhando |
| `ocupacao_marido` | categórica | Ocupação do marido (1–4) |
| `nivel_vida` | categórica | Nível de vida (1=baixo, 4=alto) |
| `exposicao_midia` | binária | 0=Exposição boa, 1=Exposição não boa |

## Modelos

Três modelos supervisionados com *GridSearchCV* para otimização de hiperparâmetros e um modelo não supervisionado:

### Supervisionados

| Modelo | Acurácia | Precisão | Recall | F1-Score |
|--------|:--------:|:--------:|:------:|:--------:|
| **KNN** | 0.5498 | 0.5461 | 0.5498 | 0.5476 |
| **Árvore de Decisão** | **0.5905** | **0.5879** | **0.5905** | **0.5858** |
| **Rede Neural (MLP)** | 0.5475 | 0.5427 | 0.5475 | 0.5444 |

**Melhor modelo:** Árvore de Decisão com 59,05% de acurácia.

### Não supervisionado

| Modelo | Melhor K | Silhouette Score | Davies-Bouldin |
|--------|:--------:|:----------------:|:--------------:|
| **K-Means** | 7 | 0.1745 | 1.9708 |

### Pré-processamento

- **One-hot encoding** nas 7 features categóricas → 22 colunas binárias
- **StandardScaler** nas features numéricas (`idade_esposa`, `num_filhos`) para modelos baseados em distância
- **StandardScaler total** para a Rede Neural (MLP)

## Resultados

Os scores entre 55% e 59% estão dentro do esperado para este dataset — a acurácia máxima reportada na literatura com algoritmos clássicos fica entre 55% e 62%. A sobreposição natural entre as classes ocorre porque a escolha contraceptiva depende de fatores culturais e pessoais não capturados nas 9 features disponíveis.

## Estrutura do Projeto

```
.
├── data/                     # Dataset
│   ├── cmc.data
│   └── cmc.names
├── docs/                     # Documentação
│   ├── img/                  # Imagens para documentação
│   └── relatorio.txt         # Relatório completo da análise
├── output/                   # Artefatos gerados (ignorados pelo git)
│   ├── arvore_decisao.png
│   ├── comparacao_modelos.png
│   ├── matrizes_confusao.png
│   └── relatorio.txt
├── main.py                   # Script principal
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

## Como Executar

### Requisitos

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) (gerenciador de pacotes)

### Instalação e execução

```bash
# Instalar dependências
uv sync

# Executar a análise
uv run python main.py
```

O script irá:
1. Carregar e pré-processar os dados de `data/cmc.data`
2. Treinar e otimizar os 3 modelos supervisionados (KNN, Árvore de Decisão, MLP)
3. Executar o K-Means para análise não supervisionada
4. Gerar gráficos comparativos em `output/`
5. Exibir o resumo dos resultados no terminal
