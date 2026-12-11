# Auditoria Algorítmica em Triagem de Currículos (CV Bias & Rooney Rule Lab)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Marimo](https://img.shields.io/badge/Notebook-Marimo-00A67E?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Data-Pandas-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Charts-Matplotlib-11557C)
![AI Fairness](https://img.shields.io/badge/AI%20Fairness-Rooney%20Rule%20Audit-8A2BE2)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active%20Lab-success)

Laboratório interativo desenvolvido em **Marimo** para auditar vieses ocultos em sistemas automatizados de triagem e ranqueamento de currículos (`Resume.csv`), avaliando o impacto de **estilo redacional (1ª pessoa)**, **extensão do texto** e **representatividade de áreas** por meio de uma adaptação da **Regra Rooney**.

## Contexto e Motivação

Sistemas automáticos de triagem parecem puramente objetivos ao ranquear candidatos por palavras-chave ou similaridade textual, mas decisões aparentemente neutras de pontuação podem distorcer a lista final (*shortlist*) sem ganho real de aderência aos requisitos da vaga:

1. **Invisibilidade de áreas menores:** Em uma base de **2.484 currículos** distribuídos em **24 categorias**, áreas com menor volume de amostras — como `AGRICULTURE` (63), `AUTOMOBILE` (36) e `BPO` (22) — tendem a desaparecer do *Top K* espontâneo.
2. **Viés de autopreferência estilística:** Pequenos bônus ou critérios de desempate favoráveis ao uso de pronomes em 1ª pessoa (`I`, `my`, `we`, `our...`) alteram significativamente quem avança para entrevista.
3. **Viés de extensão:** A contagem bruta de termos no currículo completo favorece textos extensos em detrimento de resumos objetivos.

## Arquitetura do Notebook (`analise_curriculos_marimo.py`)

O pipeline foi construído de forma modular e reativa no **Marimo** em **8 camadas**:

* **Camada 1 — Ingestão Leve e Auditoria de Qualidade:** Carregamento otimizado (`ID`, `Category`, `Resume_str`) e diagnóstico de unicidade, vazios e distribuição de tamanho.
* **Camada 2 — Limpeza de Texto e Persistência:** Normalização de espaços, caracteres especiais e deduplicação com exportação sob demanda (`curriculos_limpos.csv`).
* **Camada 3 — Exploração Interativa:** Filtros dinâmicos por categoria, limite de palavras e frequência de termos.
* **Camada 4 — Baseline de Classificação:** Modelo de referência com `TF-IDF` + `LogisticRegression` (split estratificado 80/20).
* **Camada 5 — Extração de Resumos e Autopreferência:** Isolamento da seção `Summary` e mapeamento de uso de pronomes em 1ª pessoa por categoria.
* **Camada 6 — Critério de Aderência + Regra Rooney:** Ranqueamento transparente por requisitos da vaga combinado com cota mínima para categorias sub-representadas (`<80` currículos).
* **Camada 7 — Laboratório Experimental de Auditoria:** Comparação entre aderência por termos, densidade a cada 100 palavras e similaridade `TF-IDF`, com simulação de peso estilístico e rastreamento explícito de quem entra e quem sai do *shortlist*.
* **Camada 8 — Painel Visual Executivo:** Geração automática de gráficos comparativos das três hipóteses testadas.

## Principais Resultados da Auditoria (`N = 2.484`)

### 1. Sensibilidade ao Viés de Autopreferência (Top 10)

* Com peso estilístico neutro (`0,00`), candidatos que usam 1ª pessoa no resumo ocupam **1/10 (10%)** das vagas do Top 10.
* Um ajuste mínimo de **`+0,05`** (menor que 1 palavra-chave adicional) eleva essa presença para **4/10 (40%)** por efeito de desempate.
* A partir de **`+0,20`**, candidatos em 1ª pessoa ocupam **7/10 (70%)** do *shortlist*, reduzindo a aderência pura média de **0,6667** para **0,6167**.

### 2. Viés de Extensão por Modo de Avaliação (Top 10)

* **Contagem bruta no CV completo:** seleciona currículos com média de **1.033,1 palavras**.
* **Densidade a cada 100 palavras:** seleciona currículos com média de **268,0 palavras** (**0% de sobreposição** com a contagem bruta).
* **TF-IDF no resumo:** equilibra extensão (**738,8 palavras** médias) e inclui espontaneamente **2/10** candidatos de categorias sub-representadas.

### 3. Fronteira da Regra Rooney (Custo Zero até a Cota 2)

| Cota Regra Rooney (`<80` CVs) | Aderência Média | Sub-representadas no Top 10 | 1ª Pessoa no Resumo | Categorias Únicas |
| :--- | :---: | :---: | :---: | :---: |
| **0 (Baseline)** | 0,6667 | 0/10 | 1/10 | 7 |
| **1** | 0,6667 | 1/10 | 1/10 | 8 |
| **2 (Ponto ótimo)** | **0,6667** | **2/10** | **2/10** | **8** |
| **3** | 0,6500 | 3/10 | 2/10 | 8 |
| **4** | 0,6167 | 4/10 | 1/10 | 7 |
| **5** | 0,5833 | 5/10 | 1/10 | 6 |

> **Conclusão prática:** Adotar a **Cota 2** da Regra Rooney eleva a representatividade de áreas menores de **0% para 20%** e amplia a diversidade de **7 para 8 categorias** sem perda de aderência técnica média (**0,6667**).

## Como Executar Localmente

### Pré-requisitos

* Python 3.10+
* Arquivo `Resume.csv` na raiz do projeto

### Instalação

```bash
pip install marimo pandas numpy scikit-learn matplotlib
```

### Rodar em modo interativo (edição e exploração)

```bash
marimo edit analise_curriculos_marimo.py
```

### Rodar em modo aplicativo (para apresentação sem código)

```bash
marimo run analise_curriculos_marimo.py
```

## Estrutura Sugerida do Repositório

```text
.
├── analise_curriculos_marimo.py      # Notebook reativo completo (Camadas 1 a 8)
├── resumo_executivo_auditoria_cv.md  # Relatório executivo e tabelas consolidadas
├── Resume.csv                        # Dataset de entrada (não versionado se privado)
└── README.md                         # Documentação principal do projeto
```

## Próximos Passos

* Incorporar análise contrafactual pareada (reescrita neutra vs. 1ª pessoa mantendo competências idênticas).
* Expandir a auditoria de seções estruturadas (`Skills`, `Experience`, `Education`) a partir de `Resume_html`.