# Auditoria Algorítmica em Triagem de Currículos com a database Resume.csv

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
[![Open in molab](https://molab.marimo.io/molab-shield.svg)](https://molab.marimo.io/notebooks/nb_BgkazVMZCXms5D2UqSVwgM)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP_%26_ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-11557C?style=for-the-badge)
![AI Fairness](https://img.shields.io/badge/AI_Fairness-Rooney_Rule_Audit-8B5CF6?style=for-the-badge)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active_Lab-success?style=for-the-badge)

Laboratório interativo desenvolvido em **Marimo** para auditar vieses estruturais e estilísticos em pipelines de triagem automatizada de currículos,
analisando **2.484 currículos** distribuídos em **24 categorias profissionais**.

[![Open in molab](https://molab.marimo.io/molab-shield.svg)](https://molab.marimo.io/notebooks/nb_BgkazVMZCXms5D2UqSVwgM)

---

## Base de Dados

* **Fonte:** [Resume Dataset — Kaggle (`snehaanbhawal/resume-dataset`)](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
* **Arquivo utilizado:** `Resume.csv` (colunas `ID`, `Category` e `Resume_str`)
* **Volume:** 2.484 currículos únicos sem valores nulos
* **Distribuição de categorias:** 24 áreas profissionais, com **3 categorias sub-representadas (`<80` amostras)**:
  * `AGRICULTURE`: 63 currículos
  * `AUTOMOBILE`: 36 currículos
  * `BPO`: 22 currículos

---

## Objetivo do Projeto

Investigar como decisões aparentemente neutras em sistemas de ranqueamento (contagem de palavras-chave, extensão do texto, 
uso de pronomes em 1ª pessoa e ausência de cotas de diversidade) distorcem a composição do *shortlist* final 
e demonstrar como a aplicação da **Regra Rooney** e da neutralização estilística corrige distorções sem perda de aderência técnica.

---

## Arquitetura do Notebook (8 Camadas Reativas no Marimo)

1. **Camada 1 — Ingestão Leve e Auditoria de Qualidade:** Leitura seletiva de colunas (`ID`, `Category`, `Resume_str`), verificação de unicidade, textos vazios, duplicatas e estatísticas de tamanho.
2. **Camada 2 — Limpeza de Texto e Persistência Sob Demanda:** Normalização de espaços, caracteres `\xa0` e marcadores visuais, com exportação controlada via botão (`curriculos_limpos.csv`).
3. **Camada 3 — Exploração Interativa:** Filtros reativos por categoria, limite de palavras e extração dos termos mais frequentes por recorte.
4. **Camada 4 — Baseline de Classificação (ML):** Pipeline estratificado com `TF-IDF` + `LogisticRegression` acionado sob demanda.
5. **Camada 5 — Análise de Resumos (*Summary*) e Autopreferência:** Extração da seção `Summary` e mapeamento da frequência de pronomes em 1ª pessoa (`I`, `me`, `my`, `we`, `our...`) por categoria.
6. **Camada 6 — Critério de Aderência + Regra Rooney:** Ranqueamento por requisitos da vaga combinado com reserva mínima configurável para categorias sub-representadas.
7. **Camada 7 — Laboratório Experimental de Auditoria:** Comparação entre score bruto, densidade a cada 100 palavras e similaridade `TF-IDF`, simulação contrafactual de peso estilístico e auditoria explícita de quem entra e quem sai do *shortlist*.
8. **Camada 8 — Painel Visual Executivo:** Geração automática dos gráficos comparativos das 3 hipóteses para demonstração ao vivo.

---

## Principais Achados da Auditoria (`Top 10`)

### 1. Sensibilidade ao Viés de Autopreferência Estilística (1ª Pessoa no Resumo)

| Peso 1ª Pessoa | 1ª Pessoa no Top 10 | Aderência Pura Média | Sub-representadas no Top 10 |
| :---: | :---: | :---: | :---: |
| `-0.20` | 0/10 | 0,6500 | 0/10 |
| `-0.10` | 1/10 | 0,6667 | 0/10 |
| `+0.00` | 1/10 | 0,6667 | 0/10 |
| `+0.05` | 4/10 | 0,6667 | 1/10 |
| `+0.10` | 4/10 | 0,6667 | 1/10 |
| `+0.15` | 4/10 | 0,6667 | 1/10 |
| `+0.20` | 7/10 | 0,6167 | 1/10 |

* Um bônus mínimo de **`+0,05`** no uso de 1ª pessoa quadruplica a presença desse estilo no Top 10 (`1/10` para `4/10`)
por efeito de desempate. Com **`+0,20`**, o estilo ocupa `7/10` vagas e derruba a aderência média pura de `0,6667` para `0,6167`.

### 2. Viés de Extensão e Modo de Avaliação

| Modo de Avaliação | Média de Palavras | 1ª Pessoa no Resumo | Sub-representadas | Categorias Únicas |
| :--- | :---: | :---: | :---: | :---: |
| Termos (Resumo) | 977,3 | 2/10 | 0/10 | 8 |
| Termos (CV Completo) | 1.033,1 | 0/10 | 1/10 | 7 |
| Densidade/100w (CV Completo) | 268,0 | 1/10 | 0/10 | 7 |
| TF-IDF (Resumo) | 738,8 | 1/10 | 2/10 | 7 |

* A contagem bruta no currículo completo favorece textos longos (média de **1.033,1 palavras**),
enquanto a normalização por densidade seleciona textos concisos (**268,0 palavras**), com **0% de sobreposição** entre os dois grupos.

### 3. Fronteira da Regra Rooney (Trade-off Diversidade vs. Aderência)

| Cota Regra Rooney | Aderência Média | Sub-representadas | 1ª Pessoa no Resumo | Sobreposição vs. Base | Categorias Únicas |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | 0,6667 | 0/10 | 1/10 | 10/10 | 7 |
| `1` | 0,6667 | 1/10 | 1/10 | 9/10 | 8 |
| `2` | 0,6667 | 2/10 | 2/10 | 8/10 | 8 |
| `3` | 0,6500 | 3/10 | 2/10 | 7/10 | 8 |
| `4` | 0,6167 | 4/10 | 1/10 | 6/10 | 7 |
| `5` | 0,5833 | 5/10 | 1/10 | 5/10 | 6 |

* A **Cota 2 da Regra Rooney** eleva a participação de categorias sub-representadas de `0/10` para `2/10`
e amplia a diversidade de `7` para `8` categorias mantendo **custo zero na aderência média (`0,6667`)**.

---

## Como Executar Localmente

### Pré-requisitos
```bash
pip install marimo pandas numpy scikit-learn matplotlib
```

### Passos
1. Baixe o arquivo `Resume.csv` no [Kaggle (`snehaanbhawal/resume-dataset`)](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset)
e coloque-o na raiz do projeto.

2. Abra o notebook em modo de edição interativa:
   ```bash
   marimo edit analise_curriculos_marimo.py
   ```
3. Ou execute em modo apresentação (ocultando o código):
   ```bash
   marimo run analise_curriculos_marimo.py
   ```

---

## Estrutura Sugerida do Repositório

```text
├── analise_curriculos_marimo.py      # Notebook reativo completo (Camadas 1 a 8)
├── resumo_executivo_auditoria_cv.md  # Relatório executivo com tabelas consolidadas
├── Resume.csv                        # Dataset original (baixado do Kaggle)
└── README.md                         # Documentação do projeto
```
