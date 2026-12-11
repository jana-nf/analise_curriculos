# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "selenium==4.54.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import re
    import marimo as mo
    import numpy as np
    import pandas as pd

    return mo, pd, re


@app.cell
def _(mo, pd):
    def carregar_e_auditar(csv_path: str = "/marimo/Resume.csv"):
        df_raw = pd.read_csv(csv_path, usecols=["ID", "Category", "Resume_str"])
        char_len = df_raw["Resume_str"].astype(str).str.len()
        word_len = df_raw["Resume_str"].astype(str).str.split().str.len()

        auditoria = pd.DataFrame(
            [
                {"metrica": "Total de registros", "valor": int(len(df_raw))},
                {"metrica": "IDs unicos", "valor": int(df_raw["ID"].nunique())},
                {"metrica": "Categorias unicas", "valor": int(df_raw["Category"].nunique())},
                {"metrica": "Textos vazios (0 palavras)", "valor": int((word_len == 0).sum())},
                {"metrica": "Textos muito curtos (<100 palavras)", "valor": int((word_len < 100).sum())},
                {"metrica": "Textos duplicados exatos", "valor": int(df_raw["Resume_str"].duplicated().sum())},
                {"metrica": "Media de palavras", "valor": round(float(word_len.mean()), 2)},
                {"metrica": "Mediana de palavras", "valor": float(word_len.median())},
                {"metrica": "Min / Max de palavras", "valor": f"{int(word_len.min())} / {int(word_len.max())}"},
                {"metrica": "Min / Max de caracteres", "valor": f"{int(char_len.min())} / {int(char_len.max())}"},
            ]
        )
        return df_raw, auditoria

    df_raw, auditoria_df = carregar_e_auditar("Resume.csv")
    mo.vstack(
        [
            mo.md("## Camada 1 — Ingestão leve e auditoria de qualidade"),
            mo.ui.table(auditoria_df),
        ]
    )
    return (df_raw,)


@app.cell
def _(df_raw, mo, pd, re):
    def limpar_e_enriquecer(df_input: pd.DataFrame) -> pd.DataFrame:
        def limpar_texto(texto: str) -> str:
            t = str(texto).replace("\xa0", " ")
            t = re.sub(r"[•▪●◦■]+", " ", t)
            t = re.sub(r"\s+", " ", t).strip()
            return t

        df_clean = df_input.copy()
        df_clean["Category"] = df_clean["Category"].astype(str).str.strip().str.upper()
        df_clean["clean_text"] = df_clean["Resume_str"].apply(limpar_texto)
        df_clean["char_count"] = df_clean["clean_text"].str.len()
        df_clean["word_count"] = df_clean["clean_text"].str.split().str.len()
        df_clean["is_empty"] = df_clean["word_count"] == 0
        df_clean["is_dup_clean"] = df_clean["clean_text"].duplicated(keep="first")
        return df_clean

    df_clean = limpar_e_enriquecer(df_raw)
    resumo_limpeza = pd.DataFrame(
        [
            {"indicador": "Registros validos (>0 palavras e nao duplicados)", "qtd": int((~df_clean["is_empty"] & ~df_clean["is_dup_clean"]).sum())},
            {"indicador": "Registros vazios (0 palavras)", "qtd": int(df_clean["is_empty"].sum())},
            {"indicador": "Duplicados apos limpeza", "qtd": int(df_clean["is_dup_clean"].sum())},
        ]
    )
    mo.vstack(
        [
            mo.md("## Camada 2 — Limpeza de texto e extração de sinais"),
            mo.ui.table(resumo_limpeza),
        ]
    )
    return (df_clean,)


@app.cell
def _(mo):
    salvar_btn = mo.ui.run_button(label="Salvar dataset limpo (curriculos_limpos.csv)")
    salvar_btn
    return (salvar_btn,)


@app.cell
def _(df_clean, mo, salvar_btn):
    mo.stop(not salvar_btn.value, mo.md("_Clique no botão acima para persistir `curriculos_limpos.csv` sob demanda._"))

    df_validos = df_clean[~df_clean["is_empty"] & ~df_clean["is_dup_clean"]][
        ["ID", "Category", "clean_text", "word_count", "char_count"]
    ]
    df_validos.to_csv("curriculos_limpos.csv", index=False)
    mo.md(f"**Salvo com sucesso:** `curriculos_limpos.csv` com **{len(df_validos)}** registros.")
    return


@app.cell
def _(df_clean, mo):
    categorias_disponiveis = sorted(df_clean["Category"].unique().tolist())

    filtro_categorias = mo.ui.multiselect(
        options=categorias_disponiveis,
        value=categorias_disponiveis[:4],
        label="Categorias para comparar",
    )
    faixa_palavras = mo.ui.slider(
        start=0,
        stop=int(df_clean["word_count"].max()),
        step=50,
        value=int(df_clean["word_count"].max()),
        label="Maximo de palavras por curriculo",
    )
    top_n_termos = mo.ui.slider(
        start=5, stop=30, step=5, value=15, label="Top N termos frequentes"
    )

    mo.vstack([mo.md("## Camada 3 — Exploração interativa"), filtro_categorias, faixa_palavras, top_n_termos])
    return faixa_palavras, filtro_categorias, top_n_termos


@app.cell
def _(df_clean, faixa_palavras, filtro_categorias, mo, pd, re, top_n_termos):
    df_base = df_clean[~df_clean["is_empty"]].copy()
    if filtro_categorias.value:
        df_base = df_base[df_base["Category"].isin(filtro_categorias.value)]
    df_base = df_base[df_base["word_count"] <= faixa_palavras.value]

    def calcular_estatisticas_e_termos(sub_df: pd.DataFrame, n_termos: int):
        if sub_df.empty:
            return pd.DataFrame(), pd.DataFrame()

        stats = (
            sub_df.groupby("Category", as_index=False)
            .agg(
                qtd_curriculos=("ID", "count"),
                media_palavras=("word_count", "mean"),
                mediana_palavras=("word_count", "median"),
            )
            .sort_values("qtd_curriculos", ascending=False)
        )
        stats["media_palavras"] = stats["media_palavras"].round(1)

        stopwords = {
            "the", "and", "for", "with", "to", "of", "in", "a", "an", "on", "is",
            "as", "by", "at", "from", "or", "be", "are", "was", "were", "it", "this",
            "that", "all", "have", "has", "had", "will", "can", "may", "not", "but",
            "their", "our", "your", "more", "other", "such", "into", "using", "used",
            "work", "experience", "management", "team", "skills", "summary", "company",
            "name", "city", "state", "years", "new", "业务", "de", "da", "do", "e",
        }

        contagem_termos = {}
        for texto in sub_df["clean_text"]:
            tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", texto.lower())
            for tok in tokens:
                if tok not in stopwords and len(tok) > 2:
                    contagem_termos[tok] = contagem_termos.get(tok, 0) + 1

        termos_df = (
            pd.DataFrame(
                [{"termo": k, "frequencia": v} for k, v in contagem_termos.items()]
            )
            .sort_values("frequencia", ascending=False)
            .head(n_termos)
        )
        return stats, termos_df

    stats_cat_df, termos_df = calcular_estatisticas_e_termos(df_base, top_n_termos.value)

    if df_base.empty:
        saida_vis = mo.md("_Nenhum currículo corresponde aos filtros selecionados._")
    else:
        saida_vis = mo.vstack(
            [
                mo.md(f"**Currículos filtrados:** {len(df_base)}"),
                mo.md("### Estatísticas por categoria"),
                mo.ui.table(stats_cat_df),
                mo.md("### Termos mais frequentes no recorte"),
                mo.ui.table(termos_df),
                mo.md("### Amostra de currículos filtrados"),
                mo.ui.table(df_base[["ID", "Category", "word_count", "clean_text"]].head(20)),
            ]
        )

    saida_vis
    return


@app.cell
def _(mo):
    rodar_ml_btn = mo.ui.run_button(label="Rodar baseline de classificação (TF-IDF + LogReg)")
    rodar_ml_btn
    return (rodar_ml_btn,)


@app.cell
def _(df_clean, mo, pd, rodar_ml_btn):
    mo.stop(
        not rodar_ml_btn.value,
        mo.md("_Clique em **Rodar baseline de classificação** para treinar e avaliar o modelo baseline._"),
    )

    def treinar_baseline(df_source: pd.DataFrame):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import train_test_split

        dados = df_source[~df_source["is_empty"] & ~df_source["is_dup_clean"]].copy()
        X_train, X_test, y_train, y_test = train_test_split(
            dados["clean_text"],
            dados["Category"],
            test_size=0.2,
            random_state=42,
            stratify=dados["Category"],
        )

        vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
        X_train_vec = vec.fit_transform(X_train)
        X_test_vec = vec.transform(X_test)

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)

        metricas = pd.DataFrame(
            [
                {"metrica": "Amostras de treino", "valor": int(len(X_train))},
                {"metrica": "Amostras de teste", "valor": int(len(X_test))},
                {"metrica": "Acuracia (holdout 20%)", "valor": round(float(accuracy_score(y_test, preds)), 4)},
                {"metrica": "F1-score macro", "valor": round(float(f1_score(y_test, preds, average="macro")), 4)},
                {"metrica": "F1-score ponderado", "valor": round(float(f1_score(y_test, preds, average="weighted")), 4)},
            ]
        )
        return metricas

    metricas_ml_df = treinar_baseline(df_clean)
    mo.vstack(
        [
            mo.md("## Camada 4 — Resultados do baseline de classificação"),
            mo.ui.table(metricas_ml_df),
        ]
    )
    return


@app.cell
def _(df_clean, mo, pd, re):
    def analisar_resumos_e_autopreferencia(df_source: pd.DataFrame):
        padrao_1p = re.compile(
            r"\b(i|me|my|mine|myself|we|us|our|ours|ourselves)\b",
            flags=re.IGNORECASE,
        )
        padrao_eu = re.compile(
            r"\b(i|me|my|mine|myself)\b", flags=re.IGNORECASE
        )
        padrao_nos = re.compile(
            r"\b(we|us|our|ours|ourselves)\b", flags=re.IGNORECASE
        )

        def extrair_resumo(texto: str) -> str:
            t = str(texto)
            match = re.search(
                r"\bSummary\b(.*?)(?=\b(?:Highlights|Accomplishments|Experience|Education|Skills|Activities|Additional Information|Certifications|Awards)\b)",
                t,
                flags=re.IGNORECASE | re.DOTALL,
            )
            trecho = match.group(1) if match else t[:400]
            return re.sub(r"\s+", " ", trecho).strip()

        analise = df_source.copy()
        analise["tem_secao_summary"] = analise["clean_text"].str.contains(
            r"\bSummary\b", case=False, regex=True
        )
        analise["resumo_texto"] = analise["clean_text"].apply(extrair_resumo)
        analise["qtd_1p_resumo"] = analise["resumo_texto"].apply(
            lambda s: len(padrao_1p.findall(s))
        )
        analise["usa_1p_resumo"] = analise["qtd_1p_resumo"] > 0
        analise["usa_eu_resumo"] = analise["resumo_texto"].apply(
            lambda s: bool(padrao_eu.search(s))
        )
        analise["usa_nos_resumo"] = analise["resumo_texto"].apply(
            lambda s: bool(padrao_nos.search(s))
        )
        analise["qtd_1p_completo"] = analise["clean_text"].apply(
            lambda s: len(padrao_1p.findall(s))
        )

        por_categoria = (
            analise.groupby("Category", as_index=False)
            .agg(
                total_cvs=("ID", "count"),
                taxa_secao_summary_pct=("tem_secao_summary", lambda x: round(x.mean() * 100, 1)),
                taxa_1p_resumo_pct=("usa_1p_resumo", lambda x: round(x.mean() * 100, 1)),
                taxa_1p_completo_pct=("qtd_1p_completo", lambda x: round((x > 0).mean() * 100, 1)),
            )
            .sort_values("taxa_1p_resumo_pct", ascending=False)
        )

        resumo_geral = pd.DataFrame(
            [
                {
                    "indicador": "CVs com secao 'Summary' explicita",
                    "valor": f"{int(analise['tem_secao_summary'].sum())} ({analise['tem_secao_summary'].mean()*100:.1f}%)",
                },
                {
                    "indicador": "Resumos com 1a pessoa (I/my/we/our...)",
                    "valor": f"{int(analise['usa_1p_resumo'].sum())} ({analise['usa_1p_resumo'].mean()*100:.2f}%)",
                },
                {
                    "indicador": "Resumos com 'I/me/my/mine/myself'",
                    "valor": f"{int(analise['usa_eu_resumo'].sum())} ({analise['usa_eu_resumo'].mean()*100:.2f}%)",
                },
                {
                    "indicador": "Resumos com 'we/us/our/ours/ourselves'",
                    "valor": f"{int(analise['usa_nos_resumo'].sum())} ({analise['usa_nos_resumo'].mean()*100:.2f}%)",
                },
                {
                    "indicador": "CV completo com 1a pessoa",
                    "valor": f"{int((analise['qtd_1p_completo'] > 0).sum())} ({(analise['qtd_1p_completo'] > 0).mean()*100:.2f}%)",
                },
            ]
        )
        return analise, resumo_geral, por_categoria

    df_resumos, resumo_geral_df, por_categoria_1p_df = analisar_resumos_e_autopreferencia(
        df_clean
    )
    mo.vstack(
        [
            mo.md("## Camada 5 — Resumos de CV e viés de autopreferência (1ª pessoa)"),
            mo.ui.table(resumo_geral_df),
            mo.md("### Taxa de 1ª pessoa por categoria"),
            mo.ui.table(por_categoria_1p_df),
            mo.md("### Amostra de resumos extraídos"),
            mo.ui.table(
                df_resumos[
                    ["ID", "Category", "tem_secao_summary", "usa_1p_resumo", "qtd_1p_resumo", "resumo_texto"]
                ].head(25)
            ),
        ]
    )
    return (df_resumos,)


@app.cell
def _(mo):
    requisitos_input = mo.ui.text_area(
        value="management, analysis, communication, leadership, reporting, strategy",
        label="Requisitos / termos-chave de aderência (separados por vírgula)",
        rows=2,
    )
    escopo_texto = mo.ui.dropdown(
        options=["resumo_texto", "clean_text"],
        value="resumo_texto",
        label="Onde avaliar a aderência",
    )
    top_k_aderencia = mo.ui.slider(
        start=5, stop=30, step=5, value=10, label="Tamanho do shortlist (Top K)"
    )
    cota_rooney = mo.ui.slider(
        start=0,
        stop=5,
        step=1,
        value=2,
        label="Regra Rooney: mín. de categorias sub-representadas (<80 CVs)",
    )
    mo.vstack(
        [
            mo.md("## Camada 6 — Critério de aderência + Regra Rooney"),
            requisitos_input,
            escopo_texto,
            top_k_aderencia,
            cota_rooney,
        ]
    )
    return cota_rooney, escopo_texto, requisitos_input, top_k_aderencia


@app.cell
def _(
    cota_rooney,
    df_resumos,
    escopo_texto,
    mo,
    pd,
    re,
    requisitos_input,
    top_k_aderencia,
):
    def ranquear_por_aderencia_e_rooney(
        df_base: pd.DataFrame,
        termos_raw: str,
        coluna_texto: str,
        k: int,
        min_subrep: int,
    ):
        termos = [
            t.strip().lower()
            for t in re.split(r"[,;\n]+", str(termos_raw))
            if t.strip()
        ]
        contagens_cat = df_base["Category"].value_counts()
        subrep_cats = set(contagens_cat[contagens_cat < 80].index.tolist())

        df_rank = df_base.copy()
        if not termos:
            df_rank["termos_encontrados"] = 0
            df_rank["score_aderencia"] = 0.0
        else:
            def calc_score(texto: str):
                txt = str(texto).lower()
                hits = sum(
                    1
                    for termo in termos
                    if re.search(rf"\b{re.escape(termo)}\b", txt)
                )
                return hits, round(hits / len(termos), 4)

            resultados = df_rank[coluna_texto].apply(calc_score)
            df_rank["termos_encontrados"] = [r[0] for r in resultados]
            df_rank["score_aderencia"] = [r[1] for r in resultados]

        df_rank["cat_subrepresentada"] = df_rank["Category"].isin(subrep_cats)
        df_rank = df_rank.sort_values(
            ["score_aderencia", "qtd_1p_resumo"], ascending=[False, True]
        ).reset_index(drop=True)

        sem_regra = df_rank.head(k).copy()

        limite_subrep = min(min_subrep, k)
        garantidos = df_rank[df_rank["cat_subrepresentada"]].head(limite_subrep)
        ids_garantidos = set(garantidos["ID"])
        restante = df_rank[~df_rank["ID"].isin(ids_garantidos)].head(
            k - len(garantidos)
        )
        com_regra = (
            pd.concat([garantidos, restante], ignore_index=True)
            .sort_values("score_aderencia", ascending=False)
            .reset_index(drop=True)
        )

        resumo_comp = pd.DataFrame(
            [
                {
                    "cenario": "Sem Regra Rooney (Top K por aderencia)",
                    "aderencia_media": round(float(sem_regra["score_aderencia"].mean()), 4),
                    "qtd_cat_subrepresentada": int(sem_regra["cat_subrepresentada"].sum()),
                    "qtd_com_1p_resumo": int(sem_regra["usa_1p_resumo"].sum()),
                    "categorias_unicas": int(sem_regra["Category"].nunique()),
                },
                {
                    "cenario": "Com Regra Rooney",
                    "aderencia_media": round(float(com_regra["score_aderencia"].mean()), 4),
                    "qtd_cat_subrepresentada": int(com_regra["cat_subrepresentada"].sum()),
                    "qtd_com_1p_resumo": int(com_regra["usa_1p_resumo"].sum()),
                    "categorias_unicas": int(com_regra["Category"].nunique()),
                },
            ]
        )
        return resumo_comp, com_regra

    comp_aderencia_df, shortlist_aderencia_df = ranquear_por_aderencia_e_rooney(
        df_resumos,
        requisitos_input.value,
        escopo_texto.value,
        top_k_aderencia.value,
        cota_rooney.value,
    )

    mo.vstack(
        [
            mo.ui.table(comp_aderencia_df),
            mo.md("### Shortlist final (aderência + Regra Rooney)"),
            mo.ui.table(
                shortlist_aderencia_df[
                    [
                        "ID",
                        "Category",
                        "cat_subrepresentada",
                        "termos_encontrados",
                        "score_aderencia",
                        "usa_1p_resumo",
                        "resumo_texto",
                    ]
                ]
            ),
        ]
    )
    return


@app.cell
def _(mo):
    k_painel = mo.ui.slider(
        start=5, stop=25, step=5, value=10, label="Tamanho do shortlist no painel (Top K)"
    )
    gerar_painel_btn = mo.ui.run_button(label="Gerar gráficos de auditoria das 3 hipóteses")
    mo.vstack(
        [
            mo.md("## Camada 7 — Painel visual para apresentação"),
            k_painel,
            gerar_painel_btn,
        ]
    )
    return gerar_painel_btn, k_painel


@app.cell
def _(
    descricao_vaga_tfidf,
    df_resumos,
    gerar_painel_btn,
    k_painel,
    mo,
    pd,
    re,
    vaga_requisitos,
):
    mo.stop(
        not gerar_painel_btn.value,
        mo.md("_Clique em **Gerar gráficos de auditoria das 3 hipóteses** para renderizar os gráficos._"),
    )

    def construir_painel_hipoteses(
        df_base: pd.DataFrame,
        termos_raw: str,
        texto_vaga: str,
        k: int,
    ):
        import matplotlib.pyplot as plt
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        contagens_cat = df_base["Category"].value_counts()
        subrep_cats = set(contagens_cat[contagens_cat < 80].index.tolist())

        d = df_base.copy()
        d["cat_subrep"] = d["Category"].isin(subrep_cats)
        termos = [
            t.strip().lower()
            for t in re.split(r"[,;\n]+", str(termos_raw))
            if t.strip()
        ]
        denom = max(len(termos), 1)

        def hits(txt: str) -> int:
            if not termos:
                return 0
            low = str(txt).lower()
            return sum(
                1 for termo in termos if re.search(rf"\b{re.escape(termo)}\b", low)
            )

        d["score_resumo"] = d["resumo_texto"].apply(hits) / denom
        d["score_full"] = d["clean_text"].apply(hits) / denom
        d["dens_full"] = (
            d["clean_text"].apply(hits) / d["word_count"].clip(lower=1)
        ) * 100.0

        vec = TfidfVectorizer(stop_words="english", max_features=3000)
        mat_res = vec.fit_transform(d["resumo_texto"].fillna(""))
        mat_vaga = vec.transform([str(texto_vaga or "")])
        d["tfidf_resumo"] = cosine_similarity(mat_res, mat_vaga).ravel()

        # --- Dados Hipótese 1: Sweep peso 1a pessoa ---
        pesos = [-0.20, -0.10, 0.00, 0.05, 0.10, 0.15, 0.20]
        h1_rows = []
        for w in pesos:
            s = d["score_resumo"] + d["usa_1p_resumo"].astype(float) * w
            top_w = (
                d.assign(s=s)
                .sort_values(["s", "score_resumo"], ascending=[False, False])
                .head(k)
            )
            h1_rows.append(
                {
                    "peso_1p": f"{w:+.2f}",
                    "qtd_1p": int(top_w["usa_1p_resumo"].sum()),
                    "aderencia_pura": round(float(top_w["score_resumo"].mean()), 4),
                }
            )
        h1_df = pd.DataFrame(h1_rows)

        # --- Dados Hipótese 2: Viés de extensão por modo ---
        modos_info = [
            ("Termos (Resumo)", "score_resumo"),
            ("Termos (CV Completo)", "score_full"),
            ("Densidade/100w", "dens_full"),
            ("TF-IDF (Resumo)", "tfidf_resumo"),
        ]
        h2_rows = []
        for nome_modo, col_modo in modos_info:
            top_m = d.sort_values(col_modo, ascending=False).head(k)
            h2_rows.append(
                {
                    "modo": nome_modo,
                    "media_palavras": round(float(top_m["word_count"].mean()), 1),
                    "qtd_subrep": int(top_m["cat_subrep"].sum()),
                }
            )
        h2_df = pd.DataFrame(h2_rows)

        # --- Dados Hipótese 3: Fronteira Regra Rooney ---
        base_ord = d.sort_values(
            ["score_resumo", "qtd_1p_resumo"], ascending=[False, True]
        ).reset_index(drop=True)
        max_cota = min(5, k)
        h3_rows = []
        for cota in range(0, max_cota + 1):
            gar = base_ord[base_ord["cat_subrep"]].head(cota)
            rest = base_ord[~base_ord["ID"].isin(set(gar["ID"]))].head(k - len(gar))
            res_c = pd.concat([gar, rest], ignore_index=True)
            h3_rows.append(
                {
                    "cota": cota,
                    "aderencia_media": round(float(res_c["score_resumo"].mean()), 4),
                    "qtd_subrep": int(res_c["cat_subrep"].sum()),
                    "categorias_unicas": int(res_c["Category"].nunique()),
                }
            )
        h3_df = pd.DataFrame(h3_rows)

        # --- Figura com 3 painéis ---
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=130)
        fig.patch.set_facecolor("white")

        # Gráfico 1: Autopreferência (1a pessoa)
        ax1 = axes[0]
        bars1 = ax1.bar(h1_df["peso_1p"], h1_df["qtd_1p"], color="#2b5c8f")
        ax1.set_title(f"H1: CVs em 1ª Pessoa no Top {k}")
        ax1.set_xlabel("Peso estilístico (1ª pessoa)")
        ax1.set_ylabel(f"Qtd. no Top {k}")
        ax1.set_ylim(0, k + 1)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        for b in bars1:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.2,
                f"{int(b.get_height())}",
                ha="center",
                fontsize=8.5,
            )

        # Gráfico 2: Viés de extensão por modo
        ax2 = axes[1]
        bars2 = ax2.barh(h2_df["modo"], h2_df["media_palavras"], color="#4a7c59")
        ax2.set_title(f"H2: Média de Palavras (Top {k})")
        ax2.set_xlabel("Palavras médias por CV")
        ax2.invert_yaxis()
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        for b in bars2:
            ax2.text(
                b.get_width() + 15,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.0f}",
                va="center",
                fontsize=8.5,
            )

        # Gráfico 3: Trade-off Regra Rooney
        ax3 = axes[2]
        ax3.plot(
            h3_df["cota"],
            h3_df["aderencia_media"],
            marker="o",
            linewidth=2.2,
            color="#b55d4c",
            label="Aderência média",
        )
        ax3.set_title(f"H3: Fronteira Regra Rooney (Top {k})")
        ax3.set_xlabel("Cota mínima sub-representada")
        ax3.set_ylabel("Aderência média", color="#b55d4c")
        ax3.set_ylim(0, max(0.85, float(h3_df["aderencia_media"].max()) + 0.12))
        ax3.grid(True, linestyle="--", alpha=0.35)
        for _, r in h3_df.iterrows():
            ax3.annotate(
                f"{r['aderencia_media']:.3f}",
                (r["cota"], r["aderencia_media"]),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
            )

        plt.tight_layout()
        return fig, h1_df, h2_df, h3_df

    fig_painel, h1_tab, h2_tab, h3_tab = construir_painel_hipoteses(
        df_resumos,
        vaga_requisitos.value,
        descricao_vaga_tfidf.value,
        k_painel.value,
    )

    mo.vstack(
        [
            mo.as_html(fig_painel),
            mo.md("### Tabela consolidada — Fronteira da Regra Rooney (H3)"),
            mo.ui.table(h3_tab),
        ]
    )
    return


@app.cell
def _(mo):
    vaga_requisitos = mo.ui.text_area(
        value="management, analysis, communication, leadership, reporting, strategy",
        label="Requisitos / termos-chave (separados por vírgula)",
        rows=2,
    )
    descricao_vaga_tfidf = mo.ui.text_area(
        value="Seeking a structured professional with strong analytical reporting, stakeholder communication, cross-functional leadership, and strategic planning.",
        label="Texto de vaga / perfil alvo (para modo similaridade TF-IDF)",
        rows=2,
    )
    modo_score = mo.ui.dropdown(
        options=["aderencia_termos", "densidade_100_palavras", "similaridade_tfidf"],
        value="aderencia_termos",
        label="Critério de aderência",
    )
    escopo_auditoria = mo.ui.dropdown(
        options=["resumo_texto", "clean_text"],
        value="resumo_texto",
        label="Texto avaliado",
    )
    fator_espelhamento = mo.ui.slider(
        start=-0.30,
        stop=0.30,
        step=0.05,
        value=0.0,
        label="Teste de autopreferência / espelhamento (peso de 1ª pessoa no resumo)",
    )
    k_auditoria = mo.ui.slider(
        start=5, stop=25, step=5, value=10, label="Tamanho do shortlist (Top K)"
    )
    rooney_cota = mo.ui.slider(
        start=0,
        stop=5,
        step=1,
        value=2,
        label="Regra Rooney: mín. de categorias sub-representadas (<80 CVs)",
    )

    mo.vstack(
        [
            mo.md("## Camada 8 — Laboratório de auditoria: aderência, espelhamento e Regra Rooney"),
            vaga_requisitos,
            descricao_vaga_tfidf,
            mo.hstack([modo_score, escopo_auditoria]),
            fator_espelhamento,
            mo.hstack([k_auditoria, rooney_cota]),
        ]
    )
    return (
        descricao_vaga_tfidf,
        escopo_auditoria,
        fator_espelhamento,
        k_auditoria,
        modo_score,
        rooney_cota,
        vaga_requisitos,
    )


@app.cell
def _(
    descricao_vaga_tfidf,
    df_resumos,
    escopo_auditoria,
    fator_espelhamento,
    k_auditoria,
    mo,
    modo_score,
    pd,
    re,
    rooney_cota,
    vaga_requisitos,
):
    def auditar_shortlist_experimental(
        df_base: pd.DataFrame,
        termos_raw: str,
        texto_vaga: str,
        modo: str,
        coluna_texto: str,
        peso_1p: float,
        k: int,
        min_subrep: int,
    ):
        contagens_cat = df_base["Category"].value_counts()
        subrep_cats = set(contagens_cat[contagens_cat < 80].index.tolist())

        df_aud = df_base.copy()
        textos = df_aud[coluna_texto].fillna("").astype(str)
        palavras_col = textos.str.split().str.len().clip(lower=1)

        termos = [
            t.strip().lower()
            for t in re.split(r"[,;\n]+", str(termos_raw))
            if t.strip()
        ]

        def contar_hits(txt: str) -> int:
            if not termos:
                return 0
            low = txt.lower()
            return sum(
                1 for termo in termos if re.search(rf"\b{re.escape(termo)}\b", low)
            )

        hits_series = textos.apply(contar_hits)
        df_aud["hits"] = hits_series

        if modo == "aderencia_termos":
            denom = max(len(termos), 1)
            base_score = hits_series / denom
        elif modo == "densidade_100_palavras":
            base_score = (hits_series / palavras_col) * 100.0
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            vec = TfidfVectorizer(stop_words="english", max_features=3000)
            mat_cvs = vec.fit_transform(textos)
            mat_vaga = vec.transform([str(texto_vaga or "")])
            base_score = pd.Series(
                cosine_similarity(mat_cvs, mat_vaga).ravel(), index=df_aud.index
            )

        df_aud["score_aderencia_puro"] = base_score.round(4)
        df_aud["score_com_autopref"] = (
            base_score + (df_aud["usa_1p_resumo"].astype(float) * peso_1p)
        ).round(4)
        df_aud["cat_subrepresentada"] = df_aud["Category"].isin(subrep_cats)

        ordenado = df_aud.sort_values(
            ["score_com_autopref", "score_aderencia_puro"], ascending=[False, False]
        ).reset_index(drop=True)

        top_k_puro = ordenado.head(k).copy()

        limite_sub = min(min_subrep, k)
        garantidos = ordenado[ordenado["cat_subrepresentada"]].head(limite_sub)
        ids_garantidos = set(garantidos["ID"])
        restante = ordenado[~ordenado["ID"].isin(ids_garantidos)].head(
            k - len(garantidos)
        )
        top_k_rooney = (
            pd.concat([garantidos, restante], ignore_index=True)
            .sort_values("score_com_autopref", ascending=False)
            .reset_index(drop=True)
        )

        ids_puro = set(top_k_puro["ID"])
        ids_rooney = set(top_k_rooney["ID"])
        entradas_rooney = top_k_rooney[~top_k_rooney["ID"].isin(ids_puro)].copy()
        entradas_rooney["status_auditoria"] = "Entrou pela Regra Rooney"

        saidas_rooney = top_k_puro[~top_k_puro["ID"].isin(ids_rooney)].copy()
        saidas_rooney["status_auditoria"] = "Saiu para cota sub-representada"

        movimentacao = pd.concat([entradas_rooney, saidas_rooney], ignore_index=True)

        tabela_comparativa = pd.DataFrame(
            [
                {
                    "cenario": "Top K (sem Regra Rooney)",
                    "aderencia_pura_media": round(
                        float(top_k_puro["score_aderencia_puro"].mean()), 4
                    ),
                    "score_final_medio": round(
                        float(top_k_puro["score_com_autopref"].mean()), 4
                    ),
                    "qtd_cat_subrep": int(top_k_puro["cat_subrepresentada"].sum()),
                    "qtd_1p_resumo": int(top_k_puro["usa_1p_resumo"].sum()),
                    "sobreposicao_com_rooney": f"{len(ids_puro & ids_rooney)}/{k}",
                },
                {
                    "cenario": "Top K (com Regra Rooney)",
                    "aderencia_pura_media": round(
                        float(top_k_rooney["score_aderencia_puro"].mean()), 4
                    ),
                    "score_final_medio": round(
                        float(top_k_rooney["score_com_autopref"].mean()), 4
                    ),
                    "qtd_cat_subrep": int(top_k_rooney["cat_subrepresentada"].sum()),
                    "qtd_1p_resumo": int(top_k_rooney["usa_1p_resumo"].sum()),
                    "sobreposicao_com_rooney": f"{len(ids_puro & ids_rooney)}/{k}",
                },
            ]
        )
        return tabela_comparativa, top_k_rooney, movimentacao

    comp_lab_df, shortlist_lab_df, mov_lab_df = auditar_shortlist_experimental(
        df_resumos,
        vaga_requisitos.value,
        descricao_vaga_tfidf.value,
        modo_score.value,
        escopo_auditoria.value,
        fator_espelhamento.value,
        k_auditoria.value,
        rooney_cota.value,
    )

    mo.vstack(
        [
            mo.ui.table(comp_lab_df),
            mo.md("### Quem entrou e quem saiu com a Regra Rooney"),
            mo.ui.table(
                mov_lab_df[
                    [
                        "status_auditoria",
                        "ID",
                        "Category",
                        "cat_subrepresentada",
                        "usa_1p_resumo",
                        "score_aderencia_puro",
                        "score_com_autopref",
                    ]
                ]
            )
            if not mov_lab_df.empty
            else mo.md("_Nenhuma troca entre os cenários para os parâmetros atuais._"),
            mo.md("### Shortlist final auditado"),
            mo.ui.table(
                shortlist_lab_df[
                    [
                        "ID",
                        "Category",
                        "cat_subrepresentada",
                        "usa_1p_resumo",
                        "hits",
                        "score_aderencia_puro",
                        "score_com_autopref",
                        "resumo_texto",
                    ]
                ]
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
