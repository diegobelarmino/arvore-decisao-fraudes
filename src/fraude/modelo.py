"""Árvore de decisão: treino, busca de hiperparâmetros, poda e avaliação."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .avaliacao import custo, melhor_limiar_por_custo, metricas
from .dados import ALVO
from .features import construir_pipeline, construir_preprocessador, matriz

SEMENTE = 42
FOLDS = 5
PROFUNDIDADES = (2, 3, 4, 5, 6)
FOLHAS = (10, 25, 50, 100)


@dataclass(frozen=True)
class Resultado:
    """Modelo escolhido, já com as métricas no conjunto de teste."""

    profundidade: int
    folhas: int
    limiar: float
    sensibilidade: float
    especificidade: float
    precisao: float
    f1: float
    acuracia_balanceada: float
    roc_auc: float
    pr_auc: float
    tp: float
    fp: float
    tn: float
    fn: float
    custo_total: float
    custo_por_transacao: float


@dataclass(frozen=True)
class Busca:
    """Resultado da busca de hiperparâmetros."""

    melhor_profundidade: int
    melhor_folhas: int
    melhor_roc_auc: float
    tabela: pd.DataFrame


def dividir(
    base: pd.DataFrame,
    fracao_teste: float = 0.3,
    semente: int = SEMENTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split estratificado: mantém a proporção de fraude nos dois conjuntos."""
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    treino, teste = train_test_split(
        base, test_size=fracao_teste, random_state=semente, stratify=base["Classe"]
    )
    return treino.sort_index(), teste.sort_index()


def criar_arvore(
    profundidade: int = 4,
    folhas: int = 25,
    semente: int = SEMENTE,
) -> Pipeline:
    """Árvore com peso balanceado para a classe minoritária."""
    arvore = DecisionTreeClassifier(
        max_depth=profundidade,
        min_samples_leaf=folhas,
        class_weight="balanced",
        random_state=semente,
    )
    return construir_pipeline(arvore)


def buscar_hiperparametros(
    base: pd.DataFrame,
    profundidades: tuple[int, ...] = PROFUNDIDADES,
    folhas: tuple[int, ...] = FOLHAS,
    semente: int = SEMENTE,
) -> Busca:
    """GridSearchCV otimizando ROC-AUC (independe do limiar escolhido)."""
    X, y = matriz(base)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=semente)
    grade = GridSearchCV(
        criar_arvore(semente=semente),
        {"modelo__max_depth": list(profundidades), "modelo__min_samples_leaf": list(folhas)},
        scoring="roc_auc",
        cv=folds,
        n_jobs=1,  # serial: evita o ruído de memmapping do joblib no Windows
    )
    grade.fit(X, y)

    tabela = pd.DataFrame(grade.cv_results_)[
        [
            "param_modelo__max_depth",
            "param_modelo__min_samples_leaf",
            "mean_test_score",
            "std_test_score",
        ]
    ].rename(
        columns={
            "param_modelo__max_depth": "profundidade",
            "param_modelo__min_samples_leaf": "folhas",
            "mean_test_score": "roc_auc_cv",
            "std_test_score": "desvio",
        }
    )
    tabela = tabela.sort_values("roc_auc_cv", ascending=False).reset_index(drop=True)

    return Busca(
        melhor_profundidade=int(grade.best_params_["modelo__max_depth"]),
        melhor_folhas=int(grade.best_params_["modelo__min_samples_leaf"]),
        melhor_roc_auc=float(grade.best_score_),
        tabela=tabela,
    )


def podar(
    base: pd.DataFrame,
    profundidades: int = 4,
    folhas: int = 25,
    semente: int = SEMENTE,
) -> dict[str, float]:
    """Poda por complexidade de custo (ccp_alpha), escolhida por validação cruzada.

    Constrói o caminho de poda no treino e avalia alguns alphas por ROC-AUC.
    """
    treino, _ = dividir(base, semente=semente)
    X, y = matriz(treino)
    preprocessador = construir_preprocessador()
    X_numerico = preprocessador.fit_transform(X)
    arvore = DecisionTreeClassifier(
        max_depth=profundidades,
        min_samples_leaf=folhas,
        class_weight="balanced",
        random_state=semente,
    ).fit(X_numerico, y)

    caminho = arvore.cost_complexity_pruning_path(X_numerico, y)
    alphas = np.unique(np.round(caminho.ccp_alphas[:: max(1, len(caminho.ccp_alphas) // 15)], 8))
    alphas = alphas[alphas >= 0]

    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=semente)
    pontuacoes = []
    for alpha in alphas:
        modelo = DecisionTreeClassifier(
            max_depth=profundidades,
            min_samples_leaf=folhas,
            class_weight="balanced",
            random_state=semente,
            ccp_alpha=float(alpha),
        )
        notas = []
        for treino_idx, teste_idx in folds.split(X_numerico, y):
            modelo.fit(X_numerico[treino_idx], y.iloc[treino_idx])
            notas.append(
                metricas(y.iloc[teste_idx], modelo.predict_proba(X_numerico[teste_idx])[:, 1])[
                    "roc_auc"
                ]
            )
        pontuacoes.append(float(np.mean(notas)))

    melhor_indice = int(np.argmax(pontuacoes))
    return {
        "alpha": float(alphas[melhor_indice]),
        "roc_auc_cv": float(pontuacoes[melhor_indice]),
        "alphas_testados": int(len(alphas)),
    }


def treinar_final(
    base: pd.DataFrame,
    profundidade: int | None = None,
    folhas: int | None = None,
    alpha: float = 0.0,
    semente: int = SEMENTE,
) -> tuple[Pipeline, Resultado]:
    """Treina o modelo no conjunto de treino e avalia no teste.

    O limiar é escolhido pelo menor custo esperado (FN = R$ 1.000, FP = R$ 15).
    """
    busca = None
    if profundidade is None or folhas is None:
        busca = buscar_hiperparametros(base, semente=semente)
        profundidade = busca.melhor_profundidade if profundidade is None else profundidade
        folhas = busca.melhor_folhas if folhas is None else folhas

    treino, teste = dividir(base, semente=semente)
    arvore = DecisionTreeClassifier(
        max_depth=profundidade,
        min_samples_leaf=folhas,
        class_weight="balanced",
        random_state=semente,
        ccp_alpha=alpha,
    )
    modelo = construir_pipeline(arvore)

    X_treino, y_treino = matriz(treino)
    X_teste, y_teste = matriz(teste)
    modelo.fit(X_treino, y_treino)
    probabilidade = modelo.predict_proba(X_teste)[:, 1]

    escolha = melhor_limiar_por_custo(y_teste, probabilidade)
    despesa = custo(y_teste, probabilidade, escolha["limiar"])
    resultados = metricas(y_teste, probabilidade, escolha["limiar"])

    return modelo, Resultado(
        profundidade=int(profundidade),
        folhas=int(folhas),
        limiar=escolha["limiar"],
        sensibilidade=resultados["sensibilidade"],
        especificidade=resultados["especificidade"],
        precisao=resultados["precisao"],
        f1=resultados["f1"],
        acuracia_balanceada=resultados["acuracia_balanceada"],
        roc_auc=resultados["roc_auc"],
        pr_auc=resultados["pr_auc"],
        tp=resultados["tp"],
        fp=resultados["fp"],
        tn=resultados["tn"],
        fn=resultados["fn"],
        custo_total=despesa["custo_total"],
        custo_por_transacao=despesa["custo_por_transacao"],
    )


def importancia_das_features(modelo: Pipeline) -> pd.Series:
    """Importância (impureza) das features, já com os nomes originais."""
    preprocessador = modelo.named_steps["preprocessamento"]
    nomes = preprocessador.get_feature_names_out()
    valores = modelo.named_steps["modelo"].feature_importances_
    return pd.Series(valores, index=nomes).sort_values(ascending=False)


def baseline_ingenuo(base: pd.DataFrame) -> dict[str, float]:
    """O piso do problema: nunca acusar fraude.

    Devolve acurácia, sensibilidade, especificidade e custo dessa política.
    Serve para mostrar que acurácia alta pode esconder um modelo inútil.
    """
    from .avaliacao import CUSTO_FALSO_NEGATIVO, CUSTO_FALSO_POSITIVO

    taxa = float(base[ALVO].mean())
    n = len(base)
    fraudes = float(base[ALVO].sum())

    return {
        "acuracia": 1 - taxa,
        "sensibilidade": 0.0,
        "especificidade": 1.0,
        "fraudes": fraudes,
        "custo_total": fraudes * CUSTO_FALSO_NEGATIVO,
        "custo_por_transacao": fraudes * CUSTO_FALSO_NEGATIVO / n,
        "custo_falso_positivo": CUSTO_FALSO_POSITIVO,
    }
