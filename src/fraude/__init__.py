"""Classificação de fraudes em transações bancárias com árvore de decisão."""

from .avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    custo,
    matriz,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import carregar, taxa_de_fraude, validar
from .features import construir_preprocessador, derivar
from .features import matriz as matriz_de_features
from .modelo import (
    Busca,
    Resultado,
    baseline_ingenuo,
    buscar_hiperparametros,
    criar_arvore,
    dividir,
    importancia_das_features,
    podar,
    treinar_final,
)
from .perfil import (
    balanceamento,
    correlacoes,
    descritivas_por_classe,
    taxa_por,
    taxa_por_dia,
    taxa_por_hora,
)
from .persistencia import carregar_modelo, salvar_modelo
from .relatorio import gerar_relatorio

__version__ = "0.1.0"

__all__ = [
    "CUSTO_FALSO_NEGATIVO",
    "CUSTO_FALSO_POSITIVO",
    "Busca",
    "Resultado",
    "balanceamento",
    "baseline_ingenuo",
    "buscar_hiperparametros",
    "carregar",
    "carregar_modelo",
    "construir_preprocessador",
    "correlacoes",
    "criar_arvore",
    "custo",
    "derivar",
    "descritivas_por_classe",
    "dividir",
    "gerar_relatorio",
    "importancia_das_features",
    "matriz",
    "matriz_de_features",
    "melhor_limiar_por_custo",
    "metricas",
    "podar",
    "salvar_modelo",
    "tabela_limiares",
    "taxa_de_fraude",
    "taxa_por",
    "taxa_por_dia",
    "taxa_por_hora",
    "treinar_final",
    "validar",
]
