"""Persistência do modelo e do model card."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .modelo import Resultado


def salvar_modelo(
    modelo: Pipeline,
    resultado: Resultado,
    pasta: str | Path,
    limiar_operacional: float | None = None,
) -> tuple[Path, Path]:
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.joblib"
    caminho_card = destino / "model_card.json"
    joblib.dump(modelo, caminho_modelo)

    limiar = resultado.limiar
    if limiar_operacional is not None and limiar_operacional == limiar_operacional:
        limiar = limiar_operacional

    card = {
        "profundidade": resultado.profundidade,
        "folhas_por_no": resultado.folhas,
        "limiar": limiar,
        "limiar_por_custo": resultado.limiar,
        "sensibilidade": resultado.sensibilidade,
        "especificidade": resultado.especificidade,
        "precisao": resultado.precisao,
        "roc_auc": resultado.roc_auc,
        "pr_auc": resultado.pr_auc,
        "custo_total": resultado.custo_total,
        "custo_por_transacao": resultado.custo_por_transacao,
        "aviso": (
            "Modelo treinado na base oficial do desafio (13.000 transações, 11% de fraude). "
            "O limiar salvo é o operacional (20% de capacidade); o limiar de custo mínimo "
            "sinaliza tudo e serve apenas de referência. Use revisão humana antes de "
            "bloquear clientes."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path) -> tuple[Pipeline, dict]:
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.joblib"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(f"Modelo ou model card ausente em {origem}")

    modelo = joblib.load(caminho_modelo)
    if not isinstance(modelo, Pipeline):
        raise TypeError("O arquivo não contém um Pipeline.")
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
