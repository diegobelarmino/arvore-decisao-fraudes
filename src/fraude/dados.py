"""Dataset de transações do Banco SeguraMais.

O CSV do desafio está no zip da plataforma e não é público. Para o projeto ser
reprodutível, este módulo **gera** uma base com as mesmas colunas descritas no
enunciado, a partir de um processo documentado:

    P(fraude) = sigmoid(-5.2
                        + 3.0 · [valor/saldo > 0.7]
                        + 2.2 · [valor > 3000]
                        + 1.6 · [hora < 6]
                        + 1.0 · [tipo é Pix ou Saque]
                        + 1.0 · [saldo antes < 500])

A base gerada tem ~3% de fraude — desbalanceada, como no mundo real — e um sinal
aprendível, mas imperfeito: um modelo bom chega perto de 0,80 de AUC, não a 1,00.
Isso é intencional: um dataset separável perfeitamente não ensinaria nada sobre
trade-off entre sensibilidade e especificidade.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUNAS = [
    "Cliente",
    "Tipo de Transação",
    "Valor da Transação",
    "Valor Anterior à Transação",
    "Valor Após a Transação",
    "Horário da Transação",
    "Classe",
]

TIPOS = ("Pix", "Saque", "Débito", "Crédito")
ALVO = "Classe"

SEMENTE = 42

PESOS = (-5.2, 3.0, 2.2, 1.6, 1.0, 1.0)
CORTES = (0.7, 3000.0, 6, 500.0)


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def gerar(
    transacoes: int = 10_000,
    clientes: int = 800,
    semente: int = SEMENTE,
) -> pd.DataFrame:
    """Gera a base de transações com o processo descrito no módulo."""
    if transacoes < 100:
        raise ValueError("São necessárias pelo menos 100 transações.")
    if clientes < 1:
        raise ValueError("O número de clientes precisa ser positivo.")

    gerador = np.random.default_rng(semente)
    cliente = gerador.integers(1, clientes + 1, transacoes)
    tipo = gerador.choice(TIPOS, transacoes, p=[0.40, 0.15, 0.30, 0.15])
    valor = np.round(gerador.lognormal(mean=5.3, sigma=1.2, size=transacoes), 2)
    saldo_antes = np.round(gerador.uniform(50, 25_000, transacoes), 2)
    hora = gerador.integers(0, 24, transacoes)

    razao = valor / saldo_antes
    base_logito, peso_razao, peso_valor, peso_hora, peso_tipo, peso_saldo = PESOS
    corte_razao, corte_valor, corte_hora, corte_saldo = CORTES

    logito = (
        base_logito
        + peso_razao * (razao > corte_razao)
        + peso_valor * (valor > corte_valor)
        + peso_hora * (hora < corte_hora)
        + peso_tipo * np.isin(tipo, ["Pix", "Saque"])
        + peso_saldo * (saldo_antes < corte_saldo)
    )
    probabilidade = 1 / (1 + np.exp(-logito))
    classe = gerador.random(transacoes) < probabilidade

    return pd.DataFrame(
        {
            "Cliente": cliente,
            "Tipo de Transação": tipo,
            "Valor da Transação": valor,
            "Valor Anterior à Transação": saldo_antes,
            "Valor Após a Transação": np.round(saldo_antes - valor, 2),
            "Horário da Transação": hora,
            "Classe": classe.astype(int),
        }
    )


def carregar(caminho: str | Path) -> pd.DataFrame:
    """Lê o CSV, valida colunas e tipos e devolve a base."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    base.columns = [coluna.strip() for coluna in base.columns]
    faltando = [coluna for coluna in COLUNAS if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")

    base = base[COLUNAS]
    validar(base)
    return base.reset_index(drop=True)


def validar(base: pd.DataFrame) -> None:
    """Falha cedo se houver nulo, alvo inválido, valor negativo ou tipo desconhecido."""
    if base.isna().any().any():
        raise ErroDeDados("A base tem valores nulos.")
    if not set(base[ALVO].unique()) <= {0, 1}:
        raise ErroDeDados("A coluna Classe só pode ter 0 ou 1.")
    if (base["Valor da Transação"] <= 0).any():
        raise ErroDeDados("Valor da transação precisa ser positivo.")
    if not set(base["Tipo de Transação"].unique()) <= set(TIPOS):
        raise ErroDeDados("Tipo de transação desconhecido.")
    horas = base["Horário da Transação"]
    if horas.min() < 0 or horas.max() > 23:
        raise ErroDeDados("Horário da transação precisa estar entre 0 e 23.")
    if len(base) < 100:
        raise ErroDeDados("Base pequena demais para treinar e avaliar.")


def salvar(base: pd.DataFrame, caminho: str | Path) -> Path:
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(destino, index=False)
    return destino


def taxa_de_fraude(base: pd.DataFrame) -> float:
    return float(base[ALVO].mean())
