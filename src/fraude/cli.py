"""Linha de comando do classificador de fraudes."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .avaliacao import limiar_por_capacidade
from .dados import carregar
from .features import COLUNAS_ENTRADA, derivar
from .modelo import buscar_hiperparametros, dividir, treinar_final
from .persistencia import salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio

COLS_DERIVADAS = ["razao_valor_saldo", "saldo_negativo", "hora_madrugada", "fim_de_semana"]


def _carregar(caminho: str) -> pd.DataFrame:
    return carregar(Path(caminho))


def _limiar_operacional(base: pd.DataFrame, modelo, resultado) -> float:
    """Limiar que respeita 20% de capacidade de revisão (ou o de custo, se não houver)."""
    _, teste = dividir(base)
    derivada = derivar(teste)
    X_teste = derivada[COLUNAS_ENTRADA + COLS_DERIVADAS]
    probabilidade = modelo.predict_proba(X_teste)[:, 1]
    operacional = limiar_por_capacidade(teste["Classe"].to_numpy(), probabilidade, 0.20)
    limiar = float(operacional["limiar"])
    return resultado.limiar if math.isnan(limiar) else limiar


def _comando_resumo(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    busca = buscar_hiperparametros(base)
    modelo, resultado = treinar_final(
        base, profundidade=busca.melhor_profundidade, folhas=busca.melhor_folhas
    )
    limiar = _limiar_operacional(base, modelo, resultado)

    print(f"transações:        {len(base):,}".replace(",", "."))
    print(f"taxa de fraude:    {base['Classe'].mean():.2%}")
    print(f"árvore:            profundidade {resultado.profundidade}, {resultado.folhas} por folha")
    print(f"ROC-AUC (teste):   {resultado.roc_auc:.3f}")
    print(f"limiar operacional (20% de capacidade): {limiar:.2f}")
    print(f"limiar de custo mínimo (referência):    {resultado.limiar:.2f}")
    print(
        f"custo no limiar de custo: R$ {resultado.custo_total:,.2f}".replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(
        args.saida,
        None if args.sem_figuras else args.figuras,
        dados=args.dados,
    )
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    # Modelo rápido para consulta interativa; o relatório usa a busca completa.
    modelo, resultado = treinar_final(base, profundidade=4, folhas=50)

    linha = pd.DataFrame(
        [
            {
                "Valor da Transação": args.valor,
                "Valor Anterior à Transação": args.saldo,
                "Valor Após a Transação": args.saldo - args.valor,
                "hora": args.hora,
                "dia_da_semana": args.dia,
                "Tipo de Transação": args.tipo,
            }
        ]
    )
    completa = derivar(linha)
    X = completa[COLUNAS_ENTRADA + COLS_DERIVADAS]
    probabilidade = float(modelo.predict_proba(X)[0, 1])
    limiar = _limiar_operacional(base, modelo, resultado)
    decidido = "FRAUDE" if probabilidade >= limiar else "legítima"

    print(
        f"transação: {args.tipo} de R$ {args.valor:,.2f} com saldo "
        f"R$ {args.saldo:,.2f} às {args.hora}h (dia {args.dia})"
    )
    print(f"probabilidade de fraude: {probabilidade:.3f}")
    print(f"limiar operacional:      {limiar:.2f} (20% de capacidade de revisão)")
    print(f"limiar de custo mínimo:  {resultado.limiar:.2f} (referência; sinaliza tudo)")
    print(f"decisão:                 {decidido}")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = _carregar(args.dados)
    busca = buscar_hiperparametros(base)
    modelo, resultado = treinar_final(
        base, profundidade=busca.melhor_profundidade, folhas=busca.melhor_folhas
    )
    limiar = _limiar_operacional(base, modelo, resultado)
    caminho_modelo, caminho_card = salvar_modelo(
        modelo, resultado, args.saida, limiar_operacional=limiar
    )
    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(f"ROC-AUC:         {resultado.roc_auc:.3f}")
    print(f"limiar salvo:    {limiar:.2f} (20% de capacidade)")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraude",
        description="Classificação de fraudes com árvore de decisão.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Números principais no terminal.")
    resumo.add_argument("--dados", default=CAMINHO_PADRAO)
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    prever = sub.add_parser("prever", help="Classifica uma transação.")
    prever.add_argument("--tipo", choices=["Pix", "Saque", "Débito", "Crédito"], required=True)
    prever.add_argument("--valor", type=float, required=True)
    prever.add_argument("--saldo", type=float, required=True)
    prever.add_argument("--hora", type=int, choices=range(0, 24), required=True)
    prever.add_argument("--dia", type=int, choices=range(0, 7), default=2, help="0=seg ... 6=dom")
    prever.add_argument("--dados", default=CAMINHO_PADRAO)
    prever.set_defaults(func=_comando_prever)

    treinar = sub.add_parser("treinar", help="Treina e salva o modelo + model card.")
    treinar.add_argument("--dados", default=CAMINHO_PADRAO)
    treinar.add_argument("--saida", default="models")
    treinar.set_defaults(func=_comando_treinar)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
