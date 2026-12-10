import json

import pytest

from fraude.cli import main
from fraude.relatorio import gerar_relatorio


@pytest.fixture(scope="session")
def relatorio(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("relatorio")
    destino = gerar_relatorio(pasta / "relatorio.md", pasta / "figuras")
    return destino, destino.read_text(encoding="utf-8")


def test_relatorio_tem_as_secoes(relatorio):
    _, texto = relatorio
    for secao in (
        "Resumo",
        "1. Origem dos dados",
        "2. Análise exploratória",
        "3. Preparação",
        "4. Modelo e seleção",
        "5. Avaliação",
        "6. Trade-off, custo e capacidade",
        "7. Interpretação",
        "8. Análise final",
        "9. Limitações",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_usa_a_base_oficial(relatorio):
    _, texto = relatorio
    assert "1a49732" in texto
    assert "13.000" in texto


def test_relatorio_explicita_o_trade_off(relatorio):
    _, texto = relatorio
    assert "sinalizar todas as transações" in texto
    assert "capacidade" in texto.lower()
    assert "lift" in texto.lower()


def test_relatorio_gera_oito_figuras(relatorio):
    destino, _ = relatorio
    pngs = {p.name for p in (destino.parent / "figuras").glob("*.png")}
    assert pngs == {
        "arvore.png",
        "balanceamento.png",
        "curvas.png",
        "distribuicoes.png",
        "importancia.png",
        "limiar_e_custo.png",
        "matriz_confusao.png",
        "taxas_por_grupo.png",
    }
    assert (destino.parent / "figuras" / "arvore.png").stat().st_size > 0


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md")
    assert not (tmp_path / "figuras").exists()


def test_cli_prever(capsys):
    codigo = main(
        [
            "prever",
            "--tipo",
            "Pix",
            "--valor",
            "4500",
            "--saldo",
            "800",
            "--hora",
            "3",
            "--dia",
            "0",
        ]
    )
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "probabilidade de fraude" in saida
    assert "limiar operacional" in saida
    assert "decisão" in saida


def test_cli_treinar_salva_modelo(tmp_path, capsys):
    codigo = main(["treinar", "--saida", str(tmp_path)])

    assert codigo == 0
    assert (tmp_path / "modelo.joblib").exists()
    assert (tmp_path / "model_card.json").exists()
    assert "model card" in capsys.readouterr().out

    card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
    assert card["limiar"] != card["limiar_por_custo"]
