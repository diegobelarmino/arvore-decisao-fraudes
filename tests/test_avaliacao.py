import numpy as np
import pytest

from fraude.avaliacao import (
    custo,
    limiar_por_capacidade,
    matriz,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)


@pytest.fixture
def previsoes():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    prob = np.array([0.05, 0.20, 0.40, 0.45, 0.55, 0.70, 0.85, 0.95])
    return y, prob


class TestMetricas:
    def test_valores_conhecidos(self, previsoes):
        y, prob = previsoes
        resultado = metricas(y, prob, limiar=0.5)

        assert resultado["tp"] == 4
        assert resultado["fn"] == 0
        assert resultado["tn"] == 4
        assert resultado["fp"] == 0
        assert resultado["sensibilidade"] == 1.0
        assert resultado["especificidade"] == 1.0

    def test_limiar_alto_reduz_sensibilidade(self, previsoes):
        y, prob = previsoes
        resultado = metricas(y, prob, limiar=0.9)

        assert resultado["tp"] == 1
        assert resultado["fn"] == 3
        assert resultado["sensibilidade"] == 0.25

    def test_precisao(self):
        y = np.array([1, 1, 0, 0])
        prob = np.array([0.9, 0.6, 0.7, 0.2])
        resultado = metricas(y, prob)

        assert resultado["tp"] == 2
        assert resultado["fp"] == 1
        assert resultado["precisao"] == pytest.approx(2 / 3)

    def test_metricas_de_ordenacao(self, previsoes):
        y, prob = previsoes
        resultado = metricas(y, prob)

        assert resultado["roc_auc"] == 1.0
        assert resultado["pr_auc"] == 1.0

    def test_limiar_invalido(self, previsoes):
        y, prob = previsoes
        with pytest.raises(ValueError):
            metricas(y, prob, limiar=1.5)

    def test_tamanhos_diferentes(self):
        with pytest.raises(ValueError):
            metricas([0, 1], [0.5])


class TestCusto:
    def test_custo_conhecido(self, previsoes):
        y, prob = previsoes
        resultado = custo(y, prob, limiar=0.9, custo_fn=1000, custo_fp=15)

        assert resultado["falsos_negativos"] == 3
        assert resultado["falsos_positivos"] == 0
        assert resultado["custo_total"] == 3000

    def test_custo_por_transacao(self, previsoes):
        y, prob = previsoes
        resultado = custo(y, prob, custo_fn=100, custo_fp=10)

        assert resultado["custo_por_transacao"] == pytest.approx(resultado["custo_total"] / 8)


class TestLimiar:
    def test_tabela_tem_linhas_e_colunas(self, previsoes):
        y, prob = previsoes
        tabela = tabela_limiares(y, prob, limiares=[0.2, 0.5, 0.8])

        assert len(tabela) == 3
        assert {"limiar", "sensibilidade", "especificidade", "precisao", "custo_total"} <= set(
            tabela.columns
        )

    def test_limiar_invalido(self, previsoes):
        y, prob = previsoes
        with pytest.raises(ValueError):
            tabela_limiares(y, prob, limiares=[1.2])

    def test_melhor_limiar_minimiza_custo(self, previsoes):
        y, prob = previsoes
        resultado = melhor_limiar_por_custo(y, prob, custo_fn=1000, custo_fp=15)

        tabela = tabela_limiares(y, prob, custo_fn=1000, custo_fp=15)
        assert resultado["custo_total"] == pytest.approx(tabela["custo_total"].min())

    def test_custo_alto_de_falso_negativo_baixa_o_limiar(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 500)
        prob = np.clip(y * 0.5 + rng.random(500), 0, 1)

        barato = melhor_limiar_por_custo(y, prob, custo_fn=100, custo_fp=100)
        caro = melhor_limiar_por_custo(y, prob, custo_fn=5000, custo_fp=10)

        assert caro["limiar"] <= barato["limiar"]


def test_matriz_de_confusao(previsoes):
    y, prob = previsoes
    valores = matriz(y, prob, limiar=0.5)

    assert valores.shape == (2, 2)
    assert valores[1, 1] == 4


class TestCapacidade:
    def test_respeita_o_teto_de_alertas(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400)
        prob = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.2, 400), 0, 1)

        resultado = limiar_por_capacidade(y, prob, capacidade=0.25)

        assert resultado["taxa_alertas"] <= 0.25
        assert resultado["lift"] >= 1.0
        assert resultado["sensibilidade"] > 0

    def test_capacidade_invalida(self):
        with pytest.raises(ValueError):
            limiar_por_capacidade([0, 1], [0.2, 0.8], capacidade=1.5)

    def test_sem_corte_viavel(self):
        y = [0, 0, 0, 1]
        prob = [0.1, 0.2, 0.9, 0.95]

        resultado = limiar_por_capacidade(y, prob, capacidade=0.01)

        assert resultado["sensibilidade"] == 0.0
        assert np.isnan(resultado["lift"])
