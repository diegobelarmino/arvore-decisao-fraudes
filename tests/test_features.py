import pytest

from fraude.features import (
    COLUNAS_ENTRADA,
    construir_preprocessador,
    derivar,
    matriz,
    nomes_das_features,
)


class TestDerivar:
    def test_cria_as_quatro_features(self, base):
        derivada = derivar(base)

        assert {
            "razao_valor_saldo",
            "saldo_negativo",
            "hora_madrugada",
            "fim_de_semana",
        } <= set(derivada.columns)

    def test_razao_valor_saldo(self, base):
        derivada = derivar(base)
        esperado = base["Valor da Transação"] / base["Valor Anterior à Transação"]

        assert derivada["razao_valor_saldo"].equals(esperado)

    def test_saldo_negativo(self, base):
        derivada = derivar(base)

        assert (
            derivada["saldo_negativo"] == (derivada["Valor Após a Transação"] < 0).astype(int)
        ).all()

    def test_hora_madrugada(self, base):
        derivada = derivar(base)

        assert derivada.loc[derivada["hora"] < 6, "hora_madrugada"].eq(1).all()

    def test_fim_de_semana(self, base):
        derivada = derivar(base)

        assert derivada.loc[derivada["dia_da_semana"] >= 5, "fim_de_semana"].eq(1).all()

    def test_nao_altera_original(self, base):
        derivar(base)

        assert "razao_valor_saldo" not in base.columns


class TestMatriz:
    def test_x_e_y(self, base):
        X, y = matriz(base)

        assert len(X) == len(y) == len(base)
        assert "razao_valor_saldo" in X.columns
        assert "Tipo de Transação" in X.columns
        assert y.name == "Classe"

    def test_colunas_de_entrada(self, base):
        X, _ = matriz(base)

        assert list(X.columns) == COLUNAS_ENTRADA + [
            "razao_valor_saldo",
            "saldo_negativo",
            "hora_madrugada",
            "fim_de_semana",
        ]


class TestPreprocessador:
    def test_one_hot_com_referencia(self, base):
        pre = construir_preprocessador()
        X, _ = matriz(base)
        pre.fit(X)
        nomes = nomes_das_features(pre)

        assert sum(nome.startswith("cat__") for nome in nomes) == 3
        assert any("num__razao_valor_saldo" in nome for nome in nomes)

    def test_tipo_desconhecido_nao_quebra(self, base):
        pre = construir_preprocessador()
        X, _ = matriz(base)
        pre.fit(X)
        amostra = X.head(1).copy()
        amostra.loc[amostra.index[0], "Tipo de Transação"] = "Boleto"

        with pytest.warns(UserWarning):
            resultado = pre.transform(amostra)

        assert resultado.shape[0] == 1
