import pandas as pd
import pytest

from fraude.dados import ErroDeDados, carregar, gerar, salvar, taxa_de_fraude, validar


class TestGerar:
    def test_colunas_e_tamanho(self):
        base = gerar(transacoes=500, semente=1)

        assert list(base.columns) == [
            "Cliente",
            "Tipo de Transação",
            "Valor da Transação",
            "Valor Anterior à Transação",
            "Valor Após a Transação",
            "Horário da Transação",
            "Classe",
        ]
        assert len(base) == 500

    def test_reprodutivel(self):
        a = gerar(transacoes=500, semente=7)
        b = gerar(transacoes=500, semente=7)

        pd.testing.assert_frame_equal(a, b)

    def test_desbalanceada(self):
        base = gerar(transacoes=2000, semente=42)

        assert 0.01 < taxa_de_fraude(base) < 0.06

    def test_saldo_apos_e_saldo_menos_valor(self):
        base = gerar(transacoes=200, semente=3)

        esperado = (base["Valor Anterior à Transação"] - base["Valor da Transação"]).round(2)
        assert (base["Valor Após a Transação"] == esperado).all()

    def test_parametros_invalidos(self):
        with pytest.raises(ValueError):
            gerar(transacoes=10)
        with pytest.raises(ValueError):
            gerar(clientes=0)


class TestCarregar:
    def test_le_o_csv(self, base):
        assert len(base) == 10_000
        assert not base.isna().any().any()

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"Cliente": [1], "Classe": [0]}).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_salvar_e_reler(self, tmp_path):
        base = gerar(transacoes=200, semente=5)
        caminho = salvar(base, tmp_path / "base.csv")

        assert carregar(caminho).shape == base.shape


class TestValidar:
    def test_classe_invalida(self, base):
        copia = base.copy()
        copia.loc[0, "Classe"] = 2

        with pytest.raises(ErroDeDados, match="0 ou 1"):
            validar(copia)

    def test_valor_negativo(self, base):
        copia = base.copy()
        copia.loc[0, "Valor da Transação"] = -10

        with pytest.raises(ErroDeDados, match="positivo"):
            validar(copia)

    def test_tipo_desconhecido(self, base):
        copia = base.copy()
        copia.loc[0, "Tipo de Transação"] = "Boleto"

        with pytest.raises(ErroDeDados, match="desconhecido"):
            validar(copia)

    def test_hora_invalida(self, base):
        copia = base.copy()
        copia.loc[0, "Horário da Transação"] = 24

        with pytest.raises(ErroDeDados, match="0 e 23"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(50))
