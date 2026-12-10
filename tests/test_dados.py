import pandas as pd
import pytest

from fraude.dados import ErroDeDados, carregar, periodo, taxa_de_fraude, validar


class TestCarregar:
    def test_normaliza_colunas_e_deriva_tempo(self, base):
        assert list(base.columns) == [
            "Cliente",
            "Tipo de Transação",
            "Valor da Transação",
            "Valor Anterior à Transação",
            "Valor Após a Transação",
            "hora",
            "dia_da_semana",
            "ano",
            "Classe",
        ]
        assert len(base) == 13_000

    def test_tipos_normalizados(self, base):
        assert set(base["Tipo de Transação"]) == {"Pix", "Saque", "Débito", "Crédito"}

    def test_taxa_de_fraude(self, base):
        assert taxa_de_fraude(base) == pytest.approx(0.11, abs=0.01)

    def test_periodo(self, base):
        assert periodo(base) == (2022, 2025)

    def test_hora_e_dia_validos(self, base):
        assert base["hora"].between(0, 23).all()
        assert base["dia_da_semana"].between(0, 6).all()

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"Cliente": ["a"], "Classe": [0]}).to_csv(caminho, index=False)

        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)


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
        copia.loc[0, "hora"] = 24

        with pytest.raises(ErroDeDados, match="0 e 23"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(50))
