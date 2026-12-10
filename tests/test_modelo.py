import pandas as pd
import pytest

from fraude.modelo import (
    Resultado,
    buscar_hiperparametros,
    criar_arvore,
    dividir,
    importancia_das_features,
    podar,
    treinar_final,
)


class TestDivisao:
    def test_estratificada(self, base):
        treino, teste = dividir(base, fracao_teste=0.3)

        assert len(treino) + len(teste) == len(base)
        assert abs(treino["Classe"].mean() - teste["Classe"].mean()) < 0.01

    def test_reprodutivel(self, base):
        a, _ = dividir(base, semente=7)
        b, _ = dividir(base, semente=7)

        assert a.index.tolist() == b.index.tolist()

    def test_fracao_invalida(self, base):
        with pytest.raises(ValueError):
            dividir(base, fracao_teste=2)


class TestArvore:
    def test_pipeline_com_arvore(self):
        modelo = criar_arvore(profundidade=3, folhas=25)
        arvore = modelo.named_steps["modelo"]

        assert arvore.max_depth == 3
        assert arvore.min_samples_leaf == 25
        assert arvore.class_weight == "balanced"

    def test_ajusta_e_preve(self, base):
        from fraude.features import matriz

        treino, _ = dividir(base)
        modelo = criar_arvore(profundidade=3, folhas=25)
        X_treino, y_treino = matriz(treino)
        modelo.fit(X_treino, y_treino)
        probabilidade = modelo.predict_proba(X_treino.head(10))[:, 1]

        assert len(probabilidade) == 10
        assert ((probabilidade >= 0) & (probabilidade <= 1)).all()


class TestBusca:
    def test_grade_pequena(self, base):
        busca = buscar_hiperparametros(base, profundidades=(2, 3), folhas=(25, 50))

        assert busca.melhor_profundidade in (2, 3)
        assert busca.melhor_folhas in (25, 50)
        assert 0.5 < busca.melhor_roc_auc < 1.0
        assert len(busca.tabela) == 4


class TestPoda:
    def test_devolve_alpha_valido(self, base):
        resultado = podar(base, profundidades=3, folhas=50)

        assert resultado["alpha"] >= 0
        assert resultado["alphas_testados"] > 1
        assert 0.5 < resultado["roc_auc_cv"] < 1.0


class TestTreinoFinal:
    def test_metricas_consistentes(self, base):
        _, resultado = treinar_final(base, profundidade=3, folhas=50)

        assert isinstance(resultado, Resultado)
        assert 0.5 < resultado.roc_auc < 1.0
        assert 0 < resultado.limiar < 1
        assert 0 <= resultado.sensibilidade <= 1
        assert 0 <= resultado.especificidade <= 1
        assert resultado.tp + resultado.fn > 0

    def test_matriz_fecha_com_o_teste(self, base):
        _, resultado = treinar_final(base, profundidade=3, folhas=50)
        _, teste = dividir(base)
        total = resultado.tp + resultado.fp + resultado.tn + resultado.fn

        assert total == len(teste)

    def test_importancia_soma_um(self, base):
        modelo, _ = treinar_final(base, profundidade=3, folhas=50)
        importancias = importancia_das_features(modelo)

        assert importancias.sum() == pytest.approx(1.0)
        assert len(importancias) > 0

    def test_importancia_ordenada(self, base):
        modelo, _ = treinar_final(base, profundidade=3, folhas=50)
        importancias = importancia_das_features(modelo)

        assert importancias.is_monotonic_decreasing
        assert isinstance(importancias, pd.Series)
