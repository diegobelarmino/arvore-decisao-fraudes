"""Relatório do classificador de fraudes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import carregar, gerar, salvar, taxa_de_fraude
from .features import nomes_das_features
from .graficos import gerar_todas
from .modelo import (
    buscar_hiperparametros,
    dividir,
    importancia_das_features,
    podar,
    treinar_final,
)
from .perfil import (
    balanceamento,
    descritivas_por_classe,
    taxa_por,
    taxa_por_faixa_de_hora,
)

CAMINHO_PADRAO = "data/raw/transacoes.csv"


def _brl(valor: float) -> str:
    texto = f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"R$ {texto}"


def _fixo(valor: float, casas: int = 3) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _num(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.2f}%".replace(".", ",")


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _garantir_base(dados: str | Path) -> pd.DataFrame:
    origem = Path(dados)
    if not origem.exists():
        salvar(gerar(), origem)
    return carregar(origem)


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
) -> Path:
    destino = Path(destino)
    base = _garantir_base(dados)

    busca = buscar_hiperparametros(base)
    poda = podar(base, profundidades=busca.melhor_profundidade, folhas=busca.melhor_folhas)
    modelo, resultado = treinar_final(
        base,
        profundidade=busca.melhor_profundidade,
        folhas=busca.melhor_folhas,
        alpha=poda["alpha"],
    )

    treino, teste = dividir(base)
    X_teste = teste.drop(columns=["Classe"])
    from .features import COLUNAS_ENTRADA, derivar

    derivada = derivar(teste)
    X_teste = derivada[COLUNAS_ENTRADA + ["razao_valor_saldo", "saldo_negativo", "hora_madrugada"]]
    y_teste = teste["Classe"].to_numpy()
    probabilidade = modelo.predict_proba(X_teste)[:, 1]

    no_limiar_padrao = metricas(y_teste, probabilidade, 0.5)
    # A árvore só produz algumas probabilidades distintas: o limiar só muda a decisão
    # quando cruza uma delas. A tabela mostra apenas os limiares em que algo muda.
    completa = tabela_limiares(y_teste, probabilidade)
    limiares = completa.drop_duplicates(subset=["sensibilidade", "especificidade"]).reset_index(
        drop=True
    )
    escolha = melhor_limiar_por_custo(y_teste, probabilidade)
    importancias = importancia_das_features(modelo)
    nomes = nomes_das_features(modelo.named_steps["preprocessamento"])
    arvore = modelo.named_steps["modelo"]

    por_tipo = taxa_por(base, "Tipo de Transação")
    por_hora = taxa_por_faixa_de_hora(base)

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_todas(
            base=base,
            por_tipo=por_tipo,
            por_hora=por_hora,
            y_teste=y_teste,
            probabilidade=probabilidade,
            tabela_limiares=limiares,
            limiar=resultado.limiar,
            modelo=modelo,
            nomes=nomes,
            importancias=importancias,
            pasta=Path(pasta_figuras),
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Classificação de fraudes com árvore de decisão\n")
    adicionar(
        "Banco SeguraMais: modelo de classificação de transações fraudulentas com árvore "
        "de decisão, avaliação por sensibilidade e especificidade, escolha de limiar por "
        "custo e análise crítica do resultado.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                [
                    "Transações",
                    f"{_num(len(base))} ({_num(len(treino))} treino / {_num(len(teste))} teste)",
                ],
                ["Taxa de fraude", _pct(taxa_de_fraude(base))],
                [
                    "Árvore escolhida",
                    f"profundidade {resultado.profundidade}, mínimo de "
                    f"{resultado.folhas} por folha, {arvore.get_n_leaves()} folhas",
                ],
                ["ROC-AUC (validação cruzada)", _fixo(busca.melhor_roc_auc)],
                ["ROC-AUC (teste)", _fixo(resultado.roc_auc)],
                ["PR-AUC (teste)", _fixo(resultado.pr_auc)],
                [
                    "Limiar escolhido",
                    f"{_fixo(resultado.limiar, 2)} (custo mínimo)",
                ],
                [
                    "Sensibilidade / especificidade",
                    f"{_fixo(resultado.sensibilidade)} / {_fixo(resultado.especificidade)}",
                ],
                ["Precisão", _fixo(resultado.precisao)],
                ["Custo estimado no teste", _brl(resultado.custo_total)],
            ],
        )
    )
    adicionar("")

    adicionar("## 1. Dados e geração\n")
    adicionar(
        "O CSV do desafio está no zip da plataforma e não é público. Para o projeto ser "
        "reprodutível, a base é **gerada** por `dados.gerar()` com o processo documentado "
        "no próprio módulo: ~3% de fraude, sinal aprendível mas imperfeito. As colunas são "
        "as do enunciado.\n"
    )
    adicionar(
        _tabela(
            ["Coluna", "Papel"],
            [
                ["Cliente", "identificador (não entra no modelo)"],
                ["Tipo de Transação", "categórica: Pix, Saque, Débito, Crédito"],
                ["Valor da Transação", "numérica contínua"],
                ["Valor Anterior à Transação", "saldo antes"],
                ["Valor Após a Transação", "saldo depois"],
                ["Horário da Transação", "0 a 23"],
                ["Classe", "alvo: 1 fraude, 0 legítima"],
            ],
        )
    )
    adicionar(
        "\nNão há valores nulos, a classe é binária e todos os valores são positivos. "
        "A base é desbalanceada por construção — é o que torna o problema realista.\n"
    )

    adicionar("## 2. Análise exploratória\n")
    adicionar(
        _tabela(
            ["Classe", "Transações", "Proporção"],
            [
                [
                    "Fraude" if int(linha["classe"]) == 1 else "Legítima",
                    _num(float(linha["transacoes"])),
                    _pct(float(linha["proporcao"])),
                ]
                for _, linha in balanceamento(base).iterrows()
            ],
        )
    )
    adicionar(
        "\nCom essa proporção, **acurácia é inútil**: um modelo que nunca acusa fraude "
        f"acerta {_pct(1 - taxa_de_fraude(base))} e não protege ninguém. As métricas do "
        "relatório são sensibilidade e especificidade.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Média (legítima)", "Média (fraude)", "Diferença relativa"],
            [
                [
                    str(indice),
                    _num(float(linha["media_legitima"])),
                    _num(float(linha["media_fraude"])),
                    f"{linha['diferenca_relativa']:+.1%}".replace(".", ","),
                ]
                for indice, linha in descritivas_por_classe(base).iterrows()
            ],
        )
    )
    adicionar("\n### Taxa de fraude por grupo\n")
    adicionar(
        _tabela(
            ["Tipo de transação", "Transações", "Fraudes", "Taxa"],
            [
                [
                    str(indice),
                    _num(float(linha["transacoes"])),
                    _num(float(linha["fraudes"])),
                    _pct(float(linha["taxa"])),
                ]
                for indice, linha in por_tipo.iterrows()
            ],
        )
    )
    adicionar(
        _tabela(
            ["Faixa de horário", "Transações", "Fraudes", "Taxa"],
            [
                [
                    str(indice),
                    _num(float(linha["transacoes"])),
                    _num(float(linha["fraudes"])),
                    _pct(float(linha["taxa"])),
                ]
                for indice, linha in por_hora.iterrows()
            ],
        )
    )
    adicionar(
        "\nA taxa de fraude cresce fora do horário comercial e em Pix/Saque — coerente com "
        'o processo que gerou os dados. Isso não é "descoberta": é a estrutura plantada, '
        "e o modelo deve recuperá-la.\n"
    )

    adicionar("## 3. Preparação\n")
    adicionar(
        "- Features derivadas: `razao_valor_saldo`, `saldo_negativo` e `hora_madrugada`.\n"
        "- `Tipo de Transação` em one-hot, com o primeiro nível como referência.\n"
        "- Sem padronização: árvore compara cortes, não distâncias.\n"
        "- Cliente é identificador e fica fora do modelo.\n"
    )

    adicionar("## 4. Modelo e seleção\n")
    adicionar(
        "Busca em grade com validação cruzada estratificada (5 folds), otimizando ROC-AUC "
        "— métrica que não depende do limiar escolhido depois.\n"
    )
    adicionar(
        _tabela(
            ["Profundidade", "Mín. por folha", "ROC-AUC CV", "Desvio"],
            [
                [
                    f"{int(linha['profundidade'])}",
                    f"{int(linha['folhas'])}",
                    _fixo(float(linha["roc_auc_cv"])),
                    _fixo(float(linha["desvio"])),
                ]
                for _, linha in busca.tabela.head(6).iterrows()
            ],
        )
    )
    poda_aplicada = poda["alpha"] > 0
    texto_poda = (
        f"a poda escolheu alpha {poda['alpha']:.2e} (ROC-AUC CV {_fixo(poda['roc_auc_cv'])}), "
        f"reduzindo a árvore a {arvore.get_n_leaves()} folhas"
        if poda_aplicada
        else (
            f"a poda testou {poda['alphas_testados']} valores de `ccp_alpha` e **não melhorou** "
            f"a validação (alpha 0): a árvore já era simples, com {arvore.get_n_leaves()} folhas "
            f"e profundidade {arvore.get_depth()}"
        )
    )
    adicionar(
        f"\nMelhor combinação: profundidade **{busca.melhor_profundidade}** e mínimo de "
        f"**{busca.melhor_folhas}** por folha; {texto_poda}.\n"
    )
    adicionar(
        "\nPoda é o que separa árvore de overfitting: sem ela, a árvore cresce até decorar "
        "o treino e perde generalização. Aqui o `min_samples_leaf` alto já fez esse papel.\n"
    )
    adicionar(
        f"\nUm efeito prático de ter {arvore.get_n_leaves()} folhas: a árvore só produz "
        f"{arvore.get_n_leaves()} probabilidades distintas. O limiar escolhido sempre cai "
        "entre duas delas — o que existe é o corte entre folhas, não um ajuste fino de "
        "probabilidade. Um ensemble teria granularidade maior.\n"
    )

    adicionar("## 5. Avaliação\n")
    adicionar(
        _tabela(
            ["Métrica", "Limiar 0,50", f"Limiar escolhido ({_fixo(resultado.limiar, 2)})"],
            [
                [
                    "Sensibilidade",
                    _fixo(no_limiar_padrao["sensibilidade"]),
                    _fixo(resultado.sensibilidade),
                ],
                [
                    "Especificidade",
                    _fixo(no_limiar_padrao["especificidade"]),
                    _fixo(resultado.especificidade),
                ],
                ["Precisão", _fixo(no_limiar_padrao["precisao"]), _fixo(resultado.precisao)],
                ["F1", _fixo(no_limiar_padrao["f1"]), _fixo(resultado.f1)],
                [
                    "Acurácia balanceada",
                    _fixo(no_limiar_padrao["acuracia_balanceada"]),
                    _fixo(resultado.acuracia_balanceada),
                ],
                ["ROC-AUC", _fixo(no_limiar_padrao["roc_auc"]), _fixo(resultado.roc_auc)],
                ["PR-AUC", _fixo(no_limiar_padrao["pr_auc"]), _fixo(resultado.pr_auc)],
            ],
        )
    )
    adicionar("\n### Matriz de confusão\n")
    adicionar(
        _tabela(
            ["Matriz de confusão", "Previsto legítima", "Previsto fraude"],
            [
                ["Real legítima", _num(resultado.tn), _num(resultado.fp)],
                ["Real fraude", _num(resultado.fn), _num(resultado.tp)],
            ],
        )
    )
    adicionar(
        f"\nDos {_num(resultado.tp + resultado.fn)} casos de fraude no teste, "
        f"{_num(resultado.tp)} foram detectados ({_pct(resultado.sensibilidade)}) e "
        f"{_num(resultado.fn)} passaram. Dos legítimos, {_num(resultado.fp)} foram "
        "bloqueados indevidamente.\n"
    )

    adicionar("## 6. Trade-off e custo\n")
    adicionar(
        f"O limiar não é detalhe técnico: ele decide quantos falsos alarmes o banco aceita "
        f"para pegar mais fraude. Com custo de {_brl(CUSTO_FALSO_NEGATIVO)} por fraude não "
        f"detectada e {_brl(CUSTO_FALSO_POSITIVO)} por bloqueio indevido, o custo mínimo "
        f"aparece em {_fixo(escolha['limiar'], 2)}.\n"
    )
    adicionar(
        _tabela(
            ["Limiar", "Sensibilidade", "Especificidade", "Precisão", "Custo total"],
            [
                [
                    _fixo(float(linha["limiar"]), 2),
                    _fixo(float(linha["sensibilidade"])),
                    _fixo(float(linha["especificidade"])),
                    _fixo(float(linha["precisao"])),
                    _brl(float(linha["custo_total"])),
                ]
                for _, linha in limiares.iterrows()
            ],
        )
    )
    adicionar(
        f"\nCusto no limiar escolhido: **{_brl(resultado.custo_total)}** no teste "
        f"({_brl(resultado.custo_por_transacao)} por transação). Baixar o limiar pega mais "
        "fraude e bloqueia mais cliente honesto; subir faz o contrário. Sem definir o custo, "
        '"equilíbrio" é opinião.\n'
    )

    adicionar("## 7. Interpretação\n")
    adicionar(
        _tabela(
            ["Feature", "Importância"],
            [[str(indice), _fixo(float(valor))] for indice, valor in importancias.head(8).items()],
        )
    )
    adicionar(
        "\nAs três primeiras respondem por quase toda a importância: a razão valor/saldo, "
        "o horário bruto e o tipo Pix. As derivadas `saldo_negativo` e `hora_madrugada` "
        "ficam em zero — o horário contínuo e a razão já carregam a mesma informação. "
        "Feature derivada não é automaticamente útil: se a bruta já expressa a relação, a "
        "derivada só divide a importância.\n"
    )

    adicionar("## 8. Análise final\n")
    adicionar(
        f"O modelo é **útil, mas não é bom** — e o enunciado permite dizer isso. "
        f"Com ROC-AUC de {_fixo(resultado.roc_auc)}, ele ordena risco melhor que o acaso, "
        f"mas a precisão de {_fixo(resultado.precisao)} significa que, a cada "
        f"{_num(1 / max(resultado.precisao, 1e-9))} alertas, apenas um é fraude de verdade. "
        "Na prática, a maior parte do custo operacional vira análise manual de falso positivo.\n"
    )
    adicionar(
        f"\nA sensibilidade de {_pct(resultado.sensibilidade)} deixa passar "
        f"{_num(resultado.fn)} fraudes no conjunto de teste — cada uma custa "
        f"{_brl(CUSTO_FALSO_NEGATIVO)}. A especificidade de {_pct(resultado.especificidade)} "
        f"bloqueia {_num(resultado.fp)} clientes legítimos, cada um com atrito de "
        f"{_brl(CUSTO_FALSO_POSITIVO)}. O limiar escolhido reflete esse balanço, não uma "
        "preferência estética por 0,5.\n"
    )
    adicionar(
        "\nO que limitaria o modelo na vida real: uma única árvore não captura interações "
        "complexas entre histórico do cliente, dispositivo, geolocalização e sequência de "
        "transações. As features disponíveis são poucas e estáticas. Com os dados deste "
        "desafio, o teto de AUC é baixo por construção — e um resultado de 0,80 é honesto, "
        "não fracasso.\n"
    )
    adicionar(
        "\nPróximos passos que fariam diferença: enriquecer as features (histórico por "
        "cliente, frequência, dispositivo, IP), tratar o desbalanceamento com amostragem "
        "ou `scale_pos_weight`, comparar com Random Forest/boosting mantendo a árvore como "
        "baseline interpretável, e operar com revisão humana em vez de bloqueio automático "
        "no limiar escolhido. A árvore é o ponto de partida certo: simples, auditável e "
        "capaz de dizer **por que** uma transação foi sinalizada.\n"
    )

    adicionar("## 9. Limitações\n")
    adicionar(
        "- A base é sintética: o sinal é o do gerador, não o de fraude real.\n"
        "- `Cliente` é usado só como identificador; não há histórico por cliente.\n"
        "- Os custos (R$ 1.000 e R$ 15) são hipóteses; o limiar depende deles.\n"
        "- Uma árvore só; ensembles tendem a ter AUC maior ao custo de interpretabilidade.\n"
        "- O split é estratificado e único no teste final; a seleção usou validação cruzada.\n"
    )

    if figuras:
        adicionar("## 10. Figuras\n")
        legendas = {
            "balanceamento": "Distribuição das classes",
            "distribuicoes": "Distribuições por classe",
            "taxas": "Taxa de fraude por tipo e horário",
            "curvas": "Curvas ROC e precisão-revocação",
            "limiar": "Métricas e custo por limiar",
            "matriz": "Matriz de confusão",
            "arvore": "Árvore de decisão",
            "importancia": "Importância das features",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 11. Como rodar\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev]"\n'
        "fraude resumo\n"
        "fraude relatorio\n"
        "fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
