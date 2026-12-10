"""Relatório do classificador de fraudes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .avaliacao import (
    CUSTO_FALSO_NEGATIVO,
    CUSTO_FALSO_POSITIVO,
    limiar_por_capacidade,
    melhor_limiar_por_custo,
    metricas,
    tabela_limiares,
)
from .dados import carregar, periodo, taxa_de_fraude
from .features import COLUNAS_ENTRADA, derivar, nomes_das_features
from .graficos import gerar_todas
from .modelo import (
    baseline_ingenuo,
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
    taxa_por_dia,
    taxa_por_hora,
)

CAMINHO_PADRAO = "data/raw/transacoes_fraude.csv"
COLS_DERIVADAS = ["razao_valor_saldo", "saldo_negativo", "hora_madrugada", "fim_de_semana"]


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


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
    dados: str | Path = CAMINHO_PADRAO,
) -> Path:
    destino = Path(destino)
    base = carregar(dados)
    anos = periodo(base)

    busca = buscar_hiperparametros(base)
    poda = podar(base, profundidades=busca.melhor_profundidade, folhas=busca.melhor_folhas)
    modelo, resultado = treinar_final(
        base,
        profundidade=busca.melhor_profundidade,
        folhas=busca.melhor_folhas,
        alpha=poda["alpha"],
    )

    treino, teste = dividir(base)
    derivada = derivar(teste)
    X_teste = derivada[COLUNAS_ENTRADA + COLS_DERIVADAS]
    y_teste = teste["Classe"].to_numpy()
    probabilidade = modelo.predict_proba(X_teste)[:, 1]

    no_padrao = metricas(y_teste, probabilidade, 0.5)
    completa = tabela_limiares(y_teste, probabilidade)
    limiares = completa.drop_duplicates(subset=["sensibilidade", "especificidade"]).reset_index(
        drop=True
    )
    escolha = melhor_limiar_por_custo(y_teste, probabilidade)
    operacional = limiar_por_capacidade(y_teste, probabilidade, 0.20)
    capacidade = {
        0.10: limiar_por_capacidade(y_teste, probabilidade, 0.10),
        0.20: operacional,
        0.30: limiar_por_capacidade(y_teste, probabilidade, 0.30),
    }
    piso = baseline_ingenuo(teste)
    importancias = importancia_das_features(modelo)
    nomes = nomes_das_features(modelo.named_steps["preprocessamento"])
    arvore = modelo.named_steps["modelo"]

    por_tipo = taxa_por(base, "Tipo de Transação")
    por_hora = taxa_por_hora(base)
    por_dia = taxa_por_dia(base)

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_todas(
            base=base,
            por_tipo=por_tipo,
            por_hora=por_hora,
            por_dia=por_dia,
            y_teste=y_teste,
            probabilidade=probabilidade,
            tabela_limiares=limiares,
            limiar=operacional["limiar"],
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
        "de decisão, avaliado por sensibilidade e especificidade, com limiar escolhido por "
        "custo e comparação com a política de não fazer nada.\n"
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
                ["Limiar de custo mínimo (sem restrição)", _fixo(resultado.limiar, 2)],
                [
                    "Sensibilidade / especificidade (custo)",
                    f"{_fixo(resultado.sensibilidade)} / {_fixo(resultado.especificidade)}",
                ],
                [
                    "Operação com 20% de capacidade",
                    f"{_pct(operacional['taxa_alertas'])} de alertas, "
                    f"sensibilidade {_fixo(operacional['sensibilidade'])}",
                ],
                ["Lift sobre revisão aleatória", f"{_fixo(operacional['lift'], 2)}×"],
                ["Precisão (operacional)", _fixo(operacional["precisao"])],
                ["Custo do modelo no teste", _brl(resultado.custo_total)],
                ["Custo de não fazer nada", _brl(piso["custo_total"])],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado principal:** o sinal é fraco. A árvore fica em ROC-AUC "
        f"{_fixo(resultado.roc_auc)} — pouco acima do acaso — e, pelo custo, a política ótima "
        "seria sinalizar tudo, o que dispensa modelo. Onde ela agrega é na triagem: com 20% "
        f"de capacidade de revisão, captura {_pct(operacional['sensibilidade'])} das fraudes, "
        f"{_fixo(operacional['lift'], 2)}× o esperado por sorteio. O relatório mostra as duas "
        "conclusões, sem escolher a mais bonita.\n"
    )

    adicionar("## 1. Origem dos dados\n")
    adicionar(
        "Dataset oficial do desafio, publicado no repositório "
        "`rocketseat-education/Desenvolvimento-de-IA` (commit `1a49732`): "
        f"{_num(len(base))} transações"
        + (f", de {anos[0]} a {anos[1]}" if anos else "")
        + f", {_pct(taxa_de_fraude(base))} de fraude.\n"
    )
    adicionar(
        _tabela(
            ["Coluna", "Tratamento"],
            [
                ["Cliente", "identificador; ~1 transação por cliente, não entra no modelo"],
                ["Tipo de Transação", "normalizado (`PIX` → Pix) e em one-hot"],
                ["Valor da Transação", "numérica"],
                ["Valor Anterior à Transação", "saldo antes"],
                ["Valor Após a Transação", "saldo depois; base de `saldo_negativo`"],
                ["Horário da Transação", "timestamp → `hora` (0-23) e `dia_da_semana` (0-6)"],
                ["Classe", "alvo: 1 fraude, 0 legítima"],
            ],
        )
    )
    adicionar(
        "\nNão há valores nulos. O horário chegou como timestamp completo — sem converter, "
        "não daria para usar como feature. `Cliente` tem quase um registro por cliente, "
        "então não carrega histórico e fica fora do modelo.\n"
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
        "\nAqui acurácia é uma armadilha: prever sempre 'legítima' acerta "
        f"{_pct(piso['acuracia'])}. Qualquer modelo precisa ser julgado por sensibilidade "
        "e especificidade — e, no fim, por custo.\n"
    )
    adicionar(
        _tabela(
            ["Variável", "Média (legítima)", "Média (fraude)", "Diferença"],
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
    adicionar("\n### Taxa de fraude por tipo e horário\n")
    adicionar(
        _tabela(
            ["Tipo", "Transações", "Fraudes", "Taxa"],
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
            ["Dia", "Transações", "Fraudes", "Taxa"],
            [
                [
                    str(indice),
                    _num(float(linha["transacoes"])),
                    _num(float(linha["fraudes"])),
                    _pct(float(linha["taxa"])),
                ]
                for indice, linha in por_dia.iterrows()
            ],
        )
    )
    madrugada = por_hora.loc[por_hora.index < 6, "taxa"].mean()
    comercial = por_hora.loc[(por_hora.index >= 8) & (por_hora.index <= 18), "taxa"].mean()
    adicionar(
        f"\nA taxa de fraude na madrugada (0h–5h) é {_pct(madrugada)} contra {_pct(comercial)} "
        "no horário comercial — é o sinal mais visível do dataset. O tipo de transação "
        "praticamente não separa as classes, como a tabela mostra.\n"
    )

    adicionar("## 3. Preparação\n")
    adicionar(
        "- `hora` e `dia_da_semana` extraídos do timestamp.\n"
        "- Derivadas: `razao_valor_saldo`, `saldo_negativo`, `hora_madrugada`, `fim_de_semana`.\n"
        "- `Tipo de Transação` em one-hot, com o primeiro nível como referência.\n"
        "- Sem padronização: árvore compara cortes, não distâncias.\n"
    )

    adicionar("## 4. Modelo e seleção\n")
    adicionar(
        "Busca em grade com validação cruzada estratificada (5 folds), otimizando ROC-AUC — "
        "métrica que não depende do limiar escolhido depois.\n"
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
        f"a poda escolheu alpha {poda['alpha']:.2e} (ROC-AUC CV {_fixo(poda['roc_auc_cv'])})"
        if poda_aplicada
        else (
            f"a poda testou {poda['alphas_testados']} valores de `ccp_alpha` e não melhorou "
            f"a validação (alpha 0): a árvore já era contida"
        )
    )
    adicionar(
        f"\nMelhor combinação: profundidade **{busca.melhor_profundidade}** e mínimo de "
        f"**{busca.melhor_folhas}** por folha; {texto_poda}. A árvore final tem "
        f"{arvore.get_n_leaves()} folhas e profundidade {arvore.get_depth()}.\n"
    )

    adicionar("## 5. Avaliação\n")
    adicionar(
        _tabela(
            [
                "Métrica",
                "Limiar 0,50",
                f"Operacional (limiar {_fixo(operacional['limiar'], 2)})",
            ],
            [
                [
                    "Sensibilidade",
                    _fixo(no_padrao["sensibilidade"]),
                    _fixo(operacional["sensibilidade"]),
                ],
                [
                    "Especificidade",
                    _fixo(no_padrao["especificidade"]),
                    _fixo(operacional["especificidade"]),
                ],
                ["Precisão", _fixo(no_padrao["precisao"]), _fixo(operacional["precisao"])],
                ["F1", _fixo(no_padrao["f1"]), _fixo(operacional["f1"])],
                [
                    "Acurácia balanceada",
                    _fixo(no_padrao["acuracia_balanceada"]),
                    _fixo(operacional["acuracia_balanceada"]),
                ],
                ["ROC-AUC", _fixo(no_padrao["roc_auc"]), _fixo(operacional["roc_auc"])],
                ["PR-AUC", _fixo(no_padrao["pr_auc"]), _fixo(operacional["pr_auc"])],
            ],
        )
    )
    adicionar("\n### Matriz de confusão\n")
    adicionar(
        _tabela(
            ["Matriz de confusão", "Previsto legítima", "Previsto fraude"],
            [
                ["Real legítima", _num(operacional["tn"]), _num(operacional["fp"])],
                ["Real fraude", _num(operacional["fn"]), _num(operacional["tp"])],
            ],
        )
    )
    adicionar(
        f"\nDos {_num(operacional['tp'] + operacional['fn'])} casos de fraude no teste, "
        f"{_num(operacional['tp'])} foram detectados ({_pct(operacional['sensibilidade'])}) e "
        f"{_num(operacional['fn'])} passaram. Dos legítimos, {_num(operacional['fp'])} foram "
        "sinalizados indevidamente.\n"
    )

    adicionar("## 6. Trade-off, custo e capacidade\n")
    adicionar(
        f"Com {_brl(CUSTO_FALSO_NEGATIVO)} por fraude não detectada e "
        f"{_brl(CUSTO_FALSO_POSITIVO)} por bloqueio indevido, o custo mínimo aparece no "
        f"limiar {_fixo(escolha['limiar'], 2)}. A tabela mostra apenas os limiares em que a "
        "decisão muda — a árvore só produz algumas probabilidades distintas.\n"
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
    razao_custos = int(CUSTO_FALSO_NEGATIVO / CUSTO_FALSO_POSITIVO)
    adicionar(
        f"\n**Achado desconfortável:** como uma fraude perdida custa {razao_custos}× "
        "mais que um alarme falso, o custo mínimo é **sinalizar todas as transações** "
        f"(limiar {_fixo(escolha['limiar'], 2)}). O modelo não é necessário para essa "
        f"política: custa {_brl(resultado.custo_total)} contra "
        f"{_brl(piso['custo_total'])} de não fazer nada, mas quem sinaliza tudo também "
        "chega lá sem modelo.\n"
    )
    adicionar(
        "\nOnde o modelo agrega é na **priorização**: com um time que só consegue revisar "
        "uma fração das transações, ele ordena quem vai para a fila primeiro.\n"
    )
    adicionar(
        _tabela(
            [
                "Capacidade de revisão",
                "Alertas",
                "Limiar",
                "Sensibilidade",
                "Especificidade",
                "Lift",
            ],
            [
                [
                    f"{int(limite * 100)}% de capacidade",
                    _pct(capacidade[limite]["taxa_alertas"]),
                    (
                        _fixo(capacidade[limite]["limiar"], 2)
                        if not np.isnan(capacidade[limite]["limiar"])
                        else "sem corte"
                    ),
                    _fixo(capacidade[limite]["sensibilidade"]),
                    _fixo(capacidade[limite]["especificidade"]),
                    (
                        f"{_fixo(capacidade[limite]['lift'], 2)}×"
                        if not np.isnan(capacidade[limite]["lift"])
                        else "—"
                    ),
                ]
                for limite in (0.10, 0.20, 0.30)
            ],
        )
    )
    adicionar(
        f"\nCom 20% de capacidade, o modelo cobre {_pct(operacional['taxa_alertas'])} da base e "
        f"pega {_pct(operacional['sensibilidade'])} das fraudes — {_fixo(operacional['lift'], 2)}× "
        "o que se obteria escolhendo transações ao acaso. É pouco em termos absolutos, mas é "
        "a diferença entre uma fila aleatória e uma fila priorizada.\n"
    )
    adicionar(
        "\nCom 10% de capacidade não há corte viável: a árvore tem poucas folhas e não oferece "
        "granularidade suficiente para operar nesse limite. Menos folhas significa menos "
        "pontos de corte — e um ensemble daria opções melhores aqui.\n"
    )

    adicionar("## 7. Interpretação\n")
    adicionar(
        _tabela(
            ["Feature", "Importância"],
            [
                [str(indice).removeprefix("num__").removeprefix("cat__"), _fixo(float(valor))]
                for indice, valor in importancias.head(8).items()
            ],
        )
    )
    principal = str(importancias.index[0]).removeprefix("num__").removeprefix("cat__")
    adicionar(
        f"\nA árvore tem {arvore.get_n_leaves()} folhas: as regras são legíveis e auditáveis. "
        f"Uma única variável — `{principal}` — concentra {_pct(float(importancias.iloc[0]))} "
        "da importância; todo o resto quase não é usado. Isso explica o teto: a árvore "
        "aprendeu basicamente que madrugada é mais arriscada, e nada além. "
        "Interpretabilidade é a razão de usar árvore mesmo quando um ensemble teria AUC maior.\n"
    )

    adicionar("## 8. Análise final\n")
    acuracia_operacional = (operacional["tp"] + operacional["tn"]) / len(y_teste)
    adicionar(
        f"O resultado **não é bom**, e isso precisa ser dito sem rodeio. Com ROC-AUC de "
        f"{_fixo(resultado.roc_auc)}, o modelo está apenas {_fixo(resultado.roc_auc - 0.5)} "
        "acima do acaso: as features disponíveis quase não separam fraude de legítima. "
        f"A precisão de {_fixo(operacional['precisao'])} no ponto operacional significa que "
        "a maioria dos alertas é falso positivo — operacionalmente, isso vira fila de "
        "análise manual.\n"
    )
    adicionar(
        f"\nA acurácia simples no limiar operacional é {_pct(acuracia_operacional)} — abaixo "
        f"da do modelo que nunca acusa ({_pct(piso['acuracia'])}); a acurácia balanceada é "
        f"{_fixo(operacional['acuracia_balanceada'])}. Julgar por acurácia levaria à conclusão "
        "errada de que o modelo não serve para nada. O que ele entrega é **ordenação**: com "
        f"20% de capacidade, pega {_pct(operacional['sensibilidade'])} das fraudes, "
        f"{_fixo(operacional['lift'], 2)}× o esperado por sorteio.\n"
    )
    adicionar(
        "\nMas o achado mais desconfortável vem do custo: com fraude perdida valendo "
        f"{int(CUSTO_FALSO_NEGATIVO / CUSTO_FALSO_POSITIVO)}× um alarme falso, a política "
        "ótima é **sinalizar tudo** — e para isso o modelo é dispensável. Ou seja: com as "
        "features disponíveis, o modelo não justifica a automação da decisão. Ele justifica "
        "a triagem, desde que exista um time com capacidade limitada.\n"
    )
    adicionar(
        "\nO que limitaria o modelo na vida real: as features são poucas e estáticas — valor, "
        "saldo e horário. Não há histórico do cliente (quase um registro por cliente), "
        "dispositivo, IP, localização, frequência ou sequência de transações. Fraude real "
        "aparece em padrões que essas colunas não capturam. O teto de AUC aqui é baixo por "
        "construção, e nenhum ajuste de hiperparâmetro resolve falta de informação.\n"
    )
    adicionar(
        "\nPróximos passos com chance real de ganho: enriquecer os dados (histórico e "
        "comportamento por cliente), comparar com Random Forest e boosting mantendo a árvore "
        "como baseline interpretável, e operar em regime de revisão humana — o modelo "
        "prioriza casos para análise, não bloqueia automaticamente. A árvore é o ponto de "
        "partida certo: simples, auditável e capaz de explicar **por que** uma transação foi "
        "sinalizada.\n"
    )

    adicionar("## 9. Limitações\n")
    adicionar(
        "- O sinal do dataset é fraco; nenhum modelo simples vai muito além de 0,62 de AUC.\n"
        "- `Cliente` é praticamente um identificador único — não há histórico por cliente.\n"
        "- Os custos (R$ 1.000 e R$ 15) são hipóteses; o limiar e a decisão dependem deles.\n"
        "- A árvore tem poucas folhas e não permite operar com capacidade muito baixa (10%).\n"
        "- Uma árvore só; ensembles tendem a AUC maior ao custo de interpretabilidade.\n"
        "- Um único split no teste final; a seleção usou validação cruzada.\n"
    )

    if figuras:
        adicionar("## 10. Figuras\n")
        legendas = {
            "balanceamento": "Distribuição das classes",
            "distribuicoes": "Distribuições por classe",
            "taxas": "Taxa de fraude por tipo, hora e dia",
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
        "fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3 --dia 0\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
