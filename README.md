# Classificação de fraudes com árvore de decisão

[![CI](https://github.com/diegobelarmino/arvore-decisao-fraudes/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/arvore-decisao-fraudes/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Banco SeguraMais: modelo de árvore de decisão para identificar transações
fraudulentas, avaliado por **sensibilidade** (pegar fraude) e **especificidade**
(não bloquear cliente honesto), com limiar escolhido por custo e análise crítica
do resultado.

Desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-arvore-de-decisao).

> **Sobre os dados:** o CSV do desafio está no zip da plataforma e não é público.
> Para o projeto ser reprodutível, a base é **gerada** por `fraude.dados.gerar()`,
> com o processo documentado no módulo: 10.000 transações, ~3% de fraude, sinal
> aprendível mas imperfeito. As colunas são exatamente as do enunciado.

## Resultado

| Métrica | Valor |
| --- | --- |
| Transações | 10.000 (7.000 treino / 3.000 teste) |
| Taxa de fraude | 3,03% |
| Árvore | profundidade 3, mínimo de 100 por folha, 5 folhas |
| ROC-AUC (validação cruzada) | 0,799 |
| ROC-AUC (teste) | **0,762** |
| PR-AUC (teste) | 0,124 |
| Limiar escolhido (custo mínimo) | 0,30 |
| Sensibilidade / especificidade | **0,725 / 0,750** |
| Precisão | 0,083 |
| Custo estimado no teste | R$ 35.905 (R$ 11,97 por transação) |

## O que isso significa

O modelo **é útil, mas não é bom** — e o enunciado permite dizer isso.

- **Precisão de 8%**: a cada doze alertas, um é fraude de verdade. O custo
  operacional vira fila de análise manual.
- **Sensibilidade de 73%**: uma em cada quatro fraudes passa.
- **Especificidade de 75%**: um quarto dos clientes legítimos é bloqueado.

O limiar de 0,30 não é preferência: com custo de R$ 1.000 por fraude não detectada
e R$ 15 por bloqueio indevido, é o ponto de custo mínimo. Sem definir o custo,
"equilíbrio entre sensibilidade e especificidade" é opinião.

| Limiar | Sensibilidade | Especificidade | Precisão | Custo total |
| --- | --- | --- | --- | --- |
| 0,10 | 0,956 | 0,083 | 0,032 | R$ 44.005 |
| **0,30** | **0,725** | **0,750** | **0,083** | **R$ 35.905** |
| 0,55 | 0,495 | 0,886 | 0,120 | R$ 50.965 |
| 0,75 | 0,264 | 0,977 | 0,261 | R$ 68.020 |
| 0,95 | 0,000 | 1,000 | 0,000 | R$ 91.000 |

## Interpretabilidade

A árvore tem 5 folhas e usa, em ordem de importância:

| Feature | Importância |
| --- | --- |
| `razao_valor_saldo` | 0,537 |
| `Horário da Transação` | 0,408 |
| `Tipo = Pix` | 0,055 |
| `Valor da Transação` e demais | 0,000 |

`salso_negativo` e `hora_madrugada` ficam em zero: o horário contínuo e a razão já
carregam a mesma informação. Feature derivada não é automaticamente útil.

Com 5 folhas, a árvore só produz 5 probabilidades distintas — o limiar sempre cai
entre duas. Isso é uma limitação estrutural de árvore única; um ensemble teria
granularidade maior.

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

fraude resumo
fraude relatorio
fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3
fraude treinar
```

Se `data/raw/transacoes.csv` não existir, ele é gerado automaticamente.

## Notebook

`notebooks/desafio.ipynb` — 20 células, execução passo a passo. A CI executa o
notebook inteiro a cada push.

## Estrutura

```text
src/fraude/
  dados.py        gerador documentado + leitura e validação
  perfil.py       balanceamento, distribuições, taxas por grupo
  features.py     razões e indicadores + pré-processamento
  avaliacao.py    sensibilidade, especificidade, custo, limiar
  modelo.py       grid search, poda, treino, importância
  graficos.py     8 figuras
  relatorio.py    reports/relatorio.md (inclui a análise final exigida)
  persistencia.py modelo.joblib + model_card.json
  cli.py          fraude resumo | relatorio | prever | treinar
tests/            54 testes
notebooks/        desafio.ipynb executado
```

## Decisões de método

- **Sensibilidade e especificidade, não acurácia**: com 3% de fraude, acurácia de
  97% é o que um modelo inútil entrega.
- **Limiar por custo**: o ponto de corte é decisão de negócio, não padrão 0,5.
- **Peso balanceado** na classe minoritária.
- **Grid search com validação estratificada**, otimizando ROC-AUC (independe do limiar).
- **Poda testada** (`ccp_alpha` por validação cruzada): não melhorou, então alpha 0 —
  o `min_samples_leaf` alto já evitava overfitting.

## Limitações

- Base sintética: o sinal é o do gerador, não o de fraude real.
- `Cliente` é só identificador; não há histórico por cliente.
- Os custos (R$ 1.000 e R$ 15) são hipóteses — o limiar depende deles.
- Uma árvore só; ensembles tendem a AUC maior ao custo de interpretabilidade.
- Um único split no teste final; a seleção usou validação cruzada.

## Licença

MIT
