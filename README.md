# Classificação de fraudes com árvore de decisão

[![CI](https://github.com/diegobelarmino/arvore-decisao-fraudes/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/arvore-decisao-fraudes/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Banco SeguraMais: árvore de decisão para identificar transações fraudulentas,
avaliada por **sensibilidade** e **especificidade**, com limiar escolhido por custo,
análise de capacidade de revisão e uma conclusão honesta sobre o resultado.

Desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-arvore-de-decisao).
Dataset oficial do repositório
[`rocketseat-education/Desenvolvimento-de-IA`](https://github.com/rocketseat-education/Desenvolvimento-de-IA/commit/1a497329cfc9b1afa4a4ccce737360c8547ea0a4).

## Resultado

| Métrica | Valor |
| --- | --- |
| Transações | 13.000 (9.100 treino / 3.900 teste), 2022–2025 |
| Taxa de fraude | 11,00% |
| Árvore | profundidade 2, mínimo de 50 por folha, 4 folhas |
| ROC-AUC (validação cruzada) | 0,602 |
| ROC-AUC (teste) | **0,614** |
| PR-AUC (teste) | 0,151 |
| Acurácia (limiar 0,5) | 71,1% — **menor** que nunca acusar (89,0%) |
| Acurácia (limiar operacional) | 79,7% — ainda menor que 89,0% |

## O achado que muda a leitura

O sinal é fraco: a árvore fica apenas 0,11 acima do acaso. Julgado por acurácia, o modelo é
**pior** que não fazer nada — e essa é a métrica que a resolução de referência usa
para concluir (72% de acurácia, 41% de recall).

Mas acurácia ignora o custo assimétrico dos erros. Com **R$ 1.000 por fraude não
detectada** e **R$ 15 por alarme falso**:

| Política | Custo no teste |
| --- | --- |
| Nunca acusar | R$ 429.000 |
| **Sinalizar tudo** (custo mínimo) | **R$ 52.065** |
| Modelo no limiar 0,5 | R$ 234.590 |

O ótimo de custo é sinalizar **todas** as transações — e para isso o modelo é
dispensável. Esse é o resultado desconfortável que o dataset permite.

## Onde o modelo realmente agrega

Bancos não revisam 100% das transações: existe um time. Com **capacidade de 20%**:

| Capacidade | Alertas | Sensibilidade | Especificidade | Lift |
| --- | --- | --- | --- | --- |
| 10% | sem corte viável | — | — | — |
| **20%** | 15,1% | 26,3% | 86,3% | **1,74×** |
| 30% | 28,6% | 48,5% | 73,9% | 1,70× |

Com 20% de capacidade, o modelo captura 26% das fraudes — 1,74× o esperado por
sorteio. É pouco em termos absolutos, mas é a diferença entre uma fila aleatória e
uma fila priorizada.

Com 10% não há corte viável: a árvore tem 4 folhas e não oferece granularidade
suficiente. Menos folhas, menos pontos de corte — um ensemble daria mais opções.

## Por que o modelo é limitado

As features são poucas e estáticas: valor, saldo, horário e tipo. `Cliente` tem
quase um registro por cliente (12.998 únicos em 13.000), então não há histórico.
Fraude real aparece em padrões — dispositivo, IP, localização, frequência,
sequência — que essas colunas não capturam. Nenhum ajuste de hiperparâmetro
resolve falta de informação.

O sinal mais visível é o horário: taxa de fraude de ~17% na madrugada contra ~8%
no horário comercial. A árvore aprendeu praticamente só isso: `hora` concentra
96,7% da importância; o saldo anterior responde pelos 3,3% restantes, e valor,
razão valor/saldo, tipo e dia da semana ficam em zero.

## O que a resolução de referência faz e este projeto acrescenta

| Item | Referência | Este projeto |
| --- | --- | --- |
| Modelo | árvore com `GridSearchCV` otimizando F1 | idem em espírito, otimizando ROC-AUC (independe do limiar) |
| Métricas | acurácia, precision/recall, F1 | + especificidade, ROC-AUC, PR-AUC |
| Limiar | 0,5 fixo | **por custo** e por **capacidade de revisão** |
| Custo | não calculado | comparado com "não fazer nada" |
| Features de tempo | apenas hora | hora, dia da semana e fim de semana |
| Poda | não | `ccp_alpha` testado por validação cruzada |
| Interpretação | matriz de confusão | importância + regras + árvore visualizada |
| Análise final | descritiva | crítica, com o trade-off quantificado |

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"

fraude resumo
fraude relatorio
fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3 --dia 0
fraude treinar
```

## Notebook

`notebooks/desafio.ipynb` — 16 células, execução passo a passo. A CI executa o
notebook inteiro a cada push.

## Estrutura

```text
src/fraude/
  dados.py        normalização (nomes, tipos, timestamp → hora/dia) e validação
  perfil.py       balanceamento, distribuições, taxa por tipo/hora/dia
  features.py     derivadas + pré-processamento
  avaliacao.py    sensibilidade, especificidade, custo, limiar por custo/capacidade
  modelo.py       grid search, poda, treino, importância, baseline
  graficos.py     8 figuras
  relatorio.py    reports/relatorio.md (com a análise final)
  persistencia.py modelo.joblib + model_card.json
  cli.py          fraude resumo | relatorio | prever | treinar
tests/            57 testes
notebooks/        desafio.ipynb executado
```

## Decisões de método

- **Sensibilidade, especificidade e custo** — nunca acurácia como métrica principal.
- **Otimização por ROC-AUC** na busca: a escolha do limiar é decisão separada.
- **Limiar por custo e por capacidade**: o primeiro mostra que sinalizar tudo é
  ótimo sob os custos dados; o segundo mostra o valor real de triagem.
- **Peso balanceado** na classe minoritária.
- **Poda testada** com `ccp_alpha` por validação cruzada.

## Limitações

- Sinal fraco: nenhum modelo simples passa de ~0,62 de AUC com essas features.
- `Cliente` não carrega histórico (quase um registro por cliente).
- Custos (R$ 1.000 e R$ 15) são hipóteses; o limiar depende deles.
- Árvore com 4 folhas limita a operação em capacidades muito baixas.
- Um único split no teste final; a seleção usou validação cruzada.

## Licença

MIT
