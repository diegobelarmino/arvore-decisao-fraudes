# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

### Alterado

- Base substituída pelo dataset oficial do desafio (13.000 transações, 11% de
  fraude), publicado no commit `1a49732` do repositório Desenvolvimento-de-IA.
- Colunas normalizadas (nomes sem acento, `PIX` → Pix) e horário convertido de
  timestamp para `hora`, `dia_da_semana` e `ano`.
- Features de tempo ampliadas: dia da semana e fim de semana.

### Adicionado

- `baseline_ingenuo`: política de nunca acusar, usada como piso de acurácia e custo.
- `limiar_por_capacidade`: melhor limiar sob teto de alertas, com lift sobre
  escolha aleatória.
- Seção de capacidade de revisão no relatório (10%, 20% e 30%).

## [0.1.0] - 2026-12-11

### Adicionado

- Gerador documentado da base sintética de transações (~3% de fraude) e leitura
  com validação de colunas, tipos e faixas.
- Análise exploratória com balanceamento, distribuições por classe e taxa de fraude
  por tipo e faixa horária.
- Features derivadas (`razao_valor_saldo`, `saldo_negativo`, `hora_madrugada`) e
  one-hot do tipo de transação.
- Árvore de decisão com peso balanceado, busca de hiperparâmetros por validação
  cruzada estratificada e poda por complexidade de custo.
- Avaliação com sensibilidade, especificidade, precisão, F1, acurácia balanceada,
  ROC-AUC, PR-AUC e matriz de confusão.
- Escolha de limiar por custo (FN R$ 1.000, FP R$ 15) e tabela de trade-off.
- Relatório em Markdown com análise final crítica e oito figuras geradas por código.
- CLI `fraude resumo | relatorio | prever | treinar` e persistência com model card.
- Notebook executável validado pela CI.
- 54 testes e CI em Python 3.10–3.13.

[Não lançado]: https://github.com/diegobelarmino/arvore-decisao-fraudes/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/arvore-decisao-fraudes/releases/tag/v0.1.0
