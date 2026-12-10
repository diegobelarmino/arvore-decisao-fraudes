# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
fraude resumo
fraude relatorio
fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3
pytest
ruff check .
```

## Regras

- **Nunca reportar acurácia como métrica principal.** Com 11% de fraude ela ainda
  engana: nunca acusar já acerta 89%.
- **O limiar é decisão de negócio.** Toda mudança de custo (FN/FP) muda o limiar;
  o relatório deve continuar usando custo, não 0,5 por hábito.
- **A base é a oficial do desafio** (`data/raw/transacoes_fraude.csv`, commit
  `1a49732`); não gerar dados sintéticos no fluxo principal.
- **Nenhum número à mão** no relatório: tudo vem de `src/fraude/`.
- A análise final exigida pelo enunciado vive na seção 8 do relatório.
- Sempre comparar custo do modelo com a política de não fazer nada.
- Reportar também o cenário com capacidade de revisão limitada (lift).
- Mudança de comportamento exige teste.

## Estrutura

```text
src/fraude/dados.py      leitura, normalização e validação
src/fraude/perfil.py     balanceamento e taxas
src/fraude/features.py   derivadas + preprocessamento
src/fraude/avaliacao.py  métricas, custo, limiar
src/fraude/modelo.py     grid search, poda, treino
src/fraude/graficos.py   figuras (Agg)
src/fraude/relatorio.py  Markdown
src/fraude/cli.py        argparse
```

## Armadilhas conhecidas

- `class_weight="balanced"` desloca as probabilidades para cima; o limiar ótimo
  costuma ficar abaixo de 0,5. Na base oficial, com FN valendo 66× FP, ele cai
  para 0,10 e a política ótima vira sinalizar tudo.
- Árvore com poucas folhas só produz poucas probabilidades — o limiar só muda a
  decisão quando cruza uma delas.
- GridSearchCV com `n_jobs=-1` no Windows gera ruído de memmapping do joblib;
  aqui usa-se `n_jobs=1`.
- O notebook é executado pela CI; mantenha-o executável e com saídas atualizadas.
