# Classificação de fraudes com árvore de decisão

Banco SeguraMais: modelo de classificação de transações fraudulentas com árvore de decisão, avaliado por sensibilidade e especificidade, com limiar escolhido por custo e comparação com a política de não fazer nada.

## Resumo

| Item | Resultado |
| --- | --- |
| Transações | 13.000 (9.100 treino / 3.900 teste) |
| Taxa de fraude | 11,00% |
| Árvore escolhida | profundidade 2, mínimo de 50 por folha, 4 folhas |
| ROC-AUC (validação cruzada) | 0,602 |
| ROC-AUC (teste) | 0,614 |
| PR-AUC (teste) | 0,151 |
| Limiar de custo mínimo (sem restrição) | 0,10 |
| Sensibilidade / especificidade (custo) | 1,000 / 0,000 |
| Operação com 20% de capacidade | 15,10% de alertas, sensibilidade 0,263 |
| Lift sobre revisão aleatória | 1,74× |
| Precisão (operacional) | 0,192 |
| Custo do modelo no teste | R$ 52.065,00 |
| Custo de não fazer nada | R$ 429.000,00 |

> **Achado principal:** o sinal é fraco. A árvore fica em ROC-AUC 0,614 — pouco acima do acaso — e, pelo custo, a política ótima seria sinalizar tudo, o que dispensa modelo. Onde ela agrega é na triagem: com 20% de capacidade de revisão, captura 26,34% das fraudes, 1,74× o esperado por sorteio. O relatório mostra as duas conclusões, sem escolher a mais bonita.

## 1. Origem dos dados

Dataset oficial do desafio, publicado no repositório `rocketseat-education/Desenvolvimento-de-IA` (commit `1a49732`): 13.000 transações, de 2022 a 2025, 11,00% de fraude.

| Coluna | Tratamento |
| --- | --- |
| Cliente | identificador; ~1 transação por cliente, não entra no modelo |
| Tipo de Transação | normalizado (`PIX` → Pix) e em one-hot |
| Valor da Transação | numérica |
| Valor Anterior à Transação | saldo antes |
| Valor Após a Transação | saldo depois; base de `saldo_negativo` |
| Horário da Transação | timestamp → `hora` (0-23) e `dia_da_semana` (0-6) |
| Classe | alvo: 1 fraude, 0 legítima |

Não há valores nulos. O horário chegou como timestamp completo — sem converter, não daria para usar como feature. `Cliente` tem quase um registro por cliente, então não carrega histórico e fica fora do modelo.

## 2. Análise exploratória

| Classe | Transações | Proporção |
| --- | --- | --- |
| Legítima | 11.570 | 89,00% |
| Fraude | 1.430 | 11,00% |

Aqui acurácia é uma armadilha: prever sempre 'legítima' acerta 89,00%. Qualquer modelo precisa ser julgado por sensibilidade e especificidade — e, no fim, por custo.

| Variável | Média (legítima) | Média (fraude) | Diferença |
| --- | --- | --- | --- |
| Valor da Transação | 2.506 | 2.558 | +2,1% |
| Valor Anterior à Transação | 7.548 | 7.539 | -0,1% |
| Valor Após a Transação | 5.042 | 4.980 | -1,2% |
| hora | 11 | 10 | -14,3% |
| dia_da_semana | 3 | 3 | -1,1% |

### Taxa de fraude por tipo e horário

| Tipo | Transações | Fraudes | Taxa |
| --- | --- | --- | --- |
| Pix | 3.274 | 396 | 12,10% |
| Débito | 3.290 | 373 | 11,34% |
| Saque | 3.244 | 344 | 10,60% |
| Crédito | 3.192 | 317 | 9,93% |
| Dia | Transações | Fraudes | Taxa |
| --- | --- | --- | --- |
| seg | 1.879 | 209 | 11,12% |
| ter | 1.854 | 215 | 11,60% |
| qua | 1.861 | 204 | 10,96% |
| qui | 1.854 | 203 | 10,95% |
| sex | 1.841 | 205 | 11,14% |
| sáb | 1.833 | 175 | 9,55% |
| dom | 1.878 | 219 | 11,66% |

A taxa de fraude na madrugada (0h–5h) é 16,98% contra 7,93% no horário comercial — é o sinal mais visível do dataset. O tipo de transação praticamente não separa as classes, como a tabela mostra.

## 3. Preparação

- `hora` e `dia_da_semana` extraídos do timestamp.
- Derivadas: `razao_valor_saldo`, `saldo_negativo`, `hora_madrugada`, `fim_de_semana`.
- `Tipo de Transação` em one-hot, com o primeiro nível como referência.
- Sem padronização: árvore compara cortes, não distâncias.

## 4. Modelo e seleção

Busca em grade com validação cruzada estratificada (5 folds), otimizando ROC-AUC — métrica que não depende do limiar escolhido depois.

| Profundidade | Mín. por folha | ROC-AUC CV | Desvio |
| --- | --- | --- | --- |
| 2 | 100 | 0,602 | 0,014 |
| 2 | 50 | 0,602 | 0,014 |
| 2 | 25 | 0,601 | 0,014 |
| 5 | 100 | 0,601 | 0,025 |
| 3 | 100 | 0,601 | 0,020 |
| 2 | 10 | 0,600 | 0,013 |

Melhor combinação: profundidade **2** e mínimo de **50** por folha; a poda testou 4 valores de `ccp_alpha` e não melhorou a validação (alpha 0): a árvore já era contida. A árvore final tem 4 folhas e profundidade 2.

## 5. Avaliação

| Métrica | Limiar 0,50 | Operacional (limiar 0,64) |
| --- | --- | --- |
| Sensibilidade | 0,485 | 0,263 |
| Especificidade | 0,739 | 0,863 |
| Precisão | 0,187 | 0,192 |
| F1 | 0,270 | 0,222 |
| Acurácia balanceada | 0,612 | 0,563 |
| ROC-AUC | 0,614 | 0,614 |
| PR-AUC | 0,151 | 0,151 |

### Matriz de confusão

| Matriz de confusão | Previsto legítima | Previsto fraude |
| --- | --- | --- |
| Real legítima | 2.995 | 476 |
| Real fraude | 316 | 113 |

Dos 429 casos de fraude no teste, 113 foram detectados (26,34%) e 316 passaram. Dos legítimos, 476 foram sinalizados indevidamente.

## 6. Trade-off, custo e capacidade

Com R$ 1.000,00 por fraude não detectada e R$ 15,00 por bloqueio indevido, o custo mínimo aparece no limiar 0,10. A tabela mostra apenas os limiares em que a decisão muda — a árvore só produz algumas probabilidades distintas.

| Limiar | Sensibilidade | Especificidade | Precisão | Custo total |
| --- | --- | --- | --- | --- |
| 0,10 | 1,000 | 0,000 | 0,110 | R$ 52.065,00 |
| 0,45 | 0,485 | 0,739 | 0,187 | R$ 234.590,00 |
| 0,65 | 0,189 | 0,908 | 0,203 | R$ 352.770,00 |
| 0,70 | 0,000 | 1,000 | 0,000 | R$ 429.000,00 |

**Achado desconfortável:** como uma fraude perdida custa 66× mais que um alarme falso, o custo mínimo é **sinalizar todas as transações** (limiar 0,10). O modelo não é necessário para essa política: custa R$ 52.065,00 contra R$ 429.000,00 de não fazer nada, mas quem sinaliza tudo também chega lá sem modelo.


Onde o modelo agrega é na **priorização**: com um time que só consegue revisar uma fração das transações, ele ordena quem vai para a fila primeiro.

| Capacidade de revisão | Alertas | Limiar | Sensibilidade | Especificidade | Lift |
| --- | --- | --- | --- | --- | --- |
| 10% de capacidade | 0,00% | sem corte | 0,000 | 1,000 | — |
| 20% de capacidade | 15,10% | 0,64 | 0,263 | 0,863 | 1,74× |
| 30% de capacidade | 28,56% | 0,42 | 0,485 | 0,739 | 1,70× |

Com 20% de capacidade, o modelo cobre 15,10% da base e pega 26,34% das fraudes — 1,74× o que se obteria escolhendo transações ao acaso. É pouco em termos absolutos, mas é a diferença entre uma fila aleatória e uma fila priorizada.


Com 10% de capacidade não há corte viável: a árvore tem poucas folhas e não oferece granularidade suficiente para operar nesse limite. Menos folhas significa menos pontos de corte — e um ensemble daria opções melhores aqui.

## 7. Interpretação

| Feature | Importância |
| --- | --- |
| hora | 0,967 |
| Valor Anterior à Transação | 0,033 |
| Valor da Transação | 0,000 |
| Valor Após a Transação | 0,000 |
| dia_da_semana | 0,000 |
| razao_valor_saldo | 0,000 |
| saldo_negativo | 0,000 |
| hora_madrugada | 0,000 |

A árvore tem 4 folhas: as regras são legíveis e auditáveis. Uma única variável — `hora` — concentra 96,66% da importância; todo o resto quase não é usado. Isso explica o teto: a árvore aprendeu basicamente que madrugada é mais arriscada, e nada além. Interpretabilidade é a razão de usar árvore mesmo quando um ensemble teria AUC maior.

## 8. Análise final

O resultado **não é bom**, e isso precisa ser dito sem rodeio. Com ROC-AUC de 0,614, o modelo está apenas 0,114 acima do acaso: as features disponíveis quase não separam fraude de legítima. A precisão de 0,192 no ponto operacional significa que a maioria dos alertas é falso positivo — operacionalmente, isso vira fila de análise manual.


A acurácia simples no limiar operacional é 79,69% — abaixo da do modelo que nunca acusa (89,00%); a acurácia balanceada é 0,563. Julgar por acurácia levaria à conclusão errada de que o modelo não serve para nada. O que ele entrega é **ordenação**: com 20% de capacidade, pega 26,34% das fraudes, 1,74× o esperado por sorteio.


Mas o achado mais desconfortável vem do custo: com fraude perdida valendo 66× um alarme falso, a política ótima é **sinalizar tudo** — e para isso o modelo é dispensável. Ou seja: com as features disponíveis, o modelo não justifica a automação da decisão. Ele justifica a triagem, desde que exista um time com capacidade limitada.


O que limitaria o modelo na vida real: as features são poucas e estáticas — valor, saldo e horário. Não há histórico do cliente (quase um registro por cliente), dispositivo, IP, localização, frequência ou sequência de transações. Fraude real aparece em padrões que essas colunas não capturam. O teto de AUC aqui é baixo por construção, e nenhum ajuste de hiperparâmetro resolve falta de informação.


Próximos passos com chance real de ganho: enriquecer os dados (histórico e comportamento por cliente), comparar com Random Forest e boosting mantendo a árvore como baseline interpretável, e operar em regime de revisão humana — o modelo prioriza casos para análise, não bloqueia automaticamente. A árvore é o ponto de partida certo: simples, auditável e capaz de explicar **por que** uma transação foi sinalizada.

## 9. Limitações

- O sinal do dataset é fraco; nenhum modelo simples vai muito além de 0,62 de AUC.
- `Cliente` é praticamente um identificador único — não há histórico por cliente.
- Os custos (R$ 1.000 e R$ 15) são hipóteses; o limiar e a decisão dependem deles.
- A árvore tem poucas folhas e não permite operar com capacidade muito baixa (10%).
- Uma árvore só; ensembles tendem a AUC maior ao custo de interpretabilidade.
- Um único split no teste final; a seleção usou validação cruzada.

## 10. Figuras

### Distribuição das classes

![Distribuição das classes](balanceamento.png)

### Distribuições por classe

![Distribuições por classe](distribuicoes.png)

### Taxa de fraude por tipo, hora e dia

![Taxa de fraude por tipo, hora e dia](taxas_por_grupo.png)

### Curvas ROC e precisão-revocação

![Curvas ROC e precisão-revocação](curvas.png)

### Métricas e custo por limiar

![Métricas e custo por limiar](limiar_e_custo.png)

### Matriz de confusão

![Matriz de confusão](matriz_confusao.png)

### Árvore de decisão

![Árvore de decisão](arvore.png)

### Importância das features

![Importância das features](importancia.png)

## 11. Como rodar

```bash
pip install -e ".[dev]"
fraude resumo
fraude relatorio
fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3 --dia 0
pytest
```

