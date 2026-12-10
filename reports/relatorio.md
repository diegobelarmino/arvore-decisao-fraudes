# Classificação de fraudes com árvore de decisão

Banco SeguraMais: modelo de classificação de transações fraudulentas com árvore de decisão, avaliação por sensibilidade e especificidade, escolha de limiar por custo e análise crítica do resultado.

## Resumo

| Item | Resultado |
| --- | --- |
| Transações | 10.000 (7.000 treino / 3.000 teste) |
| Taxa de fraude | 3,03% |
| Árvore escolhida | profundidade 3, mínimo de 100 por folha, 5 folhas |
| ROC-AUC (validação cruzada) | 0,799 |
| ROC-AUC (teste) | 0,762 |
| PR-AUC (teste) | 0,124 |
| Limiar escolhido | 0,30 (custo mínimo) |
| Sensibilidade / especificidade | 0,725 / 0,750 |
| Precisão | 0,083 |
| Custo estimado no teste | R$ 35.905,00 |

## 1. Dados e geração

O CSV do desafio está no zip da plataforma e não é público. Para o projeto ser reprodutível, a base é **gerada** por `dados.gerar()` com o processo documentado no próprio módulo: ~3% de fraude, sinal aprendível mas imperfeito. As colunas são as do enunciado.

| Coluna | Papel |
| --- | --- |
| Cliente | identificador (não entra no modelo) |
| Tipo de Transação | categórica: Pix, Saque, Débito, Crédito |
| Valor da Transação | numérica contínua |
| Valor Anterior à Transação | saldo antes |
| Valor Após a Transação | saldo depois |
| Horário da Transação | 0 a 23 |
| Classe | alvo: 1 fraude, 0 legítima |

Não há valores nulos, a classe é binária e todos os valores são positivos. A base é desbalanceada por construção — é o que torna o problema realista.

## 2. Análise exploratória

| Classe | Transações | Proporção |
| --- | --- | --- |
| Legítima | 9.697 | 96,97% |
| Fraude | 303 | 3,03% |

Com essa proporção, **acurácia é inútil**: um modelo que nunca acusa fraude acerta 96,97% e não protege ninguém. As métricas do relatório são sensibilidade e especificidade.

| Variável | Média (legítima) | Média (fraude) | Diferença relativa |
| --- | --- | --- | --- |
| Valor da Transação | 401 | 1.062 | +164,9% |
| Valor Anterior à Transação | 12.630 | 9.756 | -22,8% |
| Valor Após a Transação | 12.230 | 8.694 | -28,9% |
| Horário da Transação | 12 | 8 | -34,6% |

### Taxa de fraude por grupo

| Tipo de transação | Transações | Fraudes | Taxa |
| --- | --- | --- | --- |
| Pix | 3.996 | 168 | 4,20% |
| Saque | 1.456 | 55 | 3,78% |
| Crédito | 1.454 | 28 | 1,93% |
| Débito | 3.094 | 52 | 1,68% |
| Faixa de horário | Transações | Fraudes | Taxa |
| --- | --- | --- | --- |
| madrugada (0-5) | 2.444 | 171 | 7,00% |
| tarde (12-17) | 2.515 | 50 | 1,99% |
| manhã (6-11) | 2.496 | 42 | 1,68% |
| noite (18-23) | 2.545 | 40 | 1,57% |

A taxa de fraude cresce fora do horário comercial e em Pix/Saque — coerente com o processo que gerou os dados. Isso não é "descoberta": é a estrutura plantada, e o modelo deve recuperá-la.

## 3. Preparação

- Features derivadas: `razao_valor_saldo`, `saldo_negativo` e `hora_madrugada`.
- `Tipo de Transação` em one-hot, com o primeiro nível como referência.
- Sem padronização: árvore compara cortes, não distâncias.
- Cliente é identificador e fica fora do modelo.

## 4. Modelo e seleção

Busca em grade com validação cruzada estratificada (5 folds), otimizando ROC-AUC — métrica que não depende do limiar escolhido depois.

| Profundidade | Mín. por folha | ROC-AUC CV | Desvio |
| --- | --- | --- | --- |
| 3 | 100 | 0,799 | 0,026 |
| 3 | 10 | 0,796 | 0,019 |
| 3 | 25 | 0,795 | 0,020 |
| 3 | 50 | 0,795 | 0,024 |
| 4 | 50 | 0,787 | 0,036 |
| 4 | 25 | 0,786 | 0,033 |

Melhor combinação: profundidade **3** e mínimo de **100** por folha; a poda testou 5 valores de `ccp_alpha` e **não melhorou** a validação (alpha 0): a árvore já era simples, com 5 folhas e profundidade 3.


Poda é o que separa árvore de overfitting: sem ela, a árvore cresce até decorar o treino e perde generalização. Aqui o `min_samples_leaf` alto já fez esse papel.


Um efeito prático de ter 5 folhas: a árvore só produz 5 probabilidades distintas. O limiar escolhido sempre cai entre duas delas — o que existe é o corte entre folhas, não um ajuste fino de probabilidade. Um ensemble teria granularidade maior.

## 5. Avaliação

| Métrica | Limiar 0,50 | Limiar escolhido (0,30) |
| --- | --- | --- |
| Sensibilidade | 0,725 | 0,725 |
| Especificidade | 0,750 | 0,750 |
| Precisão | 0,083 | 0,083 |
| F1 | 0,149 | 0,149 |
| Acurácia balanceada | 0,738 | 0,738 |
| ROC-AUC | 0,762 | 0,762 |
| PR-AUC | 0,124 | 0,124 |

### Matriz de confusão

| Matriz de confusão | Previsto legítima | Previsto fraude |
| --- | --- | --- |
| Real legítima | 2.182 | 727 |
| Real fraude | 25 | 66 |

Dos 91 casos de fraude no teste, 66 foram detectados (72,53%) e 25 passaram. Dos legítimos, 727 foram bloqueados indevidamente.

## 6. Trade-off e custo

O limiar não é detalhe técnico: ele decide quantos falsos alarmes o banco aceita para pegar mais fraude. Com custo de R$ 1.000,00 por fraude não detectada e R$ 15,00 por bloqueio indevido, o custo mínimo aparece em 0,30.

| Limiar | Sensibilidade | Especificidade | Precisão | Custo total |
| --- | --- | --- | --- | --- |
| 0,10 | 0,956 | 0,083 | 0,032 | R$ 44.005,00 |
| 0,30 | 0,725 | 0,750 | 0,083 | R$ 35.905,00 |
| 0,55 | 0,495 | 0,886 | 0,120 | R$ 50.965,00 |
| 0,75 | 0,264 | 0,977 | 0,261 | R$ 68.020,00 |
| 0,95 | 0,000 | 1,000 | 0,000 | R$ 91.000,00 |

Custo no limiar escolhido: **R$ 35.905,00** no teste (R$ 11,97 por transação). Baixar o limiar pega mais fraude e bloqueia mais cliente honesto; subir faz o contrário. Sem definir o custo, "equilíbrio" é opinião.

## 7. Interpretação

| Feature | Importância |
| --- | --- |
| num__razao_valor_saldo | 0,537 |
| num__Horário da Transação | 0,408 |
| cat__Tipo de Transação_Pix | 0,055 |
| num__Valor da Transação | 0,000 |
| num__Valor Anterior à Transação | 0,000 |
| num__Valor Após a Transação | 0,000 |
| num__saldo_negativo | 0,000 |
| num__hora_madrugada | 0,000 |

As três primeiras respondem por quase toda a importância: a razão valor/saldo, o horário bruto e o tipo Pix. As derivadas `saldo_negativo` e `hora_madrugada` ficam em zero — o horário contínuo e a razão já carregam a mesma informação. Feature derivada não é automaticamente útil: se a bruta já expressa a relação, a derivada só divide a importância.

## 8. Análise final

O modelo é **útil, mas não é bom** — e o enunciado permite dizer isso. Com ROC-AUC de 0,762, ele ordena risco melhor que o acaso, mas a precisão de 0,083 significa que, a cada 12 alertas, apenas um é fraude de verdade. Na prática, a maior parte do custo operacional vira análise manual de falso positivo.


A sensibilidade de 72,53% deixa passar 25 fraudes no conjunto de teste — cada uma custa R$ 1.000,00. A especificidade de 75,01% bloqueia 727 clientes legítimos, cada um com atrito de R$ 15,00. O limiar escolhido reflete esse balanço, não uma preferência estética por 0,5.


O que limitaria o modelo na vida real: uma única árvore não captura interações complexas entre histórico do cliente, dispositivo, geolocalização e sequência de transações. As features disponíveis são poucas e estáticas. Com os dados deste desafio, o teto de AUC é baixo por construção — e um resultado de 0,80 é honesto, não fracasso.


Próximos passos que fariam diferença: enriquecer as features (histórico por cliente, frequência, dispositivo, IP), tratar o desbalanceamento com amostragem ou `scale_pos_weight`, comparar com Random Forest/boosting mantendo a árvore como baseline interpretável, e operar com revisão humana em vez de bloqueio automático no limiar escolhido. A árvore é o ponto de partida certo: simples, auditável e capaz de dizer **por que** uma transação foi sinalizada.

## 9. Limitações

- A base é sintética: o sinal é o do gerador, não o de fraude real.
- `Cliente` é usado só como identificador; não há histórico por cliente.
- Os custos (R$ 1.000 e R$ 15) são hipóteses; o limiar depende deles.
- Uma árvore só; ensembles tendem a ter AUC maior ao custo de interpretabilidade.
- O split é estratificado e único no teste final; a seleção usou validação cruzada.

## 10. Figuras

### Distribuição das classes

![Distribuição das classes](balanceamento.png)

### Distribuições por classe

![Distribuições por classe](distribuicoes.png)

### Taxa de fraude por tipo e horário

![Taxa de fraude por tipo e horário](taxas_por_grupo.png)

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
fraude prever --tipo Pix --valor 4500 --saldo 800 --hora 3
pytest
```

