# Desempenho e limites

As medidas abaixo pertencem ao artefato disponível em `models/model.joblib` e
foram calculadas em uma avaliação com 726 imóveis residenciais.

| Medida | Resultado | Leitura prática |
|---|---:|---|
| MAE | R$ 1.075,49 | diferença absoluta média |
| MAPE | 23,37% | diferença percentual média |
| MdAPE | 17,51% | metade dos erros percentuais ficou abaixo deste valor |
| Até 20% | 55,23% | proporção dentro de uma faixa de ±20% |
| R² | 0,717 | parcela da variação explicada no conjunto avaliado |

## Execução local

Na verificação de referência em Linux com Python 3.10, o exemplo de 13 imóveis
levou cerca de 0,7 s na primeira execução e 0,07 s por rodada depois que o
artefato entrou em cache. Hardware, sistema e carga alteram esses valores.

Meça o ambiente atual com:

```bash
python scripts/benchmark.py --runs 20
```

## Como interpretar

MAPE e MAE resumem muitos perfis de imóvel em um único número. Eles não são uma
margem garantida. O erro tende a variar com cidade, bairro, tipo e faixa de
preço; poucos exemplos em um segmento aumentam a incerteza.

## Onde usar

Tirésias é útil para exploração de anúncios, comparação inicial de alternativas
e criação de uma referência rápida de mercado. Para decisões contratuais,
tributárias ou de investimento, a estimativa deve ser combinada com vistoria,
avaliação profissional e dados atuais da microrregião.

## Fatores não observados

O contrato compacto não descreve reforma, conservação, andar, posição solar,
vista, ruído, qualidade do condomínio ou acabamento. Dois imóveis iguais nas
dez colunas públicas podem, legitimamente, ter valores diferentes.
