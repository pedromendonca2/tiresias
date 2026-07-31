# Tirésias 🔮

> Uma referência de aluguel residencial para a Grande Vitória, em segundos.

[![verificação](https://github.com/ia-ufes/2026-1-projeto-grupo-14/actions/workflows/ci.yml/badge.svg)](https://github.com/ia-ufes/2026-1-projeto-grupo-14/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![escopo](https://img.shields.io/badge/escopo-Grande%20Vitória-6C4BF4)

Tirésias estima o valor mensal de casas e apartamentos a partir de informações
que qualquer pessoa reconhece em um anúncio: localização, área, cômodos,
condomínio e IPTU. O projeto entrega uma previsão por imóvel, rejeita entradas
fora do escopo e funciona inteiramente em ambiente local.

| Cobertura | Entrada | Saída | Artefato |
|---|---|---|---|
| 7 cidades da Grande Vitória | CSV com 10 colunas | aluguel mensal estimado | 211 KB |

## Experimente

```bash
git clone https://github.com/ia-ufes/2026-1-projeto-grupo-14.git
cd 2026-1-projeto-grupo-14

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python inferencia.py \
  --input examples/entrada.csv \
  --output resultado.csv
```

O comando produz um CSV simples:

```csv
id,valor_previsto
1,13035
2,5250
3,8871
4,17642
```

O comportamento tradicional também continua disponível: sem argumentos,
`inferencia.py` lê `entrada.csv` e grava `resultado.csv`.

Para medir a execução na sua máquina:

```bash
python scripts/benchmark.py
```

## Como funciona

```mermaid
flowchart LR
    A[Características do imóvel] --> B[Validação e normalização]
    B --> C[34 atributos derivados]
    C --> D[Estimativa estatística]
    C --> E[Imóveis comparáveis]
    D --> F[Combinação 80 / 20]
    E --> F
    F --> G[Aluguel mensal estimado]
```

1. A entrada é normalizada para reduzir diferenças de grafia e formato.
2. O sistema deriva relações como área por quarto, faixa de área e combinações
   de localização sem exigir novas colunas do usuário.
3. Uma estimativa estatística recebe 80% do peso; imóveis comparáveis por tipo,
   cidade, bairro e características físicas recebem 20%.
4. O resultado é arredondado para reais e associado ao mesmo `id` da entrada.

Texto de anúncio é opcional. Quando `titulo`, `descricao` ou `amenidades` estão
presentes, Tirésias pode reconhecer suítes, mobília, piscina, varanda,
churrasqueira, elevador e portaria.

[Veja a arquitetura e a API Python](docs/COMO_FUNCIONA.md).

## Contrato de entrada

```csv
id,tipo,cidade,bairro,area_util,quartos,banheiros,vagas,condominio,iptu
imovel_01,apartamento,vitoria,jardim camburi,70,2,2,1,350,480
```

| Campo | Regra |
|---|---|
| `id` | obrigatório, único e não vazio |
| `tipo` | tipo residencial, como `apartamento` ou `casa` |
| `cidade` | uma das sete cidades atendidas |
| `bairro` | obrigatório e conhecido |
| `area_util` | área positiva em m² |
| `quartos`, `banheiros`, `vagas` | opcionais |
| `condominio`, `iptu` | opcionais, em reais |

Cidades atendidas: Cariacica, Fundão, Guarapari, Serra, Viana, Vila Velha e
Vitória. IDs repetidos, áreas inválidas ou imóveis fora dessa cobertura geram
uma mensagem explícita em vez de uma estimativa silenciosamente incorreta.

## Resultado observado

| Indicador | Avaliação preservada |
|---|---:|
| Erro absoluto médio | R$ 1.075,49 |
| Erro percentual médio | 23,37% |
| Erro percentual mediano | 17,51% |
| Estimativas a até 20% do valor observado | 55,23% |
| R² | 0,717 |

Esses números descrevem o comportamento agregado do artefato publicado, não
uma garantia para um imóvel específico. A página de
[desempenho e limites](docs/DESEMPENHO.md) explica como interpretar cada medida.

## Uso como biblioteca

```python
import pandas as pd

from src.tiresias import predict

imoveis = pd.read_csv("examples/entrada.csv")
estimativas = predict(imoveis)
print(estimativas)
```

## O que há no repositório

```text
.
├── examples/               # entrada e resultado reproduzíveis
├── models/model.joblib     # artefato pronto para inferência
├── scripts/                # conversor de planilhas e benchmark
├── src/tiresias/           # contrato, atributos e API de previsão
├── tests/                  # testes da superfície publicada
├── inferencia.py           # CLI
└── requirements.txt        # ambiente reproduzível
```

O snapshot público é deliberadamente compacto e contém somente os componentes
necessários para entender, executar e verificar a experiência publicada.

## Limites de uso

- A estimativa é uma referência exploratória, não um laudo de avaliação.
- Imóveis de luxo, muito grandes ou com localização pouco representada podem
  ter erros maiores.
- Estado de conservação, vista, andar e qualidade do acabamento não fazem
  parte da entrada compacta.
- O arquivo `joblib` deve ser carregado apenas a partir deste repositório;
  artefatos serializados de origem desconhecida não são seguros.

## Autores

Projeto desenvolvido por João Henrique, Pedro Henrique Mendonça e Matheus
Castello como trabalho de Inteligência Artificial da UFES.
