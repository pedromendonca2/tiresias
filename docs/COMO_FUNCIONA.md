# Como o Tirésias funciona

Tirésias expõe duas interfaces para o mesmo fluxo: o comando `inferencia.py` e
a função Python `src.tiresias.predict`. Ambas recebem uma tabela de imóveis e
devolvem somente `id` e `valor_previsto`.

## Fluxo de uma previsão

### 1. Contrato e validação

`src/tiresias/predictor.py` confirma que cada ID é único, que a área é positiva
e que tipo, cidade e bairro estão presentes. A cidade também precisa estar na
cobertura declarada. A validação acontece antes de carregar o artefato, então
erros de entrada falham cedo e com os IDs envolvidos.

### 2. Normalização

Categorias são convertidas para minúsculas, sem acentos e com espaços
consistentes. Números aceitam tanto o formato `1234.56` quanto textos como
`R$ 1.234,56`.

### 3. Contexto derivado

As dez colunas públicas originam 34 atributos. Entre eles estão:

- combinações de cidade, bairro e tipo;
- faixas de área;
- razões de área, banheiros e vagas por quarto;
- indicadores de campos ausentes;
- transformações logarítmicas de área e condomínio;
- características explícitas encontradas no texto, quando fornecido.

Todas essas transformações são determinísticas e estão em
`src/tiresias/features.py` e `src/property_metadata.py`.

### 4. Duas referências complementares

O artefato combina uma estimativa estatística, responsável por 80% do valor,
com 20% de uma busca por imóveis próximos. Os comparáveis priorizam o mesmo
bairro, cidade e tipo; área, quartos, banheiros e vagas refinam a distância.

### 5. Resultado

O valor combinado é arredondado para reais, preservando a ordem e o ID de cada
linha. Nenhum arquivo é enviado para serviços externos.

## API Python

```python
from pathlib import Path

import pandas as pd

from src.tiresias import predict

entrada = pd.read_csv(Path("examples/entrada.csv"))
resultado = predict(entrada)
```

Para aplicações de longa duração, o artefato é mantido em cache depois da
primeira chamada no processo. Isso evita desserializações repetidas.

## Preparação de outras planilhas

O conversor reconhece cabeçalhos comuns e atributos descritos em texto:

```bash
python scripts/gerar_entrada_inferencia.py \
  --input minha_planilha.csv \
  --output entrada.csv \
  --id-column Id
```

Um CSV público opcional com pares `cidade,bairro` pode auxiliar a identificação
de bairros:

```bash
python scripts/gerar_entrada_inferencia.py \
  --input minha_planilha.csv \
  --neighborhood-reference bairros.csv
```

O conversor não coleta dados e não acessa a internet.
