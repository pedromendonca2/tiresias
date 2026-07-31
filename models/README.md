# Artefato publicado

`model.joblib` é o artefato usado por `inferencia.py` e por
`src.tiresias.predict`. Ele reúne os parâmetros da estimativa estatística, um
índice compacto de imóveis comparáveis, a lista ordenada de atributos e um
resumo de desempenho.

O arquivo foi repacotado para a superfície de inferência e mantém somente os
campos necessários para produzir e contextualizar uma estimativa.

Arquivos `joblib` podem executar código durante a desserialização. Carregue
somente o artefato que acompanha este repositório e nunca substitua o arquivo
por uma origem não confiável.
