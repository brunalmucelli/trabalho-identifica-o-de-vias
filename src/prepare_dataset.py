from pathlib import Path

# Caminho onde o dataset foi extraído
pasta_dataset = Path("data/raw")

# Procura imagens de satélite e máscaras
imagens = list(pasta_dataset.rglob("*_sat.jpg"))
mascaras = list(pasta_dataset.rglob("*_mask.png"))

print("Quantidade de imagens encontradas:", len(imagens))
print("Quantidade de máscaras encontradas:", len(mascaras))

print("\nExemplo de imagem:")
if imagens:
    print(imagens[0])

print("\nExemplo de máscara:")
if mascaras:
    print(mascaras[0])