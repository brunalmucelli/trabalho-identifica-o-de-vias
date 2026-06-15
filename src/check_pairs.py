from pathlib import Path

# Pasta onde o dataset foi extraído
pasta_dataset = Path("data/raw")

# Procura todas as imagens de satélite
imagens = sorted(pasta_dataset.rglob("*_sat.jpg"))

pares = []
sem_mascara = []

for caminho_img in imagens:
    # Troca "_sat.jpg" por "_mask.png"
    caminho_mask = Path(str(caminho_img).replace("_sat.jpg", "_mask.png"))

    if caminho_mask.exists():
        pares.append((caminho_img, caminho_mask))
    else:
        sem_mascara.append(caminho_img)

print("Total de imagens de satélite:", len(imagens))
print("Total de pares imagem + máscara:", len(pares))
print("Total de imagens sem máscara:", len(sem_mascara))

print("\nPrimeiros 5 pares encontrados:")
for img, mask in pares[:5]:
    print("Imagem:", img)
    print("Máscara:", mask)
    print("-" * 50)

print("\nPrimeiras 5 imagens sem máscara:")
for img in sem_mascara[:5]:
    print(img)