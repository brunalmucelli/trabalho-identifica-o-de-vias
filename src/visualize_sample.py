from pathlib import Path
import cv2
import matplotlib.pyplot as plt

pasta_dataset = Path("data/raw")

# Localiza imagens e máscaras pareadas
imagens = sorted(pasta_dataset.rglob("*_sat.jpg"))

pares = []

for caminho_img in imagens:
    caminho_mask = Path(str(caminho_img).replace("_sat.jpg", "_mask.png"))

    if caminho_mask.exists():
        pares.append((caminho_img, caminho_mask))

print("Pares encontrados:", len(pares))

# Pega o primeiro par
caminho_img, caminho_mask = pares[0]

# Lê imagem e máscara
imagem = cv2.imread(str(caminho_img))
mascara = cv2.imread(str(caminho_mask), cv2.IMREAD_GRAYSCALE)

# Converte imagem de BGR para RGB
imagem_rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)

# Cria sobreposição
sobreposicao = imagem_rgb.copy()
sobreposicao[mascara > 128] = [255, 0, 0]

resultado = cv2.addWeighted(imagem_rgb, 0.7, sobreposicao, 0.3, 0)

# Mostra lado a lado
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.title("Imagem de satélite")
plt.imshow(imagem_rgb)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Máscara da via")
plt.imshow(mascara, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Sobreposição")
plt.imshow(resultado)
plt.axis("off")

plt.tight_layout()
plt.show()