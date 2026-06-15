# Extração Automática de Vias em Imagens de Satélite

Este projeto implementa uma pipeline de segmentação semântica para extração automática de vias em imagens de satélite, utilizando modelos baseados em U-Net, EfficientNetB0, treinamento com patches, reconstrução com sobreposição, data augmentation e extração topológica preliminar por skeletonization e grafo.

O trabalho foi desenvolvido utilizando o dataset **DeepGlobe Road Extraction**, no qual cada imagem RGB de satélite possui uma máscara binária correspondente indicando pixels pertencentes a vias.

---

## Objetivo

O objetivo principal é detectar automaticamente vias em imagens de satélite por meio de segmentação pixel a pixel.

Além da segmentação, o projeto também implementa uma etapa complementar para representar a malha viária de forma topológica:

```text
imagem de satélite
↓
segmentação de vias
↓
máscara binária
↓
skeletonization
↓
grafo com nós e arestas
