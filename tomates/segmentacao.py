"""Etapa 3 do pipeline: segmentação fruto/fundo (Aulas 3, 5, 7 e 12).

O fundo é neutro (papel branco ou cinza). Há duas formas de montar o canal em que o método
de Otsu (Aula 7) separa fruto e fundo; o parâmetro `segmentacao` escolhe qual:

    "saturacao"  canal S do HSV. O fundo neutro tem saturação baixa e o tomate, alta.
                 Funciona bem quando o fruto é bem colorido (conjunto sintético).
    "fundo"      distância de cor ao fundo no plano a*b* do LAB. A cor do fundo é estimada
                 pela mediana de uma faixa na borda da imagem, e cada pixel recebe a sua
                 distância a essa cor. Funciona também com tomates verde-claros, que têm
                 pouca saturação, e com fundos de papel levemente azulados, porque mede a
                 diferença em relação ao próprio fundo da foto. Como usa só a* e b*, a
                 sombra sobre o papel (mais escura, mas da mesma cor) não entra na máscara.

Depois, nos dois modos:
    1. GaussianBlur no canal para reduzir ruído                (Aula 12)
    2. threshold com THRESH_OTSU                               (Aula 7)
    3. medianBlur na máscara: remove pontos isolados e fecha
       pequenos buracos (ruído "sal e pimenta")                (Aula 12)
    4. bitwise_and com a máscara para isolar o fruto           (Aula 5)

Se houver vários tomates na foto, a máscara cobre todos eles e os atributos descrevem o
lote inteiro.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Parametros

NOME_CANAL = {"saturacao": "Canal S", "fundo": "Distância de cor ao fundo (a*b*)"}


@dataclass
class Segmentacao:
    canal_suave: np.ndarray       # canal usado no Otsu, após o filtro gaussiano
    nome_canal: str               # descrição do canal (para as figuras)
    limiar_otsu: float            # limiar escolhido pelo Otsu
    mascara: np.ndarray           # 255 dentro do fruto, 0 fora
    interior: np.ndarray          # máscara sem a borda do fruto (usada na detecção de manchas)
    fruto: np.ndarray             # imagem BGR com o fundo zerado
    fracao_area: float            # área do fruto / área da imagem
    bbox: tuple                   # (x0, y0, x1, y1) do fruto
    valida: bool                  # False se a área estiver fora do intervalo plausível


def _impar(n: int) -> int:
    return int(n) | 1


def _interior(mascara: np.ndarray, area: int, margem: float) -> np.ndarray:
    """Retira da máscara uma faixa de borda de largura ~ margem * diâmetro.

    Isto equivale a uma erosão. Como a erosão (morfologia) não faz parte do conteúdo
    visto nos slides, ela é obtida com duas ferramentas da disciplina: um filtro de média
    (Aula 12) seguido de limiarização (Aula 7). Após a média, só os pixels cuja vizinhança
    k x k está inteira dentro do fruto continuam valendo exatamente 1.0.
    """
    diametro = 2.0 * np.sqrt(area / np.pi)
    k = _impar(max(3, round(margem * diametro)))
    media = cv2.blur((mascara > 0).astype(np.float32), (k, k))
    # tolerância de meio pixel de "vazamento" para evitar erro de arredondamento do float
    _, interior = cv2.threshold(media, 1.0 - 0.5 / (k * k), 255, cv2.THRESH_BINARY)
    return interior.astype(np.uint8)


def distancia_ao_fundo(bgr: np.ndarray, borda: float, ganho: float) -> np.ndarray:
    """Distância de cor de cada pixel à cor do fundo, no plano a*b* do LAB (Aula 3).

    A cor do fundo é a mediana de a* e b* numa faixa de largura `borda` (fração do menor
    lado) ao longo das quatro bordas da imagem. A mediana ignora um tomate que encoste
    na borda, desde que ele ocupe menos da metade dessa faixa.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[:, :, 1], lab[:, :, 2]
    alt, larg = a.shape
    k = max(2, int(borda * min(alt, larg)))
    faixa = np.zeros((alt, larg), dtype=bool)
    faixa[:k, :] = faixa[-k:, :] = True
    faixa[:, :k] = faixa[:, -k:] = True
    a0, b0 = float(np.median(a[faixa])), float(np.median(b[faixa]))
    dist = np.sqrt((a - a0) ** 2 + (b - b0) ** 2)
    return np.clip(dist * ganho, 0, 255).astype(np.uint8)


def segmentar_fruto(bgr: np.ndarray, p: Parametros) -> Segmentacao:
    if p.segmentacao == "fundo":
        canal = distancia_ao_fundo(bgr, p.borda_fundo, p.ganho_distancia)
    elif p.segmentacao == "saturacao":
        canal = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    else:
        raise ValueError(f"segmentacao desconhecida: {p.segmentacao!r}")

    suave = cv2.GaussianBlur(canal, (_impar(p.blur_ksize),) * 2, 0)
    limiar, bruta = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mascara = cv2.medianBlur(bruta, _impar(p.mediana_mascara))

    area = cv2.countNonZero(mascara)
    fracao = area / mascara.size
    fruto = cv2.bitwise_and(bgr, bgr, mask=mascara)

    if area > 0:
        ys, xs = np.nonzero(mascara)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        interior = _interior(mascara, area, p.margem_interior)
    else:
        bbox = (0, 0, 0, 0)
        interior = np.zeros_like(mascara)

    valida = p.fracao_area_min <= fracao <= p.fracao_area_max
    return Segmentacao(suave, NOME_CANAL[p.segmentacao], float(limiar), mascara, interior, fruto,
                       fracao, bbox, valida)
