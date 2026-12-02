"""Etapa 4 do pipeline: extração de atributos (Aulas 2, 3, 6, 7 e 12).

Atributos calculados SOMENTE dentro da máscara do fruto (parâmetro `mask` do calcHist, Aula 6):

    pct_verde / pct_laranja / pct_vermelho
        fração dos pixels do fruto cujo matiz (H) cai em cada faixa de cor (Aula 2).
        Só entram pixels com saturação e brilho mínimos, porque o matiz de um pixel
        quase cinza ou quase preto é instável.
    matiz_medio
        média CIRCULAR do matiz. O vermelho fica nos dois extremos da escala (H ~ 0 e
        H ~ 179), então a média aritmética de um tomate vermelho daria ~90 (ciano!).
    s_medio, v_medio, razao_v
        saturação e brilho médios do fruto; razao_v = brilho do fruto / brilho do fundo
        (o fundo neutro serve de referência e torna o atributo imune ao ganho da câmera).
    pct_manchas
        fração do fruto coberta por manchas escuras (limiarização adaptativa + absoluta).
    rugosidade
        média de |Laplaciano| do canal L (LAB) no interior do fruto, em % do brilho médio.
        O Laplaciano é um filtro passa-alta (Aula 12): responde a detalhes finos como as
        rugas da casca de um tomate velho e quase não responde à casca lisa. Dividir pelo
        brilho médio deixa o atributo independente do ganho da câmera.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import Parametros
from .segmentacao import Segmentacao


@dataclass
class Atributos:
    n_pixels_matiz: int
    pct_verde: float
    pct_laranja: float
    pct_vermelho: float
    matiz_medio: float
    s_medio: float
    v_medio: float
    razao_v: float
    pct_manchas: float
    rugosidade: float
    hist_h: np.ndarray          # histograma do matiz (180 bins) dentro do fruto
    mapa_manchas: np.ndarray    # máscara binária das manchas (mesmo tamanho da imagem)
    mapa_laplaciano: np.ndarray  # |Laplaciano| do canal L (uint8), para as figuras


def _soma_faixa(hist: np.ndarray, faixa: tuple) -> float:
    a, b = faixa
    return float(hist[a:b + 1].sum())


def _matiz_medio_circular(hist: np.ndarray) -> float:
    """Média circular do matiz (unidades do OpenCV, 0-179), ponderada pelo histograma."""
    angulos = np.arange(180) * (2.0 * np.pi / 180.0)   # 180 unidades = volta completa
    seno = float((hist * np.sin(angulos)).sum())
    cosseno = float((hist * np.cos(angulos)).sum())
    media = np.arctan2(seno, cosseno) % (2.0 * np.pi)
    return float(media * 180.0 / (2.0 * np.pi))


def detectar_manchas(v: np.ndarray, seg: Segmentacao, p: Parametros) -> np.ndarray:
    """Mapa binário de manchas escuras dentro do fruto (Aula 7).

    Uma mancha precisa passar em dois testes:
      (a) ser mais escura que a vizinhança: limiarização ADAPTATIVA gaussiana no canal V,
          que se adapta ao sombreamento natural da esfera (centro claro, borda escura);
      (b) ser escura em termos absolutos: V < mancha_escuro_rel * percentil 75 de V do fruto.
    O fundo é substituído pela referência de brilho do fruto antes do passo (a); sem isso, a transição
    fruto -> fundo claro faria a borda inteira parecer uma "mancha".
    """
    if cv2.countNonZero(seg.interior) == 0:
        return np.zeros_like(seg.mascara)

    # referência de "casca sadia": percentil 75 do brilho (robusto a frutos com muitas manchas,
    # em que a mediana já cairia sobre as próprias manchas)
    v_ref = float(np.percentile(v[seg.interior > 0], 75))
    v_plano = v.copy()
    v_plano[seg.mascara == 0] = int(v_ref)
    v_plano = cv2.GaussianBlur(v_plano, (5, 5), 0)

    x0, y0, x1, y1 = seg.bbox
    lado = min(x1 - x0, y1 - y0)
    bloco = max(11, int(p.mancha_bloco_frac * lado) | 1)   # blockSize precisa ser ímpar

    local = cv2.adaptiveThreshold(v_plano, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, bloco, p.mancha_c)
    _, escuro = cv2.threshold(v_plano, p.mancha_escuro_rel * v_ref, 255, cv2.THRESH_BINARY_INV)

    manchas = cv2.bitwise_and(local, escuro)            # (a) E (b)   (Aula 5)
    manchas = cv2.bitwise_and(manchas, seg.interior)    # só dentro do fruto, sem a borda
    return cv2.medianBlur(manchas, 5)                   # remove pontos isolados (Aula 12)


def medir_rugosidade(bgr: np.ndarray, seg: Segmentacao) -> tuple[float, np.ndarray]:
    """Rugosidade da casca pelo Laplaciano do canal L (Aula 12: filtros passa-alta).

    GaussianBlur 3x3 antes do Laplaciano (o par equivale a um filtro LoG simples) para que o
    ruído do sensor não seja confundido com textura.
    """
    luz = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    suave = cv2.GaussianBlur(luz, (3, 3), 0)
    lap = np.abs(cv2.Laplacian(suave, cv2.CV_32F, ksize=3))
    mapa = np.clip(lap * 4, 0, 255).astype(np.uint8)          # só para visualização
    if cv2.countNonZero(seg.interior) == 0:
        return 0.0, mapa
    l_medio = float(cv2.mean(luz, mask=seg.interior)[0])
    lap_medio = float(cv2.mean(lap, mask=seg.interior)[0])
    return 100.0 * lap_medio / max(l_medio, 1.0), mapa


def extrair_atributos(bgr: np.ndarray, seg: Segmentacao, p: Parametros) -> Atributos:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # pixels do fruto com cor confiável (S e V acima do mínimo)
    cor_ok = cv2.inRange(hsv, (0, p.s_min, p.v_min), (179, 255, 255))
    pixels_cor = cv2.bitwise_and(seg.mascara, cor_ok)

    # histograma do matiz restrito à máscara (Aula 6: parâmetro mask do calcHist)
    hist_h = cv2.calcHist([hsv], [0], pixels_cor, [180], [0, 180]).ravel()
    total = float(hist_h.sum())

    if total > 0:
        pct_verde = _soma_faixa(hist_h, p.faixa_verde) / total
        pct_laranja = _soma_faixa(hist_h, p.faixa_laranja) / total
        pct_vermelho = (_soma_faixa(hist_h, p.faixa_vermelho_a)
                        + _soma_faixa(hist_h, p.faixa_vermelho_b)) / total
        matiz_medio = _matiz_medio_circular(hist_h)
    else:
        pct_verde = pct_laranja = pct_vermelho = 0.0
        matiz_medio = float("nan")

    area_interior = cv2.countNonZero(seg.interior)
    if area_interior > 0:
        s_medio = float(cv2.mean(s, mask=seg.interior)[0])
        v_medio = float(cv2.mean(v, mask=seg.interior)[0])
    else:
        s_medio = v_medio = 0.0

    fundo = cv2.bitwise_not(seg.mascara)
    v_fundo = float(cv2.mean(v, mask=fundo)[0]) if cv2.countNonZero(fundo) > 0 else 255.0
    razao_v = v_medio / max(v_fundo, 1.0)

    mapa = detectar_manchas(v, seg, p)
    pct_manchas = cv2.countNonZero(mapa) / area_interior if area_interior > 0 else 0.0
    rugosidade, mapa_lap = medir_rugosidade(bgr, seg)

    return Atributos(int(total), pct_verde, pct_laranja, pct_vermelho, matiz_medio,
                     s_medio, v_medio, razao_v, pct_manchas, rugosidade, hist_h, mapa, mapa_lap)
