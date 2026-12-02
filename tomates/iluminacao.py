"""Etapa 2 do pipeline: normalização de luminosidade (Aula 8).

A Aula 8 (histograma de imagens coloridas) alerta que equalizar os canais B, G e R
separadamente cria cores que não existiam na imagem. A solução indicada é converter para um
espaço que separa luminosidade e cor (YIQ, LAB, Luv), modificar o histograma só do canal de
luminosidade e voltar para BGR. Aqui usamos o espaço LAB: o canal L é a luminosidade e os
canais a e b carregam a cor, que permanece intacta.

Três métodos são oferecidos para permitir o experimento comparativo do relatório:
    "nenhum"      -> não altera a imagem (linha de base)
    "equalizacao" -> equalização global do histograma de L  (cv2.equalizeHist)
    "clahe"       -> equalização adaptativa com limite de contraste (CLAHE)
"""
from __future__ import annotations

import cv2
import numpy as np

METODOS = ("nenhum", "equalizacao", "clahe")


def normalizar_luminosidade(bgr: np.ndarray, metodo: str = "clahe",
                            clip: float = 2.0, grade: int = 8) -> np.ndarray:
    """Devolve a imagem BGR com a luminosidade (canal L do LAB) normalizada."""
    if metodo not in METODOS:
        raise ValueError(f"metodo_luz inválido: {metodo!r} (use {METODOS})")
    if metodo == "nenhum":
        return bgr.copy()

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    canal_l, canal_a, canal_b = cv2.split(lab)

    if metodo == "equalizacao":
        l_novo = cv2.equalizeHist(canal_l)
    else:  # clahe
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grade, grade))
        l_novo = clahe.apply(canal_l)

    return cv2.cvtColor(cv2.merge([l_novo, canal_a, canal_b]), cv2.COLOR_LAB2BGR)
