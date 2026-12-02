"""Orquestra as etapas do pipeline (Aula 4: etapas de um sistema de visão computacional)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atributos import Atributos, extrair_atributos
from .classificador import Laudo, classificar
from .config import Parametros
from .iluminacao import normalizar_luminosidade
from .imagem_io import reduzir_largura
from .segmentacao import Segmentacao, segmentar_fruto


@dataclass
class ResultadoPipeline:
    original: np.ndarray        # imagem de entrada (já reduzida), BGR
    normalizada: np.ndarray     # após a normalização de luminosidade, BGR
    segmentacao: Segmentacao
    atributos: Atributos
    laudo: Laudo
    parametros: Parametros      # perfil usado (o laudo desenhado depende dele)


def processar(bgr: np.ndarray, p: Parametros = Parametros()) -> ResultadoPipeline:
    """Executa o pipeline completo em uma imagem BGR e devolve todos os resultados intermediários."""
    original = reduzir_largura(bgr, p.largura_max)                                  # 1. aquisição
    normalizada = normalizar_luminosidade(original, p.metodo_luz,                   # 2. luz
                                          p.clahe_clip, p.clahe_grade)
    seg = segmentar_fruto(normalizada, p)                                           # 3. segmentação
    atributos = extrair_atributos(normalizada, seg, p)                              # 4. atributos
    laudo = classificar(atributos, seg.valida, p)                                   # 5. decisão
    return ResultadoPipeline(original, normalizada, seg, atributos, laudo, p)
