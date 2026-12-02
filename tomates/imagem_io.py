"""Leitura, escrita e redimensionamento de imagens (Aulas 1 e 4)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ler_imagem(caminho) -> np.ndarray:
    """Lê uma imagem colorida (BGR, uint8).

    Usa np.fromfile + cv2.imdecode em vez de cv2.imread porque o imread falha no Windows
    quando o caminho tem acentos (ex.: "Área de Trabalho").
    """
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Não foi possível ler a imagem: {caminho}")
    return img


def salvar_imagem(caminho, img: np.ndarray, qualidade_jpg: int = 92) -> None:
    """Grava a imagem (equivalente ao cv2.imwrite, mas seguro para caminhos com acento)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ext = caminho.suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, qualidade_jpg] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"Não foi possível gravar a imagem: {caminho}")
    buf.tofile(str(caminho))


def reduzir_largura(img: np.ndarray, largura_max: int) -> np.ndarray:
    """Reduz a imagem se ela for mais larga que `largura_max`.

    Reduzir a resolução é reamostrar o sinal (Aula 4: amostragem e aliasing). A interpolação
    INTER_AREA faz uma média por área antes de descartar pixels, o que evita aliasing.
    """
    altura, largura = img.shape[:2]
    if largura <= largura_max:
        return img
    escala = largura_max / largura
    return cv2.resize(img, (largura_max, int(round(altura * escala))), interpolation=cv2.INTER_AREA)


def listar_imagens(pasta) -> list[Path]:
    """Lista, em ordem alfabética, as imagens de uma pasta (não recursivo)."""
    pasta = Path(pasta)
    return sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXTENSOES)
