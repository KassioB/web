"""Verificação "isto é um tomate?" (extensão usada pelo site, fora do relatório).

O classificador de maturação sempre escolhe uma das três classes, até para a foto de um gato.
Antes dele, o site confere se o objeto encontrado se parece com um tomate. São quatro
checagens simples, todas sobre medidas que o pipeline já calcula ou que saem da máscara:

1. Objeto destacado: a segmentação achou um objeto de tamanho plausível e com cor bem
   diferente da do fundo (contraste no canal de distância ao fundo).
2. Formato arredondado: solidez (área / área do fecho convexo) e alongamento (razão entre os
   eixos da elipse equivalente, obtida dos momentos da máscara).
3. Cor de tomate: matiz médio entre o vermelho e o verde-amarelado e quase todos os pixels
   coloridos nessa região da roda de cores (a folga aceita o cabinho verde).
4. Textura de casca: rugosidade dentro do intervalo visto em tomates.

Os limites saíram das fotos de CALIBRAÇÃO de tomates do VegNet (percentis 0,5% e 99,5%,
arredondados com folga). As fotos de pimentões e pimentas do próprio VegNet servem de
exemplos de "não é tomate" para medir a taxa de erro (comando `avaliar-verificacao`).

Contornos, fecho convexo e momentos do OpenCV não estão nos slides da disciplina: são um
complemento para o site.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .classificador import matiz_com_sinal

FAIXA_PIXELS_TOMATE = (-20, 45)   # matiz com sinal: do vermelho-magenta ao verde-amarelado


@dataclass(frozen=True)
class LimitesTomate:
    contraste_min: float = 60.0      # percentil 0,5% dos tomates: 66,8
    solidez_min: float = 0.78        # percentil 0,5%: 0,79
    alongamento_max: float = 2.2     # percentil 99,5%: 2,15
    matiz_min: float = -15.0         # vermelhos mais fortes que os do VegNet continuam valendo
    matiz_max: float = 33.0          # maior matiz de um tomate verde da calibração: 32,5
    fracao_cor_min: float = 0.85     # tomates da calibração: 99% ou mais; folga para o cabinho
    rugosidade_max: float = 39.0     # percentil 99,5%: 38,8
    pedaco_min: float = 0.08         # pedaços menores que 8% da máscara são ignorados na forma


@dataclass
class Checagem:
    nome: str
    ok: bool
    valor: str
    regra: str
    explicacao: str


@dataclass
class Verificacao:
    e_tomate: bool
    checagens: list[Checagem]
    medidas: dict = field(default_factory=dict)


def medir_forma(mascara: np.ndarray, pedaco_min: float = 0.08) -> dict:
    """Solidez e alongamento médios dos objetos da máscara (ponderados pela área).

    Cada pedaço com pelo menos `pedaco_min` da área total conta como um objeto, para que
    fotos com vários tomates separados continuem válidas.
    """
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats((mascara > 0).astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    total = int(areas.sum()) if len(areas) else 0
    if total == 0:
        return {"solidez": float("nan"), "alongamento": float("nan"), "n_objetos": 0}
    solidez, alongamento, pesos = [], [], []
    for i, area in enumerate(areas, start=1):
        if area < pedaco_min * total:
            continue
        pedaco = (rotulos == i).astype(np.uint8)
        contornos, _ = cv2.findContours(pedaco, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contorno = max(contornos, key=cv2.contourArea)
        area_fecho = cv2.contourArea(cv2.convexHull(contorno))
        solidez.append(cv2.contourArea(contorno) / max(area_fecho, 1.0))
        m = cv2.moments(pedaco, binaryImage=True)
        cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / max(m["m00"], 1.0)
        menor, maior = np.sort(np.linalg.eigvalsh(cov))
        alongamento.append(float(np.sqrt(maior / max(menor, 1e-9))))
        pesos.append(float(area))
    pesos = np.array(pesos) / sum(pesos)
    return {"solidez": float(np.dot(pesos, solidez)), "alongamento": float(np.dot(pesos, alongamento)),
            "n_objetos": len(pesos)}


def contraste_ao_fundo(res) -> float:
    """Diferença entre a média do canal usado no Otsu dentro e fora do objeto."""
    canal = res.segmentacao.canal_suave.astype(np.float32)
    dentro = res.segmentacao.mascara > 0
    if not dentro.any() or dentro.all():
        return 0.0
    return float(canal[dentro].mean() - canal[~dentro].mean())


def fracao_na_faixa(hist: np.ndarray, faixa=FAIXA_PIXELS_TOMATE) -> float:
    """Fração dos pixels coloridos cujo matiz (com sinal) cai na faixa."""
    total = float(hist.sum())
    if total == 0:
        return 0.0
    valores = np.arange(180)
    com_sinal = np.where(valores >= 90, valores - 180, valores)
    dentro = (com_sinal >= faixa[0]) & (com_sinal <= faixa[1])
    return float(hist[dentro].sum() / total)


def _fmt(x: float, casas: int = 1) -> str:
    return "—" if x != x else f"{x:.{casas}f}".replace(".", ",")


def verificar_tomate(res, lim: LimitesTomate = LimitesTomate()) -> Verificacao:
    """Aplica as quatro checagens ao resultado do pipeline (perfil vegnet)."""
    seg, at = res.segmentacao, res.atributos
    p = res.parametros
    forma = medir_forma(seg.mascara, lim.pedaco_min)
    contraste = contraste_ao_fundo(res)
    matiz = matiz_com_sinal(at.matiz_medio) if at.n_pixels_matiz else float("nan")
    fracao = fracao_na_faixa(at.hist_h)
    medidas = {"contraste": contraste, "fracao_area": seg.fracao_area, "n_pixels_cor": at.n_pixels_matiz,
               "matiz": matiz, "fracao_cor": fracao, "rugosidade": at.rugosidade, **forma}

    ok_objeto = bool(seg.valida and at.n_pixels_matiz >= p.min_pixels_matiz and contraste >= lim.contraste_min)
    ok_forma = bool(forma["n_objetos"] > 0 and forma["solidez"] >= lim.solidez_min
                    and forma["alongamento"] <= lim.alongamento_max)
    ok_cor = bool(matiz == matiz and lim.matiz_min <= matiz <= lim.matiz_max and fracao >= lim.fracao_cor_min)
    ok_textura = bool(at.rugosidade <= lim.rugosidade_max)

    checagens = [
        Checagem("Objeto destacado do fundo", ok_objeto,
                 f"{seg.fracao_area:.0%} da foto, contraste {_fmt(contraste, 0)}",
                 f"de {p.fracao_area_min:.0%} a {p.fracao_area_max:.0%} da foto e contraste ≥ {_fmt(lim.contraste_min, 0)}",
                 "O Otsu precisa achar um objeto de tamanho razoável, com cor bem diferente do fundo."),
        Checagem("Formato arredondado", ok_forma,
                 f"solidez {_fmt(forma['solidez'], 2)}, alongamento {_fmt(forma['alongamento'], 2)}",
                 f"solidez ≥ {_fmt(lim.solidez_min, 2)} e alongamento ≤ {_fmt(lim.alongamento_max, 1)}",
                 "Tomates são cheios e pouco alongados, sem formato muito irregular ou comprido."),
        Checagem("Cor de tomate", ok_cor,
                 f"matiz médio {_fmt(matiz)}, {fracao:.0%} dos pixels na faixa",
                 f"matiz de {_fmt(lim.matiz_min, 0)} a {_fmt(lim.matiz_max, 0)} e ≥ {lim.fracao_cor_min:.0%} dos pixels "
                 f"entre vermelho e verde-amarelado",
                 "A cor precisa estar entre o vermelho e o verde-claro dos tomates conhecidos."),
        Checagem("Textura de casca", ok_textura,
                 f"rugosidade {_fmt(at.rugosidade)}",
                 f"rugosidade ≤ {_fmt(lim.rugosidade_max, 0)}",
                 "Rugas demais para um tomate, mesmo passado, indicam outro objeto."),
    ]
    return Verificacao(all(c.ok for c in checagens), checagens, medidas)


def avaliar_verificacao(pastas: dict, p, lim: LimitesTomate = LimitesTomate()) -> list[dict]:
    """Taxa de aceitação ("é tomate") em cada pasta: {rótulo: (caminho, é_tomate_de_verdade)}."""
    from pathlib import Path

    from .imagem_io import ler_imagem
    from .pipeline import processar

    linhas = []
    for rotulo, (pasta, e_tomate) in pastas.items():
        fotos = sorted(f for f in Path(pasta).rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not fotos:
            continue
        aceitas = sum(verificar_tomate(processar(preparar_foto(ler_imagem(f)), p), lim).e_tomate for f in fotos)
        linhas.append({"grupo": rotulo, "fotos": len(fotos), "aceitas_como_tomate": aceitas,
                       "taxa": aceitas / len(fotos), "e_tomate": e_tomate})
        acerto = aceitas / len(fotos) if e_tomate else 1 - aceitas / len(fotos)
        print(f"{rotulo:<28} {len(fotos):>5} fotos | aceitas como tomate: {aceitas / len(fotos):6.1%} "
              f"| resposta certa: {acerto:6.1%}")
    return linhas


def preparar_foto(bgr: np.ndarray, lado_max: int = 256) -> np.ndarray:
    """Reduz a foto para a escala das fotos de calibração (VegNet: 256 x 256 px).

    A rugosidade depende da escala: a mesma casca fotografada em 4000 px mostraria detalhes
    que não existem nas fotos de 256 px usadas para calibrar os limites.
    """
    maior = max(bgr.shape[:2])
    if maior <= lado_max:
        return bgr
    f = lado_max / maior
    return cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
