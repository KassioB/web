"""Etapa 5 do pipeline: classificação e decisão (Aula 4: "Classificação e Reconhecimento"
e "Decisão").

A Aula 4 e a Aula 7 citam "distâncias mínimas, funções discriminantes e regras simples"
como formas válidas de decisão. Aqui usamos regras if/else sobre os atributos, avaliadas
em ordem de prioridade. Cada limiar está em config.py e pode ser calibrado com o
comando `calibrar`, que mostra os atributos médios de cada classe.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .atributos import Atributos
from .config import Parametros

RECOMENDACAO = {
    "verde": "imaturo: aguardar maturacao",
    "de_vez": "ponto intermediario: indicado para transporte",
    "maduro": "ponto ideal: venda/consumo imediato",
    "passado": "passado: uso imediato ou descarte",
    "indeterminado": "refazer a foto (fundo neutro, fruto inteiro no quadro)",
}


@dataclass
class Laudo:
    estagio: str          # "verde" | "de_vez" | "maduro" | "passado" | "indeterminado"
    defeito: bool         # True se a área de manchas passa de lim_mancha_defeito
    motivo: str           # regra que decidiu (ajuda a depurar e a explicar o resultado)
    recomendacao: str


def matiz_com_sinal(h: float) -> float:
    """Matiz em [-90, 90): o vermelho perto de 179 vira negativo e fica ao lado do vermelho
    perto de 0 (o círculo de matizes "dá a volta", Aula 2)."""
    return h - 180.0 if h >= 90.0 else h


def vetor_distancia(a: Atributos) -> tuple:
    """Atributos usados na decisão por menor distância: (matiz médio, rugosidade)."""
    return (matiz_com_sinal(a.matiz_medio), a.rugosidade)


def _classe_mais_proxima(a: Atributos, p: Parametros) -> tuple[str, dict]:
    """Classificador de distância mínima (Aula 7, slide "Decisão": menores distâncias).

    Cada classe é representada por um protótipo, a média dos seus atributos no conjunto de
    calibração. A foto recebe a classe do protótipo mais próximo. Cada atributo é dividido
    pelo seu desvio padrão dentro das classes, senão a rugosidade (escala 0-40) pesaria mais
    que o matiz (escala 0-30) só por causa das unidades.
    """
    x = vetor_distancia(a)
    distancias = {}
    for classe, proto in p.prototipos:
        distancias[classe] = math.sqrt(sum(((xi - pi) / si) ** 2
                                           for xi, pi, si in zip(x, proto, p.escala_prototipos)))
    return min(distancias, key=distancias.get), distancias


def classificar(a: Atributos, segmentacao_valida: bool, p: Parametros) -> Laudo:
    if not segmentacao_valida:
        return Laudo("indeterminado", False, "area do fruto fora do intervalo plausivel",
                     RECOMENDACAO["indeterminado"])
    if a.n_pixels_matiz < p.min_pixels_matiz:
        return Laudo("indeterminado", False, "poucos pixels com cor confiavel",
                     RECOMENDACAO["indeterminado"])

    defeito = a.pct_manchas >= p.lim_mancha_defeito

    # Regra 1: muitas manchas, fruto vermelho e muito escuro em relacao ao fundo, ou casca
    # enrugada -> passado
    if a.pct_manchas >= p.lim_mancha_passado:
        return Laudo("passado", True, f"manchas {a.pct_manchas:.1%} >= {p.lim_mancha_passado:.0%}",
                     RECOMENDACAO["passado"])

    # Decisao por menor distancia aos prototipos (substitui as regras de cor e rugosidade)
    if p.decisao == "distancia_minima":
        classe, d = _classe_mais_proxima(a, p)
        detalhe = ", ".join(f"{c} {v:.1f}" for c, v in sorted(d.items(), key=lambda kv: kv[1]))
        return Laudo(classe, defeito, f"menor distancia ({detalhe})", RECOMENDACAO[classe])
    if a.pct_vermelho >= p.lim_vermelho and a.razao_v < p.lim_razao_v_passado:
        return Laudo("passado", defeito,
                     f"vermelho escuro (razao V {a.razao_v:.2f} < {p.lim_razao_v_passado:.2f})",
                     RECOMENDACAO["passado"])
    # casca enrugada (Laplaciano alto) num fruto que nao e verde -> passado
    if a.rugosidade >= p.lim_rugosidade_passado and a.pct_verde < p.lim_verde:
        return Laudo("passado", defeito,
                     f"casca enrugada (rugosidade {a.rugosidade:.1f} >= {p.lim_rugosidade_passado:.1f})",
                     RECOMENDACAO["passado"])

    # Regra 2: predominio de verde -> verde
    if a.pct_verde >= p.lim_verde:
        return Laudo("verde", defeito, f"verde {a.pct_verde:.0%} >= {p.lim_verde:.0%}",
                     RECOMENDACAO["verde"])

    # Regra 3: predominio de vermelho -> maduro
    if a.pct_vermelho >= p.lim_vermelho:
        return Laudo("maduro", defeito, f"vermelho {a.pct_vermelho:.0%} >= {p.lim_vermelho:.0%}",
                     RECOMENDACAO["maduro"])

    # Regra 4: o que sobra e uma mistura de cores (laranja/rosado/verde/vermelho) -> de vez
    return Laudo("de_vez", defeito, "mistura de faixas de matiz", RECOMENDACAO["de_vez"])
