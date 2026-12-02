"""Parâmetros do pipeline.

Todos os limiares ficam aqui, em um único lugar, para que possam ser calibrados com as
fotos reais sem mexer na lógica dos outros módulos (veja o comando `calibrar` do main.py).

Há dois perfis de parâmetros (dicionário PERFIS, no fim do arquivo):

    "sintetico"  calibrado no conjunto sintético de calibração (imagens/sintetico_calibracao)
    "vegnet"     calibrado com metade das fotos reais do conjunto público VegNet
                 (imagens/reais/calibracao); veja o comando `preparar-vegnet` do main.py

Cada câmera, variedade de tomate e iluminação muda as cores medidas, por isso os limiares
precisam ser recalibrados para cada conjunto de fotos. Para as suas próprias fotos, crie um
perfil novo a partir do "vegnet" e recalibre com o comando `calibrar`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

# Classes de maturação, na ordem em que aparecem nas matrizes de confusão.
CLASSES = ("verde", "de_vez", "maduro", "passado")

# Rótulos para exibição (com acento) e cores BGR usadas no laudo (OpenCV usa BGR, Aula 2).
ROTULOS = {"verde": "Verde", "de_vez": "De vez", "maduro": "Maduro", "passado": "Passado",
           "indeterminado": "Indeterminado"}
COR_BGR = {"verde": (60, 160, 40), "de_vez": (0, 140, 255), "maduro": (30, 30, 220),
           "passado": (110, 40, 120), "indeterminado": (128, 128, 128)}


@dataclass(frozen=True)
class Parametros:
    # --- 1. Aquisição (Aula 4: amostragem/quantização) -----------------------------------
    largura_max: int = 640          # imagens maiores são reduzidas (INTER_AREA, evita aliasing)

    # --- 2. Normalização de luminosidade (Aula 8) ----------------------------------------
    metodo_luz: str = "clahe"       # "nenhum" | "equalizacao" | "clahe"
    clahe_clip: float = 2.0         # limite de contraste do CLAHE
    clahe_grade: int = 8            # CLAHE em blocos de grade x grade

    # --- 3. Segmentação fruto/fundo (Aulas 3, 7 e 12) ------------------------------------
    segmentacao: str = "saturacao"  # canal onde o Otsu é aplicado:
                                    #   "saturacao": canal S do HSV (fruto saturado, fundo neutro)
                                    #   "fundo": distância de cor ao fundo no plano a*b* do LAB
    borda_fundo: float = 0.06       # modo "fundo": faixa da borda da imagem usada como amostra do fundo
    ganho_distancia: float = 3.0    # modo "fundo": escala da distância a*b* antes de virar uint8
    blur_ksize: int = 5             # suavização gaussiana do canal antes do Otsu
    mediana_mascara: int = 15       # filtro de mediana na máscara (remove ruído e reflexos)
    fracao_area_min: float = 0.02   # máscara menor que isso -> segmentação inválida
    fracao_area_max: float = 0.80   # máscara maior que isso -> segmentação inválida
    margem_interior: float = 0.12   # borda ignorada na detecção de manchas (fração do diâmetro)

    # --- 4. Atributos (Aulas 2, 3, 6 e 7) -------------------------------------------------
    s_min: int = 50                 # pixels com S menor têm matiz instável e são ignorados
    v_min: int = 40                 # idem para V (pixels muito escuros)
    faixa_verde: tuple = (35, 90)       # matiz OpenCV (0-179): verde e amarelo-esverdeado
    faixa_laranja: tuple = (12, 34)     # amarelo-alaranjado a laranja (tomate "de vez")
    faixa_vermelho_a: tuple = (0, 11)   # o vermelho "dá a volta" no círculo de matizes:
    faixa_vermelho_b: tuple = (165, 179)  # [165, 179] U [0, 11] (cf. Aula 2: vermelho de 165 a 15)
    mancha_bloco_frac: float = 0.50     # tamanho do bloco da limiarização adaptativa
    mancha_c: int = 12                  # constante C subtraída da média local (Aula 7)
    mancha_escuro_rel: float = 0.50     # mancha só se V < fração * percentil 75 de V do fruto

    # --- 5. Decisão (regras sobre os atributos) -------------------------------------------
    lim_verde: float = 0.50             # >= 50% dos pixels na faixa verde -> verde
    lim_vermelho: float = 0.60          # >= 60% dos pixels na faixa vermelha -> maduro
    lim_mancha_defeito: float = 0.04    # >= 4% de manchas -> sinaliza defeito
    lim_mancha_passado: float = 0.06    # >= 6% de manchas -> passado
    lim_razao_v_passado: float = 0.60   # fruto/fundo mais escuro que isso (e vermelho) -> passado
    lim_rugosidade_passado: float = float("inf")  # casca enrugada -> passado (inf = regra desligada);
                                        # rugosidade = média de |Laplaciano| do canal L no fruto,
                                        # em % do brilho médio (Aula 12, filtro passa-alta)
    min_pixels_matiz: int = 500         # poucos pixels válidos -> indeterminado

    # --- 5b. Decisão por menor distância (Aula 7: "menores distâncias") -----------------
    decisao: str = "regras"             # "regras" (árvore de if/else acima) | "distancia_minima"
    # protótipo de cada classe = média de (matiz médio, rugosidade) no conjunto de calibração;
    # o comando `calibrar` imprime esses valores prontos para copiar
    prototipos: tuple = ()
    escala_prototipos: tuple = (1.0, 1.0)   # desvio padrão dentro das classes de cada atributo


# ----------------------------------------------------------------------------------------
# Perfis de parâmetros
# ----------------------------------------------------------------------------------------
# "sintetico": valores padrão acima. A regra de rugosidade fica desligada porque o gerador
# sintético não desenha casca enrugada.
#
# "vegnet": ajustado com o conjunto de CALIBRAÇÃO das fotos reais (metade dos dias de
# captura; o conjunto de teste não foi usado para escolher nada). Mudanças em relação ao
# perfil sintético e o motivo de cada uma:
#   segmentacao="fundo"   tomates verdes do VegNet são verde-claros (S ~ 85): o Otsu no
#                         canal S cortava o fruto ao meio. A distância de cor ao fundo
#                         (papel branco, às vezes azulado) separa bem qualquer estágio.
#   faixas de matiz       a câmera e a variedade deslocam as cores: o tomate verde fica em
#                         H ~ 24-28 (amarelo-esverdeado) e o maduro em H ~ 7-13 (vermelho
#                         alaranjado). Faixas escolhidas pelo histograma de H por classe.
#   lim_vermelho=0.50     "maioria dos pixels na faixa vermelha", simétrico a lim_verde.
#   lim_rugosidade=13.9   tomate velho tem a casca enrugada; o Laplaciano mede essas rugas.
#                         Valor da busca exaustiva do comando `calibrar` (maduro x passado).
#   distancia_minima      em vez da árvore de regras, cada foto recebe a classe do protótipo
#                         mais próximo no plano (matiz médio, rugosidade), com cada atributo
#                         dividido pelo seu desvio padrão dentro das classes. Na calibração,
#                         acertou 94,8% contra 92,9% das regras. Os protótipos são as médias
#                         do conjunto de calibração (comando `calibrar`).
#   manchas desligadas    nas fotos reais o detector de manchas marcava a metade sombreada
#                         do fruto (luz lateral) e as frestas entre frutos encostados, e não
#                         separava o "Damaged" das outras classes. As regras que usam
#                         manchas (passado e alerta de defeito) ficam desligadas neste perfil.
INF = float("inf")
PERFIS = {
    "sintetico": Parametros(),
    "vegnet": replace(
        Parametros(),
        segmentacao="fundo",
        faixa_verde=(21, 90),
        faixa_laranja=(15, 20),
        faixa_vermelho_a=(0, 14),
        lim_vermelho=0.50,
        lim_rugosidade_passado=13.9,
        lim_mancha_passado=INF,
        lim_mancha_defeito=INF,
        decisao="distancia_minima",
        prototipos=(("verde", (25.75, 5.59)), ("maduro", (9.66, 8.99)), ("passado", (7.03, 20.26))),
        escala_prototipos=(2.13, 3.84),
    ),
}
