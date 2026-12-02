"""Site local do classificador de maturação de tomates.

Como usar (na pasta do projeto, a que contém main.py):

    python web/servidor.py

O navegador abre em http://localhost:8000. Envie uma foto (arrastar, escolher ou colar com
Ctrl+V) e o site responde se é um tomate e, se for, o estágio de maturação.

Só usa a biblioteca padrão do Python, além do OpenCV e do NumPy já usados no projeto.
Opções: --porta 8000  --sem-navegador

Versão online: hospedado sem servidor (GitHub Pages, por exemplo), o index.html não acha a
/api e roda este mesmo arquivo no navegador com o Pyodide (Python em WebAssembly), junto com a
cópia do pacote em web/tomates/. Se mudar o pacote "tomates" do projeto, copie de novo os
módulos usados para web/tomates/.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

PASTA_SITE = Path(__file__).resolve().parent
sys.path.insert(0, str(PASTA_SITE.parent))           # para importar o pacote "tomates"

from tomates.config import PERFIS                      # noqa: E402
from tomates.classificador import _classe_mais_proxima, vetor_distancia  # noqa: E402
from tomates.pipeline import processar                 # noqa: E402
from tomates.verificacao import LimitesTomate, preparar_foto, verificar_tomate  # noqa: E402

PERFIL = PERFIS["vegnet"]
LIMITES = LimitesTomate()
TAMANHO_MAX = 25 * 1024 * 1024                         # 25 MB por foto
PASTA_EXEMPLOS = PASTA_SITE / "exemplos"

TEXTOS = {
    "verde": ("Tomate verde", "Ainda imaturo. Aguarde alguns dias antes de consumir."),
    "maduro": ("Tomate maduro", "Ponto ideal para venda e consumo."),
    "passado": ("Tomate passado", "Já passou do ponto. Use logo ou descarte."),
    "nao_tomate": ("Não é um tomate", "O objeto da foto não passou nas checagens de tomate."),
}
# Paleta de maturação do site (em BGR): verde #6F6905, maduro #E64F1D, passado #7B2222.
CORES_BGR = {"verde": (5, 105, 111), "maduro": (29, 79, 230), "passado": (34, 34, 123), "nao_tomate": (30, 30, 30)}
# Cor do rótulo sobre cada caixa, escolhida para dar 4,5:1 ou mais de contraste.
TEXTO_BGR = {"verde": (225, 237, 242), "maduro": (13, 19, 22), "passado": (225, 237, 242), "nao_tomate": (255, 255, 255)}


# ------------------------------------------------------------------------------------------
# Análise
# ------------------------------------------------------------------------------------------
def _data_url(img: np.ndarray, formato: str = ".jpg") -> str:
    ok, buf = cv2.imencode(formato, img, [cv2.IMWRITE_JPEG_QUALITY, 90] if formato == ".jpg" else [])
    tipo = "image/jpeg" if formato == ".jpg" else "image/png"
    return f"data:{tipo};base64,{base64.b64encode(buf.tobytes()).decode()}"


def _desenhar_resultado(img: np.ndarray, mascara: np.ndarray, chave: str) -> np.ndarray:
    """Caixa em volta do objeto e o nome do resultado (putText só desenha ASCII)."""
    saida = img.copy()
    cor = CORES_BGR[chave]
    rotulo = "NAO E TOMATE" if chave == "nao_tomate" else chave.upper()
    x0, y0 = 4, 4
    if cv2.countNonZero(mascara):
        ys, xs = np.nonzero(mascara)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cv2.rectangle(saida, (x0, y0), (x1, y1), cor, 2)
    escala = max(0.4, min(0.7, saida.shape[1] / 450))
    (tw, th), _ = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    topo = max(y0 - 4, th + 8)
    cv2.rectangle(saida, (x0, topo - th - 8), (x0 + tw + 10, topo + 2), cor, -1)
    cv2.putText(saida, rotulo, (x0 + 5, topo - 3), cv2.FONT_HERSHEY_SIMPLEX, escala, TEXTO_BGR[chave], 1, cv2.LINE_AA)
    return saida


def analisar(bgr: np.ndarray) -> dict:
    """Roda o pipeline do trabalho (perfil vegnet), a verificação e monta a resposta."""
    foto = preparar_foto(bgr)                          # mesma escala das fotos de calibração
    res = processar(foto, PERFIL)
    verif = verificar_tomate(res, LIMITES)
    seg, at = res.segmentacao, res.atributos

    chave = res.laudo.estagio if verif.e_tomate else "nao_tomate"
    distancias = {}
    if at.n_pixels_matiz:
        _, distancias = _classe_mais_proxima(at, PERFIL)
    matiz, rugosidade = vetor_distancia(at) if at.n_pixels_matiz else (None, at.rugosidade)

    mapa = cv2.bitwise_and(np.clip(at.mapa_laplaciano.astype(np.int32) * 3, 0, 255).astype(np.uint8),
                           seg.interior)
    titulo, mensagem = TEXTOS[chave]
    reprovadas = [c.nome.lower() for c in verif.checagens if not c.ok]
    if chave == "nao_tomate":
        if seg.fracao_area < PERFIL.fracao_area_min or at.n_pixels_matiz < PERFIL.min_pixels_matiz:
            mensagem = "Não encontrei nenhum objeto colorido destacado do fundo."
        else:
            mensagem = "Falhou em: " + ", ".join(reprovadas) + "."
        if not verif.checagens[0].ok:
            mensagem += " Se for um tomate, fotografe-o inteiro, de perto, sobre um fundo liso e claro."
    return {
        "resultado": chave,
        "e_tomate": verif.e_tomate,
        "titulo": titulo,
        "mensagem": mensagem,
        "classe_mais_proxima": min(distancias, key=distancias.get) if distancias else None,
        "medidas": {
            "matiz": None if matiz is None else round(matiz, 2),
            "rugosidade": round(rugosidade, 2),
            "area": round(seg.fracao_area, 4),
            "solidez": round(verif.medidas["solidez"], 3) if verif.medidas["solidez"] == verif.medidas["solidez"] else None,
            "alongamento": round(verif.medidas["alongamento"], 3) if verif.medidas["alongamento"] == verif.medidas["alongamento"] else None,
            "contraste": round(verif.medidas["contraste"], 1),
            "fracao_cor": round(verif.medidas["fracao_cor"], 3),
            "largura": int(foto.shape[1]), "altura": int(foto.shape[0]),
        },
        "distancias": {c: round(d, 2) for c, d in distancias.items()},
        "checagens": [c.__dict__ for c in verif.checagens],
        "imagens": {
            "original": _data_url(res.original),
            "luz": _data_url(res.normalizada),
            "diferenca": _data_url(seg.canal_suave, ".png"),
            "mascara": _data_url(seg.mascara, ".png"),
            "recorte": _data_url(seg.fruto),
            "rugas": _data_url(mapa, ".png"),
            "resultado": _data_url(_desenhar_resultado(res.original, seg.mascara, chave)),
        },
    }


def analisar_base64(texto: str) -> tuple[int, dict]:
    """Abre a foto enviada (data URL ou base64) e analisa. Devolve (status HTTP, resposta).

    O servidor e a versão online do site (o mesmo código rodando no navegador, com Pyodide)
    chamam esta função.
    """
    if "," in texto:
        texto = texto.split(",", 1)[1]            # tira o prefixo data:image/...;base64,
    try:
        bruto = np.frombuffer(base64.b64decode(texto, validate=False), dtype=np.uint8)
        bgr = cv2.imdecode(bruto, cv2.IMREAD_COLOR) if bruto.size else None
    except (ValueError, cv2.error):
        bgr = None
    if bgr is None:
        return 400, {"erro": "Não consegui abrir a imagem. Use uma foto JPG ou PNG."}
    return 200, analisar(bgr)


def info() -> dict:
    """Dados fixos do classificador, para o mapa de decisão e as explicações do site."""
    exemplos = []
    if PASTA_EXEMPLOS.exists():
        for f in sorted(PASTA_EXEMPLOS.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                exemplos.append(f.name)
    return {
        "prototipos": {c: list(v) for c, v in PERFIL.prototipos},
        "escala": list(PERFIL.escala_prototipos),
        "limites": LIMITES.__dict__,
        "exemplos": exemplos,
    }


# ------------------------------------------------------------------------------------------
# Servidor HTTP
# ------------------------------------------------------------------------------------------
class Manipulador(BaseHTTPRequestHandler):
    server_version = "TomateServidor/1.0"

    def log_message(self, formato, *args):            # registro curto no terminal
        sys.stdout.write(f"  {self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}\n")

    def _enviar(self, status: int, corpo: bytes, tipo: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(corpo)

    def _json(self, status: int, dados: dict) -> None:
        self._enviar(status, json.dumps(dados, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        caminho = self.path.split("?")[0]
        if caminho in ("/", "/index.html"):
            self._enviar(200, (PASTA_SITE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif caminho == "/api/info":
            self._json(200, info())
        elif caminho.startswith("/exemplos/"):
            nome = Path(caminho).name                  # só o nome: impede sair da pasta
            arquivo = PASTA_EXEMPLOS / nome
            if nome in info()["exemplos"] and arquivo.is_file():
                tipo = "image/png" if arquivo.suffix.lower() == ".png" else "image/jpeg"
                self._enviar(200, arquivo.read_bytes(), tipo)
            else:
                self._json(404, {"erro": "Exemplo não encontrado."})
        elif caminho == "/favicon.ico":
            self._enviar(204, b"", "image/x-icon")
        else:
            self._json(404, {"erro": "Página não encontrada."})

    def do_POST(self):
        if self.path.split("?")[0] != "/api/analisar":
            self._json(404, {"erro": "Endereço não encontrado."})
            return
        tamanho = int(self.headers.get("Content-Length", 0))
        if tamanho <= 0 or tamanho > TAMANHO_MAX * 1.4:
            self._json(413, {"erro": "A foto precisa ter até 25 MB."})
            return
        try:
            dados = json.loads(self.rfile.read(tamanho))
            self._json(*analisar_base64(dados.get("imagem", "")))
        except Exception as erro:                     # nunca derruba o servidor
            self._json(500, {"erro": f"Erro ao analisar a foto: {erro}"})


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")       # acentos no console do Windows
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Site local do classificador de tomates.")
    parser.add_argument("--porta", type=int, default=8000)
    parser.add_argument("--sem-navegador", action="store_true", help="não abre o navegador sozinho")
    args = parser.parse_args()

    servidor = ThreadingHTTPServer(("127.0.0.1", args.porta), Manipulador)
    endereco = f"http://localhost:{args.porta}"
    print(f"Site do classificador rodando em {endereco}")
    print("Para parar, pressione Ctrl+C neste terminal.")
    if not args.sem_navegador:
        threading.Timer(0.8, lambda: webbrowser.open(endereco)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
