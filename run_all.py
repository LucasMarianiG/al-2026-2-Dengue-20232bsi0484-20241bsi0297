# [IA] Claude Opus 5.5 - 2026-12-03 - run_all.py: regenera todas as tabelas e figuras a partir dos dados congelados, sem internet
"""Regenera todas as tabelas (CSV) e figuras do relatório a partir da cópia congelada em data/raw/.

Não acessa a internet e não roda o download (src/download.py roda uma única vez e não é importado aqui).
A E1 confere o SHA-256 de cada arquivo contra data/MANIFEST.txt e para tudo se algum divergir.
A ordem importa só num ponto: a E2 lê a auditoria que a E1 grava (e1_auditoria.csv).

Uso:  python run_all.py              (grava em results/)
"""
import sys
import time
from pathlib import Path

from src import canal2, canal3, etapa1, etapa2, etapa3, etapa4, etapa5, etapa6, etapa7, etapa8
from src.dados import PASTA_RAW

ETAPAS = [
    ("E1", lambda raw, s: etapa1.main(pasta_raw=raw, saida=s)),
    ("Canal 2", lambda raw, s: canal2.main(pasta_raw=raw, saida=s)),
    ("Canal 3", lambda raw, s: canal3.main(pasta_raw=raw, saida=s)),
    ("E2", lambda raw, s: etapa2.main(pasta_raw=raw, saida=s, auditoria=Path(s) / "e1_auditoria.csv")),
    ("E3", lambda raw, s: etapa3.main(pasta_raw=raw, saida=s)),
    ("E4", lambda raw, s: etapa4.main(pasta_raw=raw, saida=s)),
    ("E5", lambda raw, s: etapa5.main(pasta_raw=raw, saida=s)),
    ("E6", lambda raw, s: etapa6.main(pasta_raw=raw, saida=s)),
    ("E7", lambda raw, s: etapa7.main(pasta_raw=raw, saida=s)),
    ("E8", lambda raw, s: etapa8.main(pasta_raw=raw, saida=s)),
]


def _saida_utf8():
    """O console do Windows (cp1252) não imprime símbolos como π e ‖ das mensagens das etapas: força UTF-8."""
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")


def main(pasta_raw=PASTA_RAW, saida=Path("results")) -> float:
    _saida_utf8()
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()
    for nome, rodar in ETAPAS:
        t0 = time.perf_counter()
        print(f"\n===== {nome} =====", flush=True)
        rodar(pasta_raw, saida)
        print(f"----- {nome}: {time.perf_counter() - t0:.1f} s", flush=True)
    total = time.perf_counter() - inicio
    print(f"\nrun_all.py concluído em {total:.1f} s; saídas em {saida}/")
    return total


if __name__ == "__main__":
    main(saida=Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results"))
# [/IA]
