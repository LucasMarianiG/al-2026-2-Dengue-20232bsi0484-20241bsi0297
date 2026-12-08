# [IA] Claude Opus 5.5 - 2026-12-03 - relatorio/preparar_overleaf.py: monta o zip do relatorio com as figuras para subir no Overleaf
"""Gera relatorio_overleaf.zip (na pasta relatorio/) com os arquivos do relatório e as figuras de
results/figuras dentro de figuras/, porque o Overleaf não enxerga a pasta results/ do repositório.

    python preparar_overleaf.py

No Overleaf: New Project > Upload Project > escolher o zip. Compilador: pdfLaTeX; principal: main.tex.
"""
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
FIGURAS = AQUI.parent / "results" / "figuras"
INCLUIR = ("*.tex", "*.bib", "*.cls")

if __name__ == "__main__":
    destino = AQUI / "relatorio_overleaf.zip"
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for padrao in INCLUIR:
            for f in sorted(AQUI.rglob(padrao)):
                z.write(f, f.relative_to(AQUI))
        for f in sorted(FIGURAS.glob("*.png")):
            z.write(f, Path("figuras") / f.name)
    print(f"gerado {destino} ({destino.stat().st_size // 1024} KB)")
# [/IA]
