# [IA] Claude Opus 5.5 - 2026-12-03 - relatorio/verificar.py: confere paginas textuais (15 a 20), pendencias e figuras do relatorio
"""Conferência do relatório antes de entregar. Rode depois de compilar (latexmk -pdf main.tex):

    python verificar.py

Mostra: páginas textuais (da Introdução até a página anterior às Referências, limite 15 a 20),
quantas marcas \\pendente{...} (nos .tex) e PENDENTE (no .bib) ainda existem (devem ser zero) e se todas as figuras citadas existem.
"""
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PASTAS_FIG = [AQUI.parent / "results" / "figuras", AQUI / "figuras"]


def paginas_textuais(toc=AQUI / "main.toc"):
    texto = toc.read_text(encoding="utf-8", errors="replace")
    ini = re.search(r"\\contentsline \{chapter\}\{\\(?:chapter)?numberline \{1\}.*?\}\}?\{(\d+)\}", texto)
    fim = re.search(r"\\contentsline \{chapter\}\{[^\n]*?Refer(?:ências|\\\^encias)\}\}\{(\d+)\}", texto, re.IGNORECASE)
    if not ini or not fim:
        raise SystemExit("não achei Introdução ou Referências em main.toc: compile antes (latexmk -pdf main.tex)")
    return int(ini.group(1)), int(fim.group(1)) - 1


def pendencias():
    achados = []
    for f in sorted(AQUI.rglob("*.tex")):
        if f.name == "main.tex":
            continue
        for n, linha in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if "\\pendente{" in linha.split("%")[0]:
                achados.append(f"{f.relative_to(AQUI)}:{n}")
    for n, linha in enumerate((AQUI / "referencias.bib").read_text(encoding="utf-8").splitlines(), 1):
        if "PENDENTE" in linha and not linha.lstrip().startswith("%"):
            achados.append(f"referencias.bib:{n}")
    return achados


def figuras_ausentes():
    faltam = []
    for f in sorted(AQUI.rglob("*.tex")):
        for nome in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", f.read_text(encoding="utf-8")):
            if not any((p / nome).exists() for p in PASTAS_FIG):
                faltam.append(nome)
    return faltam


if __name__ == "__main__":
    for fluxo in (sys.stdout, sys.stderr):  # console do Windows (cp1252)
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    a, b = paginas_textuais()
    n = b - a + 1
    situacao = "OK" if 15 <= n <= 20 else "FORA DO LIMITE (15 a 20)"
    print(f"Páginas textuais: {n} (da {a} à {b}) -> {situacao}")
    p = pendencias()
    print(f"Marcas \\pendente restantes: {len(p)}" + ("" if not p else " (primeiras: " + ", ".join(p[:5]) + ")"))
    f = figuras_ausentes()
    print("Figuras: todas encontradas" if not f else f"Figuras ausentes: {f}")
    sys.exit(0 if (15 <= n <= 20 and not p and not f) else 1)
# [/IA]
