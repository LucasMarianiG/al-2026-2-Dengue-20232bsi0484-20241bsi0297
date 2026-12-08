# [IA] Claude Opus 5.5 - 2026-12-04 - relatorio/conferir_numeros.py: confere se cada número decimal do texto do relatório aparece (arredondado) em algum CSV de results/
"""Conferência automática dos números do relatório contra results/.

    python conferir_numeros.py

Para cada número com vírgula decimal nos capítulos, no resumo e nas tabelas geradas, procura em
todos os CSV de results/ um valor que, arredondado com o mesmo número de casas, dê o número do texto
(também como porcentagem). O que não for encontrado é listado para conferência manual: em geral são
números de fontes externas (citadas) ou contas simples feitas no próprio texto (explicadas ali).
"""
import re
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
RES = AQUI.parent / "results"
ARQUIVOS = sorted((AQUI / "capitulos").glob("*.tex")) + sorted((AQUI / "pretextuais").glob("*.tex")) \
    + sorted((AQUI / "tabelas").glob("*.tex"))

# Números de fontes externas ou contas explicadas no texto (conferidos à mão).
EXTERNOS = {
    "74,7": "eficácia da vacina (FAPESP)", "0,9": "regra do InfoDengue (Codeço et al.)",
    "1,2": "1,2 milhão de profissionais (Agência Brasil)", "3,9": "3,9 milhões de doses (Agência Brasil)",
    "3,14": "versão do Python", "2,5": "versão do numpy", "3,1": "versão do pandas", "1,18": "versão do scipy",
    "3,11": "versão do matplotlib", "0,1": "probabilidade hipotética de 0,1% (texto da Etapa 2)",
    "0,5": "alfa de Laplace", "0,95": "nível do quantil", "0,7": "limite aproximado do IC (texto)",
    "0,36": "|lambda_2|^8 = 0,879408^8 (conta no texto)", "0,48": "|lambda_2|^8 de Vitória (conta no texto)",
    "0,026": "argumento de lambda_2 (e4_resumo.csv: 0,02603)", "0,046": "distância mínima entre autovalores (e4_resumo.csv: 0,04579)",
    "5,87": "média da coluna semanas_nivel_3 de e1_auditoria.csv (5,871795)",
    "46,873065": "m14 da matriz de referência (Tabela 1 do enunciado, reproduzida nos testes)",
    "17,035647": "m41 da matriz de referência (Tabela 1 do enunciado, reproduzida nos testes)",
}


def valores_dos_csv():
    vals = []
    for f in RES.rglob("*.csv"):
        df = pd.read_csv(f)
        for c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            vals.extend(v.tolist())
            # textos como "4 4 4 3" ou "(1,2)" ficam de fora
    return vals


def casas(txt):
    return len(txt.split(",")[1])


def bate(txt, vals):
    x = float(txt.replace(".", "").replace(",", "."))
    d = casas(txt)
    for v in vals:
        for escala in (1, 100):
            if round(v * escala, d) == round(x, d) or round(-v * escala, d) == round(x, d):
                return True
    return False


if __name__ == "__main__":
    for fluxo in (sys.stdout, sys.stderr):
        if hasattr(fluxo, "reconfigure"):
            fluxo.reconfigure(encoding="utf-8", errors="replace")
    vals = valores_dos_csv()
    faltam, total = [], 0
    padrao = re.compile(r"(?<![\w.{])(\d{1,3}(?:\.\d{3})*|\d+)(?:\{,\}|,)(\d+)")
    for f in ARQUIVOS:
        for n, linha in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            texto = linha.split("%")[0] if not linha.lstrip().startswith("%") else ""
            for m in padrao.finditer(texto):
                num = f"{m.group(1)},{m.group(2)}"
                total += 1
                if num in EXTERNOS or bate(num, vals):
                    continue
                faltam.append(f"{f.relative_to(AQUI)}:{n}: {num}")
    print(f"números decimais conferidos: {total}; sem correspondência em results/: {len(faltam)}")
    for x in faltam:
        print("  ", x)
    sys.exit(0 if not faltam else 1)
# [/IA]
