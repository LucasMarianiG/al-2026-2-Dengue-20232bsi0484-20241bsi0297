# [IA] Claude Opus 5.5 - 2026-12-04 - relatorio/gerar_tabelas.py: gera as tabelas LaTeX do relatorio direto dos CSV de results/ (nenhum numero digitado a mao)
"""Gera relatorio/tabelas/*.tex a partir de results/tabelas/*.csv.

    python gerar_tabelas.py        (rodar depois de python run_all.py, na pasta relatorio/)

Cada tabela dos Capítulos 3 e 4 sai daqui, com o número de casas decimais indicado e vírgula decimal.
Se um resultado mudar, basta rodar de novo: o texto do relatório não precisa ser redigitado.
"""
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
RES = AQUI.parent / "results" / "tabelas"
SAIDA = AQUI / "tabelas"
FONTE = "\\fonte{Elaborada pelos autores a partir de dados do InfoDengue.}"


def num(x, casas=6):
    """Número com vírgula decimal (padrão brasileiro)."""
    if pd.isna(x):
        return "--"
    texto = f"{x:.{casas}f}".replace(".", "{,}")
    return "$-$" + texto[1:] if texto.startswith("-") else texto


def inteiro(x):
    return f"{int(x):,}".replace(",", ".")


def tabela(nome, legenda, rotulo, colunas, cabecalho, linhas, fonte=FONTE, tamanho="\\small"):
    corpo = "\n".join("    " + " & ".join(l) + " \\\\" for l in linhas)
    texto = (f"% Gerado por relatorio/gerar_tabelas.py a partir de results/tabelas/. Não editar à mão.\n"
             f"\\begin{{table}}[htbp]\n  \\caption{{{legenda}}}\n  \\label{{{rotulo}}}\n  \\centering\n  {tamanho}\\setlength{{\\tabcolsep}}{{4pt}}\n"
             f"  \\begin{{tabular}}{{{colunas}}}\n    \\toprule\n    {cabecalho} \\\\\n    \\midrule\n{corpo}\n"
             f"    \\bottomrule\n  \\end{{tabular}}\n  {fonte}\n\\end{{table}}\n")
    (SAIDA / f"{nome}.tex").write_text(texto, encoding="utf-8")


def ler(nome):
    return pd.read_csv(RES / f"{nome}.csv")


def e3():
    m = ler("e3_pi_metodos")
    r = ler("e3_resumo").set_index("territorio")
    linhas = []
    for t in ["Serra", "Vitória", "ES"]:
        mt = m[m["territorio"] == t].set_index("metodo")
        pi = mt.loc["sistema", ["pi_1", "pi_2", "pi_3", "pi_4"]]
        fr = mt.loc["freq_empirica", ["pi_1", "pi_2", "pi_3", "pi_4"]]
        it = mt.loc[["potencias_e1", "potencias_e4", "potencias_uniforme"], "iteracoes"].astype(int)
        linhas.append([t, "$\\pi$", *[num(v) for v in pi], "/".join(map(str, it))])
        linhas.append(["", "frequência", *[num(v) for v in fr], ""])
    tabela("tab_e3", "Distribuição estacionária, frequência empírica de ocupação e iterações do método das potências",
           "tab:e3", "llrrrrc",
           "Território & & $\\pi_1$ & $\\pi_2$ & $\\pi_3$ & $\\pi_4$ & Iterações ($e_1$/$e_4$/unif.)",
           linhas)


def e4():
    r = ler("e4_resumo").set_index("territorio")
    esp = ler("e4_espectro")
    linhas = []
    for t in ["Serra", "Vitória", "ES"]:
        e = esp[esp["territorio"] == t].sort_values("k")
        lams = []
        for re_, im in zip(e["re"], e["im"]):
            lams.append(num(re_, 4) if abs(im) < 1e-12 else f"${num(re_, 4)}\\pm {num(abs(im), 4)}i$")
        lam_txt = "; ".join(dict.fromkeys(lams))
        linhas.append([t, lam_txt, num(r.loc[t, "lambda2"], 6), num(r.loc[t, "meia_vida"], 2),
                       num(r.loc[t, "kappa1"], 2)])
    tabela("tab_e4", "Espectro, módulo do segundo autovalor, meia-vida e número de condição de $V$",
           "tab:e4", "llrrr",
           "Território & Autovalores & $|\\lambda_2|$ & $n_{1/2}$ (semanas) & $\\kappa_1(V)$",
           linhas, tamanho="\\footnotesize")


def e5():
    p = ler("e5_permanencia").set_index(["territorio", "nivel"])
    r = ler("e5_resumo").set_index("territorio")
    linhas = []
    for t in ["Serra", "Vitória", "ES"]:
        mod = [num(p.loc[(t, i), "permanencia_modelo"], 2) for i in (1, 2, 3, 4)]
        obs = [f"{num(p.loc[(t, i), 'media_observada'], 2)} ({inteiro(p.loc[(t, i), 'n_corridas_validas'])})" for i in (1, 2, 3, 4)]
        linhas.append([t, "modelo", *mod, num(r.loc[t, "m14"], 2), num(r.loc[t, "m41"], 2)])
        linhas.append(["", "dados", *obs,
                       f"{num(r.loc[t, 'emp14_visitas_media'], 2)} ({inteiro(r.loc[t, 'emp14_visitas_n'])})",
                       f"{num(r.loc[t, 'emp41_visitas_media'], 2)} ({inteiro(r.loc[t, 'emp41_visitas_n'])})"])
    tabela("tab_e5", "Permanência média em cada nível e tempos médios de primeira passagem: modelo e dados (entre parênteses, o número de observações não censuradas)",
           "tab:e5", "llrrrrrr",
           "Território & & Nível 1 & Nível 2 & Nível 3 & Nível 4 & $m_{14}$ & $m_{41}$",
           linhas, tamanho="\\scriptsize")


def e6():
    v = ler("e6_vermelho").set_index(["territorio", "nivel_inicial"])
    b = ler("e6_B").set_index(["territorio", "nivel_inicial"])
    ep = ler("e6_episodios").set_index("territorio")
    linhas = []
    for t in ["Serra", "Vitória", "ES"]:
        tt = " / ".join(num(v.loc[(t, i), "t_inversa"], 1) for i in (1, 2, 3))
        dp = " / ".join(num(v.loc[(t, i), "desvio_padrao"], 1) for i in (1, 2, 3))
        e = ep.loc[t]
        obs = f"{int(e['terminam_em_4'])}/{int(e['episodios'])} = {num(e['proporcao_observada'], 3)}"
        ic = f"[{num(e['exato_inf'], 3)}; {num(e['exato_sup'], 3)}]"
        linhas.append([t, tt, dp, num(b.loc[(t, 2), "B_vermelho"], 4), num(b.loc[(t, 3), "B_vermelho"], 4), obs, ic])
    tabela("tab_e6", "Tempo até o primeiro vermelho (saindo de 1/2/3), probabilidade de absorção no nível 4 e episódios observados",
           "tab:e6", "lccrrcc",
           "Território & $t$ (semanas) & Desvio-padrão & $B_{2\\to4}$ & $B_{3\\to4}$ & Episódios em 4 & IC 95\\% (exato)",
           linhas, tamanho="\\footnotesize")


def e7():
    d = ler("e7_pontuacoes")
    nomes = {"markov": "Markov", "persistencia": "Persistência", "climatologia": "Climatologia"}
    linhas = []
    for t in ["Serra", "Vitória"]:
        for m in ["markov", "persistencia", "climatologia"]:
            x = d[(d["territorio"] == t) & (d["metodo"] == m)].set_index("h")
            linhas.append([t if m == "markov" else "", nomes[m],
                           *[num(x.loc[h, "brier"], 3) for h in (1, 4, 8)], *[num(x.loc[h, "log"], 3) for h in (1, 4, 8)]])
    T = d[(d["territorio"] == "Serra") & (d["metodo"] == "markov")].set_index("h")["T"]
    tabela("tab_e7", f"Pontuações de Brier e logarítmica no período de teste (2023 a 2025), por horizonte $h$ ($T$ = {T[1]}, {T[4]} e {T[8]} pares)",
           "tab:e7", "llrrrrrr",
           "Município & Método & BS $h=1$ & BS $h=4$ & BS $h=8$ & LS $h=1$ & LS $h=4$ & LS $h=8$",
           linhas, tamanho="\\footnotesize")


def e8():
    top = ler("e8c_top10")
    linhas = [[str(k + 1), r["municipio"], inteiro(r["populacao_2022"]), num(r["pi4"], 4), num(r["lambda2_abs"], 4),
               num(r["m14"], 2), str(int(r["transicoes"]))] for k, r in top.iterrows()]
    tabela("tab_e8c", "Os dez municípios elegíveis com maior $\\pi_4$",
           "tab:e8c", "rlrrrrr",
           "& Município & População 2022 & $\\pi_4$ & $|\\lambda_2|$ & $m_{14}$ & Transições", linhas,
           fonte="\\fonte{Elaborada pelos autores a partir de dados do InfoDengue e do Censo 2022 do IBGE.}",
           tamanho="\\footnotesize")


def canal3():
    d = ler("e1_canal3_comparacao")
    def pct(x):
        return "--" if pd.isna(x) else (("$+$" if x > 0 else "$-$") + num(abs(100 * x), 1) + "\\%")
    nomes = {"casos_provaveis_ano": "Casos prováveis no ano (ES)", "casos_confirmados_ano": "Casos confirmados no ano (ES)",
             "incidencia_4semanas": "Incidência por 100 mil, SE 49 a 52 (Serra)"}
    linhas = []
    for _, r in d[d["grandeza"].isin(nomes)].iterrows():
        bol = inteiro(r["boletim"]) if r["boletim"] > 1000 else num(r["boletim"], 2)
        api = "--" if pd.isna(r["api_casos"]) else (inteiro(r["api_casos"]) if r["api_casos"] > 1000 else num(r["api_casos"], 2))
        prov = "--" if pd.isna(r["api_casprov"]) else (inteiro(r["api_casprov"]) if r["api_casprov"] > 1000 else num(r["api_casprov"], 2))
        linhas.append([nomes[r["grandeza"]], bol, api, pct(r["dif_rel_casos"]), prov, pct(r["dif_rel_casprov"])])
    tabela("tab_canal3", "Conferência de ordem de grandeza com o boletim da Sesa da SE 52 de 2024 (Canal 3)",
           "tab:canal3", "lrrrrr",
           "Grandeza & Boletim & API \\texttt{casos} & Dif. & API \\texttt{casprov} & Dif.", linhas,
           fonte="\\fonte{Elaborada pelos autores a partir de dados do InfoDengue e do boletim da Sesa \\cite{sesa2024boletim52}.}",
           tamanho="\\footnotesize")


# [IA] Claude Opus 5.5 - 2026-12-08 - Tabela da conferência do Canal 2 (Apêndice D)
def canal2():
    c = ler("e1_canal2_conferencia")
    nomes = {3205002: "Serra", 3205309: "Vitória"}
    linhas = []
    for _, x in c.iterrows():
        se = str(int(x["SE"]))
        linhas.append([nomes[int(x["geocode"])], f"{se[4:]}/{se[:4]}", str(int(x["nivel_dados"])),
                       f"{int(x['nivel_site'])} ({x['cor_site'].lower()})", x["versao_modelo"],
                       "sim" if x["situacao"] == "coincide" else "não"])
    tabela("tab_canal2", "Conferência do nível de alerta de 20 semanas sorteadas com as páginas do InfoDengue (Canal 2)",
           "tab:canal2", "lccccc",
           "Município & SE & Nível nos dados & Nível no site & Versão do modelo & Coincide", linhas,
           fonte="\\fonte{Elaborada pelos autores a partir de dados do InfoDengue e da leitura das páginas do site em 22 nov. 2026.}")
# [/IA]


if __name__ == "__main__":
    SAIDA.mkdir(exist_ok=True)
    for f in (canal2, canal3, e3, e4, e5, e6, e7, e8):
        f()
    print("tabelas geradas em", SAIDA)
# [/IA]
