# [IA] Claude Opus 5.5 - 2026-12-03 - src/etapa8.py: sazonalidade (G2 por duas implementacoes, matriz anual), 2a ordem com 16 estados e BIC, municipios x populacao
"""Etapa 8: a dinâmica é a mesma em toda parte e em todo tempo?

(a) Sazonalidade (ES agregado). P̂_A com as transições que começam nas SE 1–26 e P̂_B com as que começam na
    SE 27 em diante (inclui a SE 53). Homogeneidade pela razão de verossimilhança
        G² = 2 Σ_{s∈{A,B}} Σ_{i,j} n^s_ij ln(p̂^s_ij / p̂_ij),   gl = Σ_i (c_i − 1),
    c_i = entradas positivas da linha i da matriz agregada; termos com n^s_ij = 0 valem 0 (limite x ln x → 0).
    Os gl são os da tabela 2 × c_i de cada linha: (2 − 1)(c_i − 1), somados nas 4 linhas (colunas sempre vazias
    não carregam parâmetro). Segunda implementação: scipy.stats.chi2_contingency(lambda_="log-likelihood",
    correction=False) linha a linha, somando G² e gl. Matriz anual A = P̂_A²⁶ P̂_B²⁶ e sua estacionária × π.
(b) Ordem (Serra). Cadeia de 2ª ordem como cadeia de 1ª ordem nos 16 estados (X_{t−1}, X_t), estado (i, j) no
    índice 4(i−1) + (j−1); só (i, j) → (j, k) é possível. Ordens 1 e 2 estimadas na MESMA amostra: os trios
    (X_{t−1}, X_t, X_{t+1}) consecutivos, sem lacuna. ℓ = Σ n ln p̂; BIC = −2ℓ + k ln n, com n = nº de trios e
    k = nº de parâmetros livres efetivamente estimados: Σ (entradas positivas − 1) nas linhas com dados.
    Como sensibilidade, k "cheio": 4·3 = 12 e 16·3 = 48. Estados (i, j) sem trio observado recebem a linha j da
    ordem 1 (na mesma amostra), para a matriz de 16 estados ser estocástica; a escolha é documentada.
(c) Municípios. Elegíveis pelo critério da E1 (≥5 semanas em cada nível e ≥400 transições válidas):
    π₄, |λ₂| e m₁₄, cada um por dois caminhos; gráfico de π₄ × população do Censo 2022 e tabela dos 10 maiores π₄.

Saídas em results/tabelas (e8a_*, e8b_*, e8c_*, e8_resumo.csv) e results/figuras/e8c_pi4_populacao.png.
Uso:  python -m src.etapa8      (ou via run_all.py)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency

from src.dados import N_NIVEIS, PASTA_RAW, carregar_serie, contar_transicoes
from src.etapa1 import auditar_todos
from src.etapa3 import ESCOLHIDO, SERRA, geocodes_do_estado, matriz_transicao
from src.markov import (
    calcula_distribuicao_estacionaria_autovetor,
    calcula_distribuicao_estacionaria_potencias,
    calcula_distribuicao_estacionaria_sistema,
    calcula_espectro,
    espectro_por_polinomio,
    potencia_por_multiplicacao,
    potencia_quadrados_sucessivos,
    primeira_passagem_fundamental,
    primeira_passagem_sistemas,
)

CORTE_SE = 26  # A: SE 1–26; B: SE 27 em diante
SEMANAS_SEMESTRE = 26
ALFA = 0.05
TOL = 1e-12
ARQ_POPULACAO = "_populacao_censo2022_ibge.csv"  # congelado em data/raw/ e listado no manifesto


# ================================================================= utilidades
def _pares_validos(serie):
    """Índices t com (t, t+1) válido: datas a 7 dias e os dois níveis preenchidos (mesma regra de contar_transicoes)."""
    datas = pd.to_datetime(serie["data_iniSE"]).to_numpy()
    niv = pd.to_numeric(serie["nivel"], errors="coerce").to_numpy(dtype=float)
    if len(datas) < 2:
        return np.array([], dtype=int), niv
    ok = ((datas[1:] - datas[:-1]) == np.timedelta64(7, "D")) & ~np.isnan(niv[:-1]) & ~np.isnan(niv[1:])
    return np.flatnonzero(ok), niv


# ================================================================= (a) sazonalidade
def contagens_por_estacao(serie, corte=CORTE_SE, n=N_NIVEIS):
    """(C_A, C_B): transições separadas pela semana de origem (SE ≤ corte → A)."""
    serie = serie.reset_index(drop=True)
    idx, niv = _pares_validos(serie)
    semana = serie["SE"].to_numpy() % 100
    CA = np.zeros((n, n), dtype=int)
    CB = np.zeros((n, n), dtype=int)
    for t in idx:
        alvo = CA if semana[t] <= corte else CB
        alvo[int(niv[t]) - 1, int(niv[t + 1]) - 1] += 1
    return CA, CB


def contagens_estacao_es(pasta=PASTA_RAW):
    CA = np.zeros((N_NIVEIS, N_NIVEIS), dtype=int)
    CB = np.zeros((N_NIVEIS, N_NIVEIS), dtype=int)
    for g in geocodes_do_estado(pasta):
        a, b = contagens_por_estacao(carregar_serie(g, pasta))
        CA += a
        CB += b
    return CA, CB


def g2_homogeneidade(CA, CB, alfa=ALFA) -> dict:
    """G² pela fórmula do enunciado e gl = Σ_i (c_i − 1)."""
    CA = np.asarray(CA, dtype=float)
    CB = np.asarray(CB, dtype=float)
    C = CA + CB
    G2 = 0.0
    for S in (CA, CB):
        for i in range(C.shape[0]):
            if S[i].sum() == 0:
                continue
            for j in range(C.shape[1]):
                if S[i, j] > 0:
                    G2 += S[i, j] * np.log((S[i, j] / S[i].sum()) / (C[i, j] / C[i].sum()))
    G2 *= 2.0
    c_i = [int((C[i] > 0).sum()) for i in range(C.shape[0])]
    gl = int(sum(c - 1 for c in c_i if c > 0))
    return {"G2": float(G2), "gl": gl, "c_i": c_i, "quantil_95": float(chi2.ppf(1 - alfa, gl)),
            "p_valor": float(chi2.sf(G2, gl)), "rejeita_homogeneidade": bool(G2 > chi2.ppf(1 - alfa, gl))}


def g2_contingencia(CA, CB) -> dict:
    """Segunda implementação: tabela 2 × c_i por linha (só colunas com contagem agregada positiva) em
    scipy.stats.chi2_contingency com lambda_='log-likelihood' (estatística G) e sem correção de Yates."""
    CA = np.asarray(CA)
    CB = np.asarray(CB)
    G2, gl = 0.0, 0
    for i in range(CA.shape[0]):
        cols = (CA[i] + CB[i]) > 0
        if cols.sum() < 2:
            continue
        tabela = np.vstack([CA[i, cols], CB[i, cols]])
        if (tabela.sum(axis=1) == 0).any():
            raise ValueError(f"linha {i + 1} sem transições numa das estações")
        est, _, dof, _ = chi2_contingency(tabela, correction=False, lambda_="log-likelihood")
        G2 += est
        gl += dof
    return {"G2": float(G2), "gl": int(gl)}


def matriz_anual(PA, PB, n=SEMANAS_SEMESTRE) -> dict:
    """A = P_A^n P_B^n (quadrados sucessivos; conferida por multiplicação repetida) e sua estacionária."""
    A = potencia_quadrados_sucessivos(PA, n)[0] @ potencia_quadrados_sucessivos(PB, n)[0]
    A2 = potencia_por_multiplicacao(PA, n) @ potencia_por_multiplicacao(PB, n)
    A_meio = potencia_quadrados_sucessivos(PB, n)[0] @ potencia_quadrados_sucessivos(PA, n)[0]
    return {"A": A, "dif_dois_caminhos": float(np.abs(A - A2).max()),
            "pi_A": calcula_distribuicao_estacionaria_sistema(A),
            "pi_meio": calcula_distribuicao_estacionaria_sistema(A_meio)}


def analisar_sazonalidade(pasta=PASTA_RAW) -> dict:
    CA, CB = contagens_estacao_es(pasta)
    PA, PB, P = matriz_transicao(CA), matriz_transicao(CB), matriz_transicao(CA + CB)
    pi = calcula_distribuicao_estacionaria_sistema(P)
    r = {"CA": CA, "CB": CB, "PA": PA, "PB": PB, "P": P, "pi": pi,
         "g2": g2_homogeneidade(CA, CB), "g2_cont": g2_contingencia(CA, CB)}
    r.update(matriz_anual(PA, PB))
    r["dist_piA_pi"] = float(np.abs(r["pi_A"] - pi).sum())
    r["dist_pimeio_pi"] = float(np.abs(r["pi_meio"] - pi).sum())
    return r


# ================================================================= (b) ordem
def contagens_triplas(serie, n=N_NIVEIS) -> np.ndarray:
    """T[i, j, k] = nº de trios (X_{t−1}, X_t, X_{t+1}) = (i, j, k) consecutivos e sem lacuna."""
    serie = serie.reset_index(drop=True)
    idx, niv = _pares_validos(serie)
    valido = set(idx.tolist())
    T = np.zeros((n, n, n), dtype=int)
    for t in idx:
        if t + 1 in valido:
            T[int(niv[t]) - 1, int(niv[t + 1]) - 1, int(niv[t + 2]) - 1] += 1
    return T


def matriz_16(T, P1):
    """P2 (16 × 16) com P2[(i,j), (j,k)] = n_ijk / n_ij·; estados sem trio recebem a linha j de P1."""
    n = T.shape[0]
    P2 = np.zeros((n * n, n * n))
    observado = np.zeros(n * n, dtype=bool)
    for i in range(n):
        for j in range(n):
            linha = n * i + j
            tot = T[i, j].sum()
            if tot > 0:
                P2[linha, n * j:n * j + n] = T[i, j] / tot
                observado[linha] = True
            else:
                P2[linha, n * j:n * j + n] = P1[j]
    return P2, observado


def _soma_nlnp(cont):
    cont = np.asarray(cont, dtype=float)
    tot = cont.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        termos = np.where(cont > 0, cont * np.log(cont / np.where(tot > 0, tot, 1)), 0.0)
    return float(termos.sum())


def _k_efetivo(cont):
    cont = np.asarray(cont).reshape(-1, cont.shape[-1])
    return int(sum((linha > 0).sum() - 1 for linha in cont if linha.sum() > 0))


def logverossimilhancas(T) -> dict:
    """ℓ1 e ℓ2 na mesma amostra de trios, n e os parâmetros livres (efetivos e cheios)."""
    n_est = T.shape[0]
    N1 = T.sum(axis=0)  # n_jk dos mesmos trios
    return {"l1": _soma_nlnp(N1), "l2": _soma_nlnp(T), "n": int(T.sum()),
            "k1": _k_efetivo(N1), "k2": _k_efetivo(T),
            "k1_cheio": n_est * (n_est - 1), "k2_cheio": n_est * n_est * (n_est - 1)}


def bic(l, k, n) -> float:
    return float(-2.0 * l + k * np.log(n))


def analisar_ordem(serie) -> dict:
    T = contagens_triplas(serie)
    N1 = T.sum(axis=0)
    P1 = matriz_transicao(N1)
    P2, observado = matriz_16(T, P1)
    lv = logverossimilhancas(T)
    pi16 = calcula_distribuicao_estacionaria_sistema(P2)
    pi16_pot = calcula_distribuicao_estacionaria_potencias(P2, np.full(16, 1 / 16)).pi
    m = pi16.reshape(N_NIVEIS, N_NIVEIS)  # m[i, j] = π((i, j))
    estrutura = int(sum(P2[a, b] != 0 for a in range(16) for b in range(16) if a % 4 != b // 4))
    r = {"T": T, "P1": P1, "P2": P2, "observado": observado, "pi16": pi16,
         "dif_pi16_metodos": float(np.abs(pi16 - pi16_pot).sum()),
         "marginal_t": m.sum(axis=0), "marginal_t_menos_1": m.sum(axis=1),
         "pi1": calcula_distribuicao_estacionaria_sistema(P1),
         "max_erro_linhas_16": float(np.abs(P2.sum(axis=1) - 1).max()), "violacoes_estrutura_16": estrutura, **lv}
    for sufixo, k1, k2 in (("", lv["k1"], lv["k2"]), ("_cheio", lv["k1_cheio"], lv["k2_cheio"])):
        r[f"bic1{sufixo}"] = bic(lv["l1"], k1, lv["n"])
        r[f"bic2{sufixo}"] = bic(lv["l2"], k2, lv["n"])
    r["LR"] = 2 * (lv["l2"] - lv["l1"])
    r["LR_gl"] = lv["k2"] - lv["k1"]
    r["LR_p"] = float(chi2.sf(r["LR"], r["LR_gl"]))
    return r


# ================================================================= (c) municípios
def carregar_populacao(pasta=PASTA_RAW) -> pd.DataFrame:
    p = pd.read_csv(Path(pasta) / ARQ_POPULACAO)
    if len(p) != 78 or not p["geocode"].is_unique:
        raise ValueError("arquivo de população deve ter os 78 municípios, sem repetição")
    return p


def analisar_municipios(pasta=PASTA_RAW) -> pd.DataFrame:
    aud = auditar_todos(pasta)
    pop = carregar_populacao(pasta).set_index("geocode")["populacao_2022"]
    linhas = []
    for _, a in aud[aud["elegivel"]].iterrows():
        g = int(a["geocode"])
        C = contar_transicoes(carregar_serie(g, pasta))
        P = matriz_transicao(C)
        pi = calcula_distribuicao_estacionaria_sistema(P)
        pi_v = calcula_distribuicao_estacionaria_autovetor(P)
        lam = np.abs(calcula_espectro(P))
        lam_p = np.sort(np.abs(espectro_por_polinomio(P)))[::-1]
        M = primeira_passagem_sistemas(P)
        Mz = primeira_passagem_fundamental(P, pi)
        linhas.append({"geocode": g, "municipio": a["municipio"], "populacao_2022": int(pop[g]),
                       "transicoes": int(C.sum()), "pi4": pi[3], "lambda2_abs": lam[1], "m14": M[0, 3],
                       "dif_pi4": abs(pi[3] - pi_v[3]), "dif_lambda2": abs(lam[1] - lam_p[1]),
                       "dif_m14": abs(M[0, 3] - Mz[0, 3])})
    return pd.DataFrame(linhas)


def top10(t) -> pd.DataFrame:
    return t.sort_values("pi4", ascending=False).head(10)[
        ["municipio", "pi4", "transicoes", "populacao_2022", "lambda2_abs", "m14"]].reset_index(drop=True)


def figura_pi4_populacao(t, caminho) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    outros = t[~t["geocode"].isin([SERRA, ESCOLHIDO])]
    ax.scatter(outros["populacao_2022"], outros["pi4"], marker="o", facecolors="white", edgecolors="black",
               s=36, label="demais municípios elegíveis")
    for g, marca, nome in ((SERRA, "s", "Serra"), (ESCOLHIDO, "^", "Vitória")):
        d = t[t["geocode"] == g]
        ax.scatter(d["populacao_2022"], d["pi4"], marker=marca, color="black", s=80, label=nome, zorder=3)
        ax.annotate(nome, (d["populacao_2022"].iloc[0], d["pi4"].iloc[0]), textcoords="offset points",
                    xytext=(6, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("população residente, Censo 2022 (escala logarítmica)")
    ax.set_ylabel("π₄ (fração de longo prazo no nível 4)")
    ax.set_title(f"π₄ × população nos {len(t)} municípios elegíveis do ES")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


# ================================================================= main
def _tabela_matrizes(r):
    linhas = []
    for nome, C, P in (("A", r["CA"], r["PA"]), ("B", r["CB"], r["PB"]), ("agregada", r["CA"] + r["CB"], r["P"])):
        for i in range(N_NIVEIS):
            for j in range(N_NIVEIS):
                linhas.append({"matriz": nome, "i": i + 1, "j": j + 1, "n_ij": int(C[i, j]), "p_ij": P[i, j]})
    return pd.DataFrame(linhas)


def main(pasta_raw=PASTA_RAW, saida=Path("results")) -> dict:
    saida = Path(saida)
    tab, fig = saida / "tabelas", saida / "figuras"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    # (a)
    sa = analisar_sazonalidade(pasta_raw)
    g1, g2c = sa["g2"], g2_contingencia(sa["CA"], sa["CB"])
    if abs(g1["G2"] - g2c["G2"]) > 1e-8 * max(1.0, g1["G2"]) or g1["gl"] != g2c["gl"]:
        raise SystemExit(f"E8(a): as duas implementações de G2 discordam ({g1['G2']} × {g2c['G2']})")
    _tabela_matrizes(sa).to_csv(tab / "e8a_matrizes.csv", index=False, encoding="utf-8")
    pd.DataFrame([{"G2_formula": g1["G2"], "G2_contingencia": g2c["G2"], "gl_formula": g1["gl"],
                   "gl_contingencia": g2c["gl"], "c_i": " ".join(map(str, g1["c_i"])),
                   "quantil_95": g1["quantil_95"], "p_valor": g1["p_valor"],
                   "rejeita_homogeneidade": g1["rejeita_homogeneidade"],
                   "transicoes_A": int(sa["CA"].sum()), "transicoes_B": int(sa["CB"].sum())}]).to_csv(
        tab / "e8a_teste_G2.csv", index=False, encoding="utf-8")
    anual = []
    for i in range(N_NIVEIS):
        anual.append({"nivel": i + 1, **{f"A_para_{j + 1}": sa["A"][i, j] for j in range(N_NIVEIS)},
                      "pi_A_inicio_do_ano": sa["pi_A"][i], "pi_meio_do_ano": sa["pi_meio"][i], "pi_homogenea": sa["pi"][i]})
    anual = pd.DataFrame(anual)
    anual["dist1_piA_pi"] = sa["dist_piA_pi"]
    anual["dist1_pimeio_pi"] = sa["dist_pimeio_pi"]
    anual.to_csv(tab / "e8a_matriz_anual.csv", index=False, encoding="utf-8")

    # (b)
    ob = analisar_ordem(carregar_serie(SERRA, pasta_raw))
    if ob["max_erro_linhas_16"] > TOL or ob["violacoes_estrutura_16"] or ob["dif_pi16_metodos"] > 1e-10:
        raise SystemExit("E8(b): matriz de 16 estados inválida (linhas, estrutura ou estacionária)")
    pd.DataFrame([{"modelo": f"ordem {o}", "logverossimilhanca": ob[f"l{o}"], "n_trios": ob["n"],
                   "k_efetivo": ob[f"k{o}"], "BIC_efetivo": ob[f"bic{o}"],
                   "k_cheio": ob[f"k{o}_cheio"], "BIC_cheio": ob[f"bic{o}_cheio"]} for o in (1, 2)]
                 ).assign(LR=ob["LR"], LR_gl=ob["LR_gl"], LR_p=ob["LR_p"]).to_csv(
        tab / "e8b_bic.csv", index=False, encoding="utf-8")
    m16 = []
    for a in range(16):
        i, j = divmod(a, 4)
        m16.append({"estado": f"({i + 1},{j + 1})", "observado": bool(ob["observado"][a]),
                    "n_trios": int(ob["T"][i, j].sum()),
                    **{f"para_({j + 1},{k + 1})": ob["P2"][a, 4 * j + k] for k in range(4)}})
    pd.DataFrame(m16).to_csv(tab / "e8b_matriz16.csv", index=False, encoding="utf-8")
    est = pd.DataFrame([{"estado": f"({a // 4 + 1},{a % 4 + 1})", "pi16": ob["pi16"][a]} for a in range(16)])
    est.to_csv(tab / "e8b_estacionaria.csv", index=False, encoding="utf-8")
    marg = pd.DataFrame({"nivel": range(1, 5), "marginal_Xt": ob["marginal_t"],
                         "marginal_Xt_menos_1": ob["marginal_t_menos_1"], "pi_ordem1_mesma_amostra": ob["pi1"]})
    marg.to_csv(tab / "e8b_marginal.csv", index=False, encoding="utf-8")

    # (c)
    mu = analisar_municipios(pasta_raw)
    if (mu["dif_pi4"] > 1e-10).any() or (mu["dif_lambda2"] > 1e-8).any() or (mu["dif_m14"] > 1e-8).any():
        raise SystemExit("E8(c): os dois caminhos discordam em algum município")
    mu.to_csv(tab / "e8c_municipios.csv", index=False, encoding="utf-8")
    top10(mu).to_csv(tab / "e8c_top10.csv", index=False, encoding="utf-8")
    figura_pi4_populacao(mu, fig / "e8c_pi4_populacao.png")

    resumo = {"G2": g1["G2"], "gl": g1["gl"], "p_valor_G2": g1["p_valor"],
              "dif_G2_implementacoes": abs(g1["G2"] - g2c["G2"]), "dif_A_dois_caminhos": sa["dif_dois_caminhos"],
              "max_erro_linhas_16": ob["max_erro_linhas_16"], "violacoes_estrutura_16": ob["violacoes_estrutura_16"],
              "estados_16_observados": int(ob["observado"].sum()), "dif_pi16_metodos": ob["dif_pi16_metodos"],
              "BIC_ordem1": ob["bic1"], "BIC_ordem2": ob["bic2"], "municipios_elegiveis": len(mu),
              "max_dif_pi4": mu["dif_pi4"].max(), "max_dif_lambda2": mu["dif_lambda2"].max(),
              "max_dif_m14": mu["dif_m14"].max()}
    pd.DataFrame({"verificacao": list(resumo), "valor": list(resumo.values())}).to_csv(
        tab / "e8_resumo.csv", index=False, encoding="utf-8")
    print(pd.Series(resumo).to_string())
    return {"sazonalidade": sa, "ordem": ob, "municipios": mu}


if __name__ == "__main__":
    main()
# [/IA]
