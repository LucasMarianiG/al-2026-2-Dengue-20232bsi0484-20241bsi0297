# [IA] Claude Opus 5.5 - 2026-11-30 - src/etapa7.py: previsao fora da amostra com P_treino^h, Brier, log-score com piso, persistencia e climatologia
"""Etapa 7: a matriz prevê bem o que não viu?

Para Serra e para o município escolhido (Vitória):
  1. P̂_treino por máxima verossimilhança com as transições de 2015 a 2022;
  2. para cada semana t de 2023 a 2025 e h ∈ {1, 4, 8}: previsão p = e_{X_t} P̂_treino^h;
  3. referências: persistência (p = e_{X_t}) e climatologia (p = π_treino, estacionária de P̂_treino);
  4. pontuação de Brier multicategoria BS = (1/T) Σ ‖p_t − e_{X_{t+h}}‖² e logarítmica
     −(1/T) Σ ln max(p_t(X_{t+h}), 1e−6).

Decisões (documentadas no relatório):
  * Ano de uma semana = ano epidemiológico do código SE (SE // 100).
  * Treino: a estimação recebe SÓ as linhas de 2015–2022. Uma transição entra se as duas semanas estão no treino;
    o par SE 52/2022 → SE 1/2023 fica fora (o destino já é teste). Assim nenhuma informação do teste entra.
  * Teste: par (t, t+h) com as duas semanas em 2023–2025 e no mesmo segmento contíguo (semanas a 7 dias, nível
    registrado em todas). Uma lacuna interrompe, como nas outras etapas. T = número de pares assim formados, o
    mesmo para os três métodos. Nos dados congelados, Serra e Vitória não têm lacunas: T = 157 − h.
  * P̂^h por quadrados sucessivos; conferido por multiplicação repetida (segundo caminho).

Saídas: results/tabelas/e7_pontuacoes.csv, e7_P_treino.csv, e7_previsao_2024.csv, e7_resumo.csv,
        results/figuras/e7_previsao_2024.png.
Uso:  python -m src.etapa7      (ou via run_all.py)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dados import N_NIVEIS, PASTA_RAW, carregar_serie, contar_transicoes
from src.etapa3 import ESCOLHIDO, SERRA, matriz_transicao
from src.markov import (
    calcula_distribuicao_estacionaria_sistema,
    potencia_por_multiplicacao,
    potencia_quadrados_sucessivos,
)

ANO_FIM_TREINO = 2022
ANOS_TESTE = (2023, 2025)
HORIZONTES = (1, 4, 8)
PISO = 1e-6
TOL = 1e-12
METODOS = ("markov", "persistencia", "climatologia")
TERRITORIOS = {SERRA: "Serra", ESCOLHIDO: "Vitória"}


# ----------------------------------------------------------------- pontuações
def _checar_previsao(p):
    p = np.asarray(p, dtype=float)
    erro = np.abs(p.sum(axis=1) - 1).max() if len(p) else 0.0
    if erro > TOL or (p < -TOL).any():
        raise ValueError(f"previsão inválida: a soma de cada linha deve ser 1 (erro {erro:.2e}) e sem negativos")
    return p


def brier(p, y) -> float:
    """Brier multicategoria: média de ‖p_t − e_{y_t}‖², com y em 1..n."""
    p = _checar_previsao(p)
    e = np.eye(p.shape[1])[np.asarray(y) - 1]
    return float(((p - e) ** 2).sum(axis=1).mean())


def log_score(p, y, piso=PISO) -> float:
    """Pontuação logarítmica −média de ln p_t(y_t), com piso para não dar ln 0."""
    p = _checar_previsao(p)
    py = p[np.arange(len(p)), np.asarray(y) - 1]
    return float(-np.log(np.maximum(py, piso)).mean())


# ----------------------------------------------------------------- treino
def _ano(serie):
    return serie["SE"].to_numpy() // 100


def contagens_treino(serie):
    """C com as transições de 2015–2022: a contagem recebe só as linhas do treino."""
    treino = serie[_ano(serie) <= ANO_FIM_TREINO]
    return contar_transicoes(treino), int(treino["SE"].max())


def estimar_treino(serie):
    """(C_treino, P̂_treino, π_treino)."""
    C, _ = contagens_treino(serie)
    P = matriz_transicao(C)
    return C, P, calcula_distribuicao_estacionaria_sistema(P)


# ----------------------------------------------------------------- pares de teste
def _id_segmento(serie):
    """Rótulo do segmento contíguo de cada semana (NaN onde o nível falta)."""
    datas = pd.to_datetime(serie["data_iniSE"]).to_numpy()
    niveis = pd.to_numeric(serie["nivel"], errors="coerce").to_numpy(dtype=float)
    seg = np.full(len(niveis), np.nan)
    atual = -1
    for k in range(len(niveis)):
        if np.isnan(niveis[k]):
            continue
        if k == 0 or np.isnan(niveis[k - 1]) or (datas[k] - datas[k - 1]) != np.timedelta64(7, "D"):
            atual += 1
        seg[k] = atual
    return seg


def pares_teste(serie, h) -> pd.DataFrame:
    """Pares (t, t+h) com as duas semanas em 2023–2025 e no mesmo segmento contíguo."""
    serie = serie.reset_index(drop=True)
    seg = _id_segmento(serie)
    ano = _ano(serie)
    no_teste = (ano >= ANOS_TESTE[0]) & (ano <= ANOS_TESTE[1])
    linhas = []
    for t in range(len(serie) - h):
        a = t + h
        if no_teste[t] and no_teste[a] and not np.isnan(seg[t]) and seg[t] == seg[a]:
            linhas.append((t, int(serie["nivel"][t]), int(serie["nivel"][a]), serie["data_iniSE"][t],
                           serie["data_iniSE"][a], int(serie["SE"][t]), int(serie["SE"][a])))
    return pd.DataFrame(linhas, columns=["idx_t", "x_t", "x_th", "data_t", "data_th", "SE_t", "SE_th"])


# ----------------------------------------------------------------- previsões
def prever(metodo, x_t, P, pi, h) -> np.ndarray:
    """Matriz T × n: uma distribuição prevista por linha."""
    x = np.asarray(x_t, dtype=int) - 1
    n = P.shape[0]
    if metodo == "markov":
        Ph, _ = potencia_quadrados_sucessivos(P, h)
        return Ph[x]
    if metodo == "persistencia":
        return np.eye(n)[x]
    if metodo == "climatologia":
        return np.tile(pi, (len(x), 1))
    raise ValueError(f"método desconhecido: {metodo}")


def avaliar(serie, nome) -> pd.DataFrame:
    _, P, pi = estimar_treino(serie)
    linhas = []
    for h in HORIZONTES:
        par = pares_teste(serie, h)
        y = par["x_th"].to_numpy()
        for m in METODOS:
            p = prever(m, par["x_t"].to_numpy(), P, pi, h)
            linhas.append({"territorio": nome, "h": h, "metodo": m, "T": len(par),
                           "brier": brier(p, y), "log": log_score(p, y)})
    return pd.DataFrame(linhas)


def previsao_2024(serie, nome, h=4) -> pd.DataFrame:
    """Para cada semana-alvo de 2024: prob. prevista de nível 4 (origem h semanas antes) e nível observado."""
    _, P, pi = estimar_treino(serie)
    par = pares_teste(serie, h)
    par = par[par["SE_th"] // 100 == 2024]
    p = prever("markov", par["x_t"].to_numpy(), P, pi, h)
    return pd.DataFrame({"territorio": nome, "data_alvo": par["data_th"].dt.strftime("%Y-%m-%d").to_numpy(),
                         "SE_alvo": par["SE_th"].to_numpy(), "nivel_observado": par["x_th"].to_numpy(),
                         "p4_markov": p[:, N_NIVEIS - 1], "p4_climatologia": pi[N_NIVEIS - 1]})


def figura_2024(prev: pd.DataFrame, caminho) -> None:
    nomes = list(dict.fromkeys(prev["territorio"]))
    fig, eixos = plt.subplots(len(nomes), 1, figsize=(9, 3.2 * len(nomes)), sharex=True)
    for ax, nome in zip(np.atleast_1d(eixos), nomes):
        d = prev[prev["territorio"] == nome]
        x = pd.to_datetime(d["data_alvo"])
        ax.plot(x, d["p4_markov"], color="black", lw=1.6, marker="o", ms=3, label="P(nível 4), Markov, h = 4")
        ax.plot(x, d["p4_climatologia"], color="gray", ls=":", lw=1.4, label="P(nível 4), climatologia")
        ax.set_ylim(0, 1)
        ax.set_ylabel("probabilidade prevista")
        ax2 = ax.twinx()
        ax2.step(x, d["nivel_observado"], where="mid", color="dimgray", ls="--", lw=1.2, label="nível observado")
        ax2.set_ylim(0.5, 4.5)
        ax2.set_yticks([1, 2, 3, 4])
        ax2.set_ylabel("nível observado")
        ax.set_title(f"{nome}, 2024: previsão do nível 4 com 4 semanas de antecedência")
        l1, r1 = ax.get_legend_handles_labels()
        l2, r2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, r1 + r2, loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    np.atleast_1d(eixos)[-1].set_xlabel("semana prevista (início da semana epidemiológica)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main(pasta_raw=PASTA_RAW, saida=Path("results")) -> pd.DataFrame:
    saida = Path(saida)
    (saida / "tabelas").mkdir(parents=True, exist_ok=True)
    (saida / "figuras").mkdir(parents=True, exist_ok=True)
    pont, prev, mats, resumo = [], [], [], []
    for g, nome in TERRITORIOS.items():
        serie = carregar_serie(g, pasta_raw)
        C, P, pi = estimar_treino(serie)
        _, se_max = contagens_treino(serie)
        erro_soma, dif_pot = 0.0, 0.0
        for h in HORIZONTES:
            par = pares_teste(serie, h)
            for m in METODOS:
                p = prever(m, par["x_t"].to_numpy(), P, pi, h)
                erro_soma = max(erro_soma, float(np.abs(p.sum(axis=1) - 1).max()))
            dif_pot = max(dif_pot, float(np.abs(potencia_quadrados_sucessivos(P, h)[0]
                                               - potencia_por_multiplicacao(P, h)).max()))
        if erro_soma > TOL or dif_pot > TOL or se_max // 100 > ANO_FIM_TREINO:
            raise SystemExit(f"E7 {nome}: verificação falhou (soma {erro_soma:.1e}, potências {dif_pot:.1e}, "
                             f"última SE do treino {se_max})")
        pont.append(avaliar(serie, nome))
        prev.append(previsao_2024(serie, nome))
        for i in range(N_NIVEIS):
            for j in range(N_NIVEIS):
                mats.append({"territorio": nome, "i": i + 1, "j": j + 1, "n_ij": int(C[i, j]), "p_ij": P[i, j],
                             "pi_treino_j": pi[j] if i == 0 else np.nan})
        resumo.append({"territorio": nome, "transicoes_treino": int(C.sum()), "se_max_treino": se_max,
                       **{f"T_h{h}": len(pares_teste(serie, h)) for h in HORIZONTES},
                       "max_erro_soma": erro_soma, "dif_potencias": dif_pot})
    pont = pd.concat(pont, ignore_index=True)
    prev = pd.concat(prev, ignore_index=True)
    tab = saida / "tabelas"
    pont.to_csv(tab / "e7_pontuacoes.csv", index=False, encoding="utf-8")
    prev.to_csv(tab / "e7_previsao_2024.csv", index=False, encoding="utf-8")
    pd.DataFrame(mats).to_csv(tab / "e7_P_treino.csv", index=False, encoding="utf-8")
    pd.DataFrame(resumo).to_csv(tab / "e7_resumo.csv", index=False, encoding="utf-8")
    figura_2024(prev, saida / "figuras" / "e7_previsao_2024.png")
    print(pont.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(resumo).to_string(index=False))
    return pont


if __name__ == "__main__":
    main()
# [/IA]
