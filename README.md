# Cadeias de Markov e a dinâmica dos alertas de dengue no Espírito Santo

Trabalho Prático A (Vigilância em Estados) — Álgebra Linear, IFES Campus Serra, 2026/2.
Professor: Fidelis Zanetti de Castro. Entrega: 08/12/2026, 23h59.

## Integrantes

| Nome | Matrícula | GitHub |
|---|---|---|
| Lucas Mariani Gomes | 20232bsi0484 | @LucasMarianiG |
| Caio Sperandio Santos | 20241bsi0297 | @sscaioss |

## Objetivo

Modelar o nível de alerta semanal de dengue (InfoDengue, 1 a 4) de municípios capixabas como
cadeia de Markov, estimar as matrizes de transição e usar Álgebra Linear para responder:
quanto tempo no vermelho, quanto tempo até o vermelho, por quanto tempo o presente informa o
futuro e se o modelo vale fora da amostra. O trabalho modela o comportamento de um indicador:
não estima casos, não prevê óbitos e não estabelece causas.

## Municípios analisados

- **Serra** (3205002): município comum a todas as equipes.
- **Vitória** (3205309): município escolhido pela equipe. Elegível: 294, 139, 48 e 93 semanas
  nos níveis 1 a 4 (mínimo exigido: 5) e 573 transições válidas (mínimo: 400); ver
  `results/tabelas/e1_segundo_municipio.csv`. Justificativa da escolha: Vitória foi escolhida por ser um município válido pelos critérios do enunciado (cumpre os mínimos acima); não houve outro motivo especial por trás da escolha.
- **ES agregado**: soma das matrizes de contagem dos 78 municípios.

## Ambiente

- Python 3.14.0 (≥ 3.10 exigido). Bibliotecas e versões em `requirements.txt`.

## Como instalar, executar e testar

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
python run_all.py
```

`python run_all.py` roda E1, Canais 2 e 3 e E2 a E8 nessa ordem e grava tudo em `results/`. Usa somente a
cópia congelada dos dados, sem acessar a internet (o teste `tests/test_run_all.py` bloqueia a rede e
confere que o pipeline regenera exatamente os arquivos de `results/`, com os mesmos valores). A E1 para
tudo se o SHA-256 de algum arquivo de `data/raw/` divergir do manifesto. Tempo aproximado: 15 s
(15,1 s medidos em 03/12/2026 com `Measure-Command { python run_all.py }` no computador do autor A,
Windows, Python 3.14.0).

## Dados

Os dados do InfoDengue (2015 a 2025) e a lista de municípios do IBGE foram baixados uma única
vez por `src/download.py` e estão congelados em `data/raw/`. O arquivo `data/MANIFEST.txt`
registra data e hora, URL, número de linhas e SHA-256 de cada arquivo. O download não deve ser
executado de novo: o script recusa rodar se o manifesto já existe.

A E8(c) usa uma segunda fonte: a população residente do Censo 2022 (IBGE, tabela SIDRA 4709, variável
93), congelada em `data/raw/_populacao_censo2022_ibge.csv` em 03/12/2026 e registrada no mesmo
manifesto (URL da API de agregados do IBGE e SHA-256). Conferências: os 78 geocódigos e nomes são os
de `_municipios_ibge.csv`, e a soma (3.833.712) é igual ao total do ES na mesma tabela do IBGE.

## Estrutura

```
README.md          IA_REGISTRO.md     requirements.txt     pytest.ini     run_all.py
data/raw/          data/MANIFEST.txt   data/canal2_niveis_site.csv   data/canal3_boletim_sesa_2024.csv
src/               download.py, dados.py, markov.py, etapa1.py ... etapa8.py, canal2.py, canal3.py
tests/             test_markov.py, test_dados.py, test_etapa1.py, test_markov_e3.py, test_etapa3.py,
                   test_markov_e4.py, test_etapa4.py, test_markov_e5.py, test_etapa5.py,
                   test_canal2.py, test_canal3.py, test_etapa2.py, test_markov_e6.py, test_etapa6.py, test_etapa7.py,
                   test_etapa8.py, test_run_all.py
results/tabelas/   results/figuras/
relatorio/         fonte LaTeX do relatório (classe ifes8): main.tex, capitulos/, apendices/, referencias.bib;
                   tabelas/ gerada por gerar_tabelas.py a partir de results/; conferências com
                   verificar.py (páginas, pendências, figuras) e conferir_numeros.py (números × results/);
                   guia em relatorio/LEIA-ME.md
```

## Estado do trabalho

| Etapa | Situação |
|---|---|
| E1 funções (`src/dados.py`), auditoria, elegibilidade, gráficos e testes | concluída |
| E1 conferência nos Canais 2 e 3 (10 semanas por município; boletim da Sesa) | concluída (código, testes e resultados) |
| E2 (contagens por dois caminhos, P̂, erros-padrão, Laplace, mapas de calor) | concluída (código, testes e resultados) |
| E3 (π por três métodos, iterações, primitividade, Wielandt) | concluída (código, testes e resultados) |
| E4 (espectro, meia-vida, P^52 por duas vias, κ₁, curvas de decaimento) | concluída (código, testes e resultados) |
| E5 (permanência, histograma × geométrica, matriz M por dois caminhos, Kac, tempos empíricos) | concluída (código, testes e resultados) |
| E6 (nível 4 absorvente: N, t, desvio-padrão; B com absorventes {1, 4}; episódios com IC binomial; série de Neumann) | concluída (código, testes e resultados) |
| E7 (P̂ de 2015–2022 avaliada em 2023–2025; h = 1, 4, 8; Brier e log-score × persistência e climatologia) | concluída (código, testes e resultados) |
| E8 (a) sazonalidade no ES: G² por duas implementações, matriz anual; (b) Serra de 2ª ordem com 16 estados e BIC; (c) 26 municípios elegíveis × população | concluída (código, testes e resultados) |
| `run_all.py` (reprodução offline de todas as saídas) | concluído, com teste |
| Relatório (`relatorio/`, 20 páginas textuais) | concluído: 20 páginas textuais (da Introdução à Conclusão); uso de IA na redação declarado no Apêndice A |

## Conferências externas (Canais 2 e 3)

Esta é a parte do trabalho que depende de leitura manual, e por isso as leituras estão versionadas.

- **Canal 2** (`src/canal2.py`): 10 semanas sorteadas **para cada município** (resposta do professor em
  22/11/2026), com `numpy.random.default_rng(2026)`, Serra primeiro e depois Vitória, entre as semanas
  com nível registrado. O nível foi lido à mão na página de relatório de cada semana do InfoDengue
  (`info.dengue.mat.br/report/ES/<geocode>/<AAAASS>`) em 22/11/2026 e está em
  `data/canal2_niveis_site.csv` (cor do site: verde = 1, amarelo = 2, laranja = 3, vermelho = 4).
  Resultado: 20 de 20 semanas coincidem com os dados congelados. Divergências futuras, se houver,
  seriam explicadas por revisões retroativas e versão do modelo.
- **Canal 3** (`src/canal3.py`): ano escolhido, 2024. O 52º boletim da dengue da Sesa-ES não traz total
  anual por município (só o total do ES e a incidência de 4 semanas); os valores lidos do PDF, com o
  hash do arquivo, estão em `data/canal3_boletim_sesa_2024.csv`. Comparamos o total do ES (soma dos 78
  municípios na API) e a incidência de Serra nas SE 49 a 52; o total anual de Serra só existe na API.
  A coluna `casconf` da API vem zerada e `casprov` fica 31% abaixo do boletim: resultados mantidos e
  discutidos no relatório, sem escolher a coluna que "fecha melhor".

## Figuras e tabelas do relatório → arquivo que as gera

Numeração conforme o PDF da entrega (a mesma do Apêndice B do relatório). `python run_all.py` gera todos os arquivos abaixo.

| Item | Arquivo | Gerado por | No relatório |
|---|---|---|---|
| Auditoria dos 78 municípios (E1) | `results/e1_auditoria.csv` | `src/etapa1.py` | Seção 3.2 |
| Escolha e elegibilidade do 2º município (E1) | `results/tabelas/e1_segundo_municipio.csv` | `src/etapa1.py` | Capítulo 3 |
| Sequência de níveis de Serra (E1) | `results/figuras/e1_serie_serra.png` | `src/etapa1.py` | Figura 1 |
| Mapa de calor município × ano (E1) | `results/figuras/e1_mapa_calor.png` | `src/etapa1.py` | Figura 2 |
| Semanas por nível no ES e casos da API por ano (E1; mostra a anomalia de 2021) | `results/tabelas/e1_resumo_anual.csv` | `src/etapa1.py` | Seção 4.1 |
| Conferência do Canal 2: 20 semanas sorteadas e nível no site (E1) | `results/tabelas/e1_canal2_semanas.csv`, `results/tabelas/e1_canal2_conferencia.csv` | `src/canal2.py` (leitura manual em `data/canal2_niveis_site.csv`) | Tabela 10 (Apêndice D) |
| Canal 3: API × boletim da Sesa 2024 (E1) | `results/tabelas/e1_canal3_comparacao.csv` | `src/canal3.py` (valores do boletim em `data/canal3_boletim_sesa_2024.csv`) | Tabela 1 |
| Matrizes C, P̂, erros-padrão e P̂ suavizada (E2) | `results/tabelas/e2_matrizes.csv` | `src/etapa2.py` | Figura 3 |
| π com e sem Laplace e ‖π − π^(α)‖₁ (E2) | `results/tabelas/e2_pi_laplace.csv`, `results/tabelas/e2_resumo.csv` | `src/etapa2.py` | Seção 4.2 |
| Mapas de calor de P̂ e da P̂ suavizada (E2) | `results/figuras/e2_mapas_calor.png` | `src/etapa2.py` | Figura 3 |
| π por método, iterações e resíduos (E3) | `results/tabelas/e3_pi_metodos.csv` | `src/etapa3.py` | Tabela 2 |
| Resumo da E3: menor k, Wielandt, \|λ₂\|, discordância (E3) | `results/tabelas/e3_resumo.csv` | `src/etapa3.py` | Seção 4.3 |
| Convergência do método das potências em Serra (E3) | `results/figuras/e3_convergencia_serra.png` | `src/etapa3.py` | não incluída no relatório |
| Autovalores (parte real, imaginária, módulo) por território (E4) | `results/tabelas/e4_espectro.csv` | `src/etapa4.py` | Tabela 3 |
| Resumo da E4: \|λ₂\|, meia-vida, κ₁(V), diferença de P^52, traço e determinante (E4) | `results/tabelas/e4_resumo.csv` | `src/etapa4.py` | Tabela 3 |
| Decaimento de \|\|e_i P^n − π\|\|₁ com a reta C\|λ₂\|^n, Serra, Vitória e ES (E4) | `results/figuras/e4_decaimento_serra.png`, `e4_decaimento_vitoria.png`, `e4_decaimento_es.png` | `src/etapa4.py` | Figura 4 |
| Permanência do modelo × durações observadas sem censura (E5) | `results/tabelas/e5_permanencia.csv` | `src/etapa5.py` | Tabela 4 |
| Histograma do nível 4 × geométrica do modelo (E5) | `results/tabelas/e5_histograma_nivel4.csv`, `results/figuras/e5_hist_nivel4_serra.png`, `e5_hist_nivel4_vitoria.png`, `e5_hist_nivel4_es.png` | `src/etapa5.py` | Figura 5 |
| Matriz M de primeira passagem por sistemas 3×3 e por Z (E5) | `results/tabelas/e5_M.csv` | `src/etapa5.py` | Seção 4.5 |
| Resumo da E5: Kac, m14 e m41 do modelo × empíricos (E5) | `results/tabelas/e5_resumo.csv` | `src/etapa5.py` | Tabela 4 |
| Tempo até o primeiro vermelho: t, variância e desvio-padrão por três caminhos (E6) | `results/tabelas/e6_vermelho.csv` | `src/etapa6.py` | Tabela 5 |
| Matriz fundamental N pela inversa e pela série de Neumann (E6) | `results/tabelas/e6_N.csv`, `results/tabelas/e6_neumann.csv`, `results/figuras/e6_neumann.png` | `src/etapa6.py` | Seção 4.6 |
| Probabilidades de absorção B (E6) | `results/tabelas/e6_B.csv` | `src/etapa6.py` | Tabela 5 |
| Episódios 1→2 nos dados × B[2→4], com IC binomial de 95% (E6) | `results/tabelas/e6_episodios.csv`, `results/figuras/e6_B_empirico.png` | `src/etapa6.py` | Tabela 5 |
| Resumo das verificações da E6 | `results/tabelas/e6_resumo.csv` | `src/etapa6.py` | Seção 4.6 |
| Pontuações de Brier e logarítmica, horizonte × método (E7) | `results/tabelas/e7_pontuacoes.csv` | `src/etapa7.py` | Tabela 6 |
| P̂ e π do treino 2015–2022 (E7) | `results/tabelas/e7_P_treino.csv` | `src/etapa7.py` | Seção 4.7 |
| Previsão do nível 4 em 2024 com h = 4 × nível observado (E7) | `results/tabelas/e7_previsao_2024.csv`, `results/figuras/e7_previsao_2024.png` | `src/etapa7.py` | Figura 6 |
| Verificações da E7 (T por horizonte, soma das previsões, duas potências, última SE do treino) | `results/tabelas/e7_resumo.csv` | `src/etapa7.py` | Seção 4.7 |
| Contagens e P̂ das estações A (SE 1–26) e B (SE 27–53) e agregada, ES (E8a) | `results/tabelas/e8a_matrizes.csv` | `src/etapa8.py` | Seção 4.8 |
| Teste de homogeneidade: G² pela fórmula e por tabela de contingência, gl, quantil e p (E8a) | `results/tabelas/e8a_teste_G2.csv` | `src/etapa8.py` | Seção 4.8 |
| Matriz anual A = P̂_A²⁶ P̂_B²⁶ e estacionárias × π (E8a) | `results/tabelas/e8a_matriz_anual.csv` | `src/etapa8.py` | Seção 4.8 |
| Log-verossimilhanças, k, BIC e razão de verossimilhança, ordens 1 e 2, Serra (E8b) | `results/tabelas/e8b_bic.csv` | `src/etapa8.py` | Seção 4.8 |
| Matriz de 16 estados (X_{t−1}, X_t) de Serra (E8b) | `results/tabelas/e8b_matriz16.csv` | `src/etapa8.py` | Seção 4.8 |
| Estacionária dos 16 estados e marginais em X_t (E8b) | `results/tabelas/e8b_estacionaria.csv`, `results/tabelas/e8b_marginal.csv` | `src/etapa8.py` | Seção 4.8 |
| π₄, \|λ₂\| e m₁₄ dos municípios elegíveis, com população (E8c) | `results/tabelas/e8c_municipios.csv` | `src/etapa8.py` | Figura 7 |
| Dez maiores π₄ e seus números de transições (E8c) | `results/tabelas/e8c_top10.csv` | `src/etapa8.py` | Tabela 7 |
| π₄ × população do Censo 2022, Serra e Vitória destacados (E8c) | `results/figuras/e8c_pi4_populacao.png` | `src/etapa8.py` | Figura 7 |
| Resumo das verificações da E8 | `results/tabelas/e8_resumo.csv` | `src/etapa8.py` | Seção 4.8 |

## Uso de IA

Declaração completa em `IA_REGISTRO.md` e no Apêndice A do relatório.