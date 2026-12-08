# Relatório: guia

Relatório do Trabalho Prático A (Vigilância em Estados), no template oficial do Ifes
(classe `ifes8` v20210901, baseada no abnTeX2), como pede a Seção 10 do enunciado.
A classe está incluída nesta pasta (`ifes8.cls`, licença LPPL 1.3c), então o projeto compila sem
baixar nada.

**Estado (04/12/2026):** texto completo, redigido com IA (Claude Opus 5.5) a partir de `results/`,
declarado no Apêndice A. Falta a revisão dos dois autores (ver "Antes de entregar").

## Como compilar

**No computador** (com uma distribuição LaTeX que tenha o abnTeX2, por exemplo MiKTeX ou TeX Live):

```powershell
cd relatorio
python gerar_tabelas.py      # tabelas LaTeX a partir de results/ (rodar depois de python run_all.py)
latexmk -pdf main.tex
python verificar.py          # páginas textuais (15 a 20), pendências e figuras
python conferir_numeros.py   # cada número decimal do texto confere com results/
```

**No Overleaf** (mais simples, sem instalar nada):

1. Na pasta `relatorio/`, rode `python preparar_overleaf.py`. Ele gera `relatorio_overleaf.zip`
   com os textos, as tabelas geradas e as figuras de `results/figuras/`.
2. No Overleaf: *New Project* → *Upload Project* → escolha o zip.
3. Menu → *Compiler*: pdfLaTeX; *Main document*: `main.tex`.
4. Para os dois revisarem juntos: *Share* → convide o colega pelo e-mail.

Se editarem no Overleaf, copiem os `.tex` de volta para o repositório antes da entrega (*Menu → Download → Source*).

## Estrutura

| Arquivo | Parte |
|---|---|
| `pretextuais/resumo.tex`, `abstract.tex`, `siglas.tex` | Resumo, abstract e lista de siglas (não contam páginas) |
| `capitulos/1-introducao.tex` a `6-conclusao.tex` | Capítulos 1 a 6 (contam páginas) |
| `tabelas/*.tex` | Tabelas geradas por `gerar_tabelas.py` a partir de `results/tabelas/` (não editar à mão) |
| `referencias.bib` | Referências (ABNT); todas as fontes web com data de acesso |
| `apendices/A-uso-de-ia.tex` | Apêndice A: declaração de IA e termo assinado |
| `apendices/B-comando-artefato.tex` | Apêndice B: comando → artefato → onde aparece no relatório |
| `apendices/C-contribuicoes.tex` | Apêndice C: contribuição de cada integrante |

## Páginas (limite: 15 a 20 textuais)

A versão de 04/12 tem **20 páginas textuais** (Introdução na p. 7, Conclusão na p. 26). Cada capítulo
começa em página nova, então o que importa é a última página de cada capítulo: hoje sobram poucas
linhas no fim do Capítulo 2 (p. 12) e cerca de meia página no fim do Capítulo 4 (p. 23). Ao revisar,
**não acrescentem texto sem tirar outro do mesmo capítulo**, e rodem `python verificar.py` depois de
cada mudança. Não diminuam fonte nem margens: o template fixa a formatação.

## Convenções

- Todo número do texto vem de `results/` (`conferir_numeros.py` confere os decimais); as tabelas
  saem de `gerar_tabelas.py`. Se um resultado mudar, rodar `run_all.py`, `gerar_tabelas.py` e compilar.
- Toda figura e tabela é citada no texto antes de aparecer, com título, número e `\fonte{...}`.
- Matrizes com no máximo 6 casas decimais; equações numeradas; texto impessoal; sem travessões.
- `\pendente{...}` não deve aparecer no PDF final (`verificar.py` conta).

## Antes de entregar

1. Cada autor lê o relatório inteiro e **refaz no papel as cinco demonstrações** do Capítulo 2 (a
   arguição pode pedir qualquer uma).
2. Cada autor confere o próprio parágrafo do Apêndice C e as próprias linhas do Apêndice A; o autor B
   completa os campos entre colchetes da parte dele no `IA_REGISTRO.md`.
3. Abrir cada link das referências (a regra 5 da Seção 10 exige consulta ao original).
4. `python verificar.py` e `python conferir_numeros.py` sem erros; assinar o termo do Apêndice A.
5. Nome do PDF: `AL-2026-2-TemaA-20232bsi0484-20241bsi0297.pdf`.
6. Commit final, tag `entrega-final` (`git tag entrega-final` e `git push origin entrega-final`) e envio.
