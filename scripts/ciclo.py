#!/usr/bin/env python3
"""
Grava dados/ciclo.json, a análise "Ciclo econômico do Brasil": o painel de
fases (Nível x Impulso, com notas -1/0/+1 por indicador) e o teste de
Markov-Switching sobre ele, no formato do motor do FtM Análises.

    python3 scripts/ciclo.py              (usa o cache dados/.cache-ciclo.csv)
    python3 scripts/ciclo.py --atualizar  (baixa BCB, Focus, IBGE e relê a FGV)

Também grava dados/ciclo-resultados.csv (todas as séries, z-scores, notas e
fases, mês a mês). Os pesos ficam em config_pesos.json, nunca no código.
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dados_ciclo import coletar  # noqa: E402
from modelo_ciclo import CODACE_RECESSOES, INDICADORES, rodar  # noqa: E402
from ms_ciclo import calcular  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "dados" / "ciclo.json"
INICIO = "2012-01"
FONTE = "Banco Central (SGS e Focus), IBGE (PIM-PF e PMC), FGV IBRE (Sondagens), CODACE e FtM"

# paleta para daltônicos, na ordem do FtM
AZUL, VERMELHO, VERDE, AZUL_ESCURO, AZUL_CLARO = "#4F81BD", "#C0504D", "#9BBB59", "#1F497D", "#8EB4E3"
AMARELO, BRANCO, CINZA = "#FFFF00", "#FFFFFF", "#8a8a86"
# amarelo fica de fora: grita em área grande, e a desaceleração ocupa anos seguidos
COR_FASE = {"Expansão": VERDE, "Desaceleração": AZUL_CLARO, "Recessão": VERMELHO, "Recuperação": AZUL}
ROT_FASE = {"Expansão": "Exp", "Desaceleração": "Desac", "Recessão": "Rec", "Recuperação": "Recup"}
COR_BLOCO = {"Crédito e moeda": AZUL, "Expectativas": VERMELHO, "Setores sensíveis": VERDE, "Defensivos": AZUL_CLARO}
ROTULO = {  # nomes na tela, sem abreviação
    "juros_pj_livre_inv": "Juros do crédito livre a empresas (sinal invertido)",
    "juro_real_ex_ante_inv": "Juro real ex-ante (sinal invertido)",
}
MESES = "jan fev mar abr mai jun jul ago set out nov dez".split()


def mes(t) -> str:
    t = pd.Timestamp(t)
    return "%s/%d" % (MESES[t.month - 1], t.year)


def br(v, casas=1, sinal=False) -> str:
    s = ("%+.*f" if sinal else "%.*f") % (casas, v)
    return s.replace(".", ",")


def serie(nome, cor, s: pd.Series, casas=2, **extra) -> dict:
    s = s[s.index >= INICIO].dropna()
    return dict(nome=nome, cor=cor, dados=[["%d-%02d" % (t.year, t.month), round(float(v), casas)] for t, v in s.items()],
                **extra)


def trechos(fase: pd.Series) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Meses seguidos na mesma fase: [(fase, de, até)]."""
    f = fase[(fase.index >= INICIO) & (fase != "")]
    out = []
    for t, v in f.items():
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1], t)
        else:
            out.append((v, t, t))
    return out


def chave(t) -> str:
    return "%d-%02d" % (pd.Timestamp(t).year, pd.Timestamp(t).month)


def main():
    cfg = json.loads((RAIZ / "config_pesos.json").read_text(encoding="utf-8"))
    pesos = cfg["pesos_impulso"]
    df = rodar(coletar(atualizar="--atualizar" in sys.argv), cfg)
    df[df.index >= INICIO + "-01"].to_csv(RAIZ / "dados" / "ciclo-resultados.csv", index_label="data", float_format="%.4f")
    print("Markov-Switching em tempo real (reestimado mês a mês)...")
    ms = calcular(df, cfg)

    codace = [dict(de=a[:7], ate=b[:7]) for a, b in CODACE_RECESSOES]
    fases = trechos(df["fase"])
    sombras_fase = [dict(de=chave(a), ate=chave(b), cor=COR_FASE[f], rot=ROT_FASE[f]) for f, a, b in fases]

    val = df[df["fase"] != ""]
    u, tu = val.iloc[-1], val.index[-1]
    fase_atual, desde = fases[-1][0], fases[-1][1]
    nivel, imp = float(u["nivel_ibcbr_pct"]), float(u["impulso_total"])
    p_imp, p_fat = ms["p_impulso"].dropna(), ms["p_fator"].dropna()
    prelim = bool(u["preliminar"])
    print("  %s: %s desde %s | nível %+.2f%% | impulso %+.2f | P(fraco) impulso %.0f%% (%s), fator %.0f%% (%s)%s"
          % (chave(tu), fase_atual, chave(desde), nivel, imp, 100 * p_imp.iloc[-1], chave(p_imp.index[-1]),
             100 * p_fat.iloc[-1], chave(p_fat.index[-1]), " [nível preliminar]" if prelim else ""))

    # ------------------------------------------------------------- tabelas
    cor_nota = {1.0: VERDE, -1.0: VERMELHO}
    onde = dict(
        id="ciclo-onde-estamos", tipo="tabela", titulo="Fase do ciclo econômico do Brasil",
        subtitulo="leitura do painel em %s%s" % (mes(tu), "; nível repetido do último IBC-Br divulgado" if prelim else ""),
        fonte=FONTE,
        colunas=[{"rot": "Medida"}, {"rot": "Valor", "num": True}, {"rot": "Leitura"}],
        linhas=[
            [{"t": "Nível", "forte": True}, {"t": br(nivel, 2, True) + "%", "cor": VERDE if nivel >= 0 else VERMELHO},
             {"t": "IBC-Br %s da média de 24 meses" % ("acima" if nivel >= 0 else "abaixo")}],
            [{"t": "Impulso", "forte": True}, {"t": br(imp, 2, True), "cor": VERDE if imp > 0 else VERMELHO},
             {"t": "média ponderada das notas, de -1 a +1"}],
            [{"t": "Fase", "forte": True}, {"t": ""}, {"t": "%s desde %s" % (fase_atual, mes(desde)), "forte": True}],
            [{"t": "Markov-Switching sobre o impulso", "forte": True}, {"t": br(100 * p_imp.iloc[-1], 0) + "%"},
             {"t": "probabilidade de regime fraco em %s" % mes(p_imp.index[-1])}],
            [{"t": "Markov-Switching sobre a atividade", "forte": True}, {"t": br(100 * p_fat.iloc[-1], 0) + "%"},
             {"t": "probabilidade de regime fraco em %s" % mes(p_fat.index[-1])}],
        ])

    linhas = []
    for k, (_, _, _, bloco, rot) in INDICADORES.items():
        n = df[f"nota_{k}"].dropna()
        t = n.index[-1]
        z = float(df.loc[t, f"z_{k}"])
        linhas.append([{"t": ROTULO.get(k, rot.replace(" (inv.)", "")), "forte": True}, {"t": bloco}, {"t": mes(t)},
                       {"t": br(z, 2, True)},
                       {"t": br(n.iloc[-1], 0, True) if n.iloc[-1] else "0", "cor": cor_nota.get(float(n.iloc[-1]))},
                       {"t": str(pesos.get(k, 0))}])
    notas = dict(id="ciclo-notas", tipo="tabela", titulo="Notas dos indicadores do painel",
                 subtitulo="último mês divulgado de cada um; distância da média histórica em desvios-padrão; "
                           "nota +1 acima de +0,5, -1 abaixo de -0,5",
                 fonte=FONTE,
                 colunas=[{"rot": "Indicador"}, {"rot": "Bloco"}, {"rot": "Mês"}, {"rot": "Distância", "num": True},
                          {"rot": "Nota", "num": True}, {"rot": "Peso", "num": True}],
                 linhas=linhas)

    comp = ms["comparacao"]
    MEDIDAS = [
        ("auc_recessao_mesmo_mes", "Separação dos meses de recessão (AUC, 1 = perfeita)", 2, 1),
        ("auc_recessao_3m_a_frente", "Separação 3 meses antes (AUC)", 2, 1),
        ("recessao_codace_lida_como_recessao_ou_desacel", "Meses de recessão lidos como recessão ou desaceleração", 0, 100),
        ("recessao_codace_lida_como_recessao", "Meses de recessão lidos como recessão", 0, 100),
        ("falso_alarme_recessao_fora_do_codace", "Falso alarme: recessão fora das datas", 1, 100),
        ("trocas_de_fase", "Trocas de fase", 0, 1),
        ("antecedencia_meses_2014", "Antecedência do sinal em 2014, em meses", 0, 1),
        ("antecedencia_meses_2020", "Antecedência do sinal em 2020, em meses", 0, 1),
        ("corr_impulso_cresc_6m_a_frente", "Correlação com o IBC-Br 6 meses à frente", 2, 1),
    ]

    def cel(v, casas, mult, pct):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return {"t": "n.d."}
        return {"t": br(v * mult, casas) + ("%" if pct else "")}
    teste = dict(id="ciclo-teste-codace", tipo="tabela", titulo="Painel e Markov-Switching contra as recessões do CODACE",
                 subtitulo="de jan/2012 a %s; Markov-Switching reestimado mês a mês com os dados de cada data" % mes(tu),
                 fonte="CODACE (FGV IBRE) e FtM",
                 colunas=[{"rot": "Medida"}, {"rot": "Painel", "num": True},
                          {"rot": "MS sobre o impulso", "num": True}, {"rot": "MS sobre a atividade", "num": True}],
                 linhas=[[{"t": rot, "forte": True}] + [cel(comp[m][k], c, mult, mult == 100)
                                                         for m in ("painel", "ms_impulso", "ms_fator")]
                         for k, rot, c, mult in MEDIDAS])

    # ------------------------------------------------------------- gráficos
    g_fases = dict(id="ciclo-ibcbr-fases", titulo="IBC-Br e as fases do ciclo",
                   subtitulo="índice com ajuste sazonal; faixas = fase do painel (Exp, Desac, Rec, Recup) "
                             "ou recessões do CODACE",
                   unidade="ind", eixo={"zero": False}, fonte=FONTE,
                   series=[serie("IBC-Br", BRANCO, df["ibc_br"], 2, largura=5, rotulo=True),
                           serie("Média de 24 meses", CINZA, df["ibc_br_mm24"], 2, traco="pontilhado", largura=3)],
                   variantes=[{"rot": "Fases do painel", "sombras": sombras_fase},
                              {"rot": "Recessões do CODACE", "sombras": codace}])
    g_ni = dict(id="ciclo-nivel-impulso", titulo="Nível e impulso do painel",
                subtitulo="nível: IBC-Br contra a média de 24 meses, em %; impulso: média das notas, de -1 a +1 "
                          "(eixo da direita); faixas cinza = recessões do CODACE",
                unidade="%", unidade2="pts", sombras=codace, fonte=FONTE,
                series=[serie("Nível", AZUL, df["nivel_ibcbr_pct"], 2, largura=3, rotulo=True),
                        serie("Impulso", BRANCO, df["impulso_total"], 2, largura=4, rotulo=True, dir=True, unidade="pts")])

    blocos = []
    for bloco, cor in COR_BLOCO.items():
        ks = [k for k, v in INDICADORES.items() if v[3] == bloco and pesos.get(k, 0) > 0]
        if not ks:
            continue
        w = pd.Series({k: float(pesos[k]) for k in ks})
        sub = df[[f"nota_{k}" for k in ks]].set_axis(ks, axis=1)
        b = (sub.mul(w).sum(axis=1, min_count=1) / sub.notna().mul(w).sum(axis=1)).rolling(3, min_periods=1).mean()
        blocos.append(serie(bloco, cor, b, 2, largura=3))
    g_blocos = dict(id="ciclo-impulso-blocos", titulo="Impulso do painel por bloco de indicadores",
                    subtitulo="média das notas, de -1 a +1; blocos em média de 3 meses; faixas cinza = recessões do CODACE",
                    unidade="pts", sombras=codace, selecao=True, fonte=FONTE,
                    series=[serie("Impulso total", BRANCO, df["impulso_total"], 2, largura=5, rotulo=True)] + blocos)

    real12 = lambda c: (np.log(df[c].rolling(3).mean()) - np.log(df[c].rolling(3).mean().shift(12))) * 100  # noqa: E731
    g_dir = dict(id="ciclo-credito-direcionado", titulo="Concessões de crédito livre e direcionado",
                 subtitulo="participação do direcionado nas concessões, em %, média de 3 meses; ou variação real em "
                           "12 meses da média de 3 meses, deflacionada pelo IPCA",
                 unidade="%", sombras=codace, fonte="Banco Central (SGS 20631, 20634, 20685 e 433), CODACE e FtM",
                 variantes=[
                     {"rot": "Participação do direcionado",
                      "series": [serie("Direcionado / total", BRANCO, df["prop_direcionado_pct"].rolling(3).mean(), 1,
                                       largura=5, rotulo=True)]},
                     {"rot": "Variação real",
                      "series": [serie("Livre", AZUL, real12("conc_livre_real"), 1, largura=4, rotulo=True),
                                 serie("Direcionado", VERMELHO, real12("conc_dir_real"), 1, largura=4, rotulo=True)]}])

    var_ind = []
    for k, (_, _, _, bloco, rot) in INDICADORES.items():
        z = df[f"z_{k}"]
        zona = [[chave(t), -0.5, 0.5] for t in z[(z.index >= INICIO + "-01")].dropna().index]
        var_ind.append({"rot": ROTULO.get(k, rot.replace(" (inv.)", "")),
                        "series": [dict(nome="Zona neutra (nota 0)", cor=CINZA, tipo="faixa", opacidade=0.3,
                                        dados=zona, legenda=False),
                                   serie("Distância da média", BRANCO, z.clip(-4, 4), 2, largura=4, rotulo=True)]})
    g_ind = dict(id="ciclo-indicadores", titulo="Indicadores do painel contra a própria média",
                 subtitulo="distância da média histórica em desvios-padrão, cortada em ±4; faixa cinza clara = zona "
                           "neutra, de -0,5 a +0,5; faixas de fundo = recessões do CODACE",
                 unidade="pts", sombras=codace, fonte=FONTE, variantes=var_ind)

    g_ms = dict(id="ciclo-markov-switching", titulo="Probabilidade de regime fraco pelo Markov-Switching",
                subtitulo="em %; filtrada, com o modelo reestimado a cada mês só com os dados até ali; "
                          "faixas cinza = recessões do CODACE",
                unidade="%", eixo={"max": 100}, sombras=codace, fonte=FONTE,
                series=[serie("Sobre o impulso", VERMELHO, 100 * p_imp, 1, largura=4, rotulo=True),
                        serie("Sobre a atividade", AZUL, 100 * p_fat, 1, largura=4, rotulo=True)])

    # ------------------------------------------------------------- texto
    fontes_ms = [
        {"id": "chauvet", "rot": "Chauvet, A Monthly Indicator of Brazilian GDP (Brazilian Review of Econometrics, 2001)",
         "url": "https://periodicos.fgv.br/bre/article/view/3191"},
        {"id": "mendes", "rot": "Mendes, Caldeira e Moura, Duration-dependent Markov-switching model (Economics Bulletin, 2019)",
         "url": "https://www.accessecon.com/Pubs/EB/2019/Volume39/EB-19-V39-I1-P68.pdf"}]
    fontes_codace = [{"id": "codace", "rot": "Blog do IBRE, Datação dos ciclos econômicos brasileiros de 1970 a 2023 (2024)",
                      "url": "https://blogdoibre.fgv.br/posts/datacao-dos-ciclos-economicos-brasileiros-de-1970-2023"}]
    secoes = [
        dict(titulo="Onde estamos", graficos=[onde, notas], texto=(
            "O painel responde duas perguntas. O nível diz se o IBC-Br está acima ou abaixo da própria média de 24 "
            "meses. O impulso diz se os indicadores que costumam mudar antes da atividade estão melhores ou piores "
            "que o normal deles.\n\n"
            "Cada indicador vira uma nota: +1 quando está mais de meio desvio-padrão acima da própria média "
            "histórica, -1 quando está mais de meio abaixo e 0 no meio. O impulso é a média das notas, com os pesos "
            "de config_pesos.json, e a média usa só os indicadores já divulgados no mês.")),
        dict(titulo="As fases do ciclo", graficos=[g_fases], texto=(
            "As fases saem do cruzamento das duas respostas. Nível e impulso positivos dão expansão; nível positivo "
            "com impulso negativo, desaceleração; os dois negativos, recessão; nível negativo com impulso positivo, "
            "recuperação. A fase só muda depois de dois meses seguidos com a nova leitura.")),
        dict(titulo="", graficos=[g_ni], texto=(
            "O impulso costuma virar antes do nível. Em 2014, ficou negativo de forma sustentada %s meses antes do "
            "início da recessão datada pelo CODACE." % comp["painel"]["antecedencia_meses_2014"])),
        dict(titulo="O impulso", graficos=[g_blocos], texto=(
            "Os blocos mostram de onde vem o sinal: crédito e moeda, expectativas da FGV, setores sensíveis a juros "
            "e setores defensivos.")),
        dict(titulo="", graficos=[g_dir], texto=(
            "A participação do crédito direcionado mostra quanto do crédito novo segue regras próprias de taxa, como "
            "o imobiliário e o rural. A variação real compara a média de 3 meses com a do mesmo período do ano "
            "anterior, o que tira o efeito de dezembro.")),
        dict(titulo="Os indicadores, um a um", graficos=[g_ind], texto=(
            "Séries sem ajuste sazonal (concessões, M1 e veículos) entram pela variação real em 12 meses da média de "
            "3 meses. As dessazonalizadas (produção industrial e varejo) entram pela média de 3 meses contra os 3 "
            "anteriores, anualizada; juros e confiança, pela mudança em 12 meses.\n\n"
            "A média e o desvio-padrão de cada indicador usam só os dados até o mês avaliado. Juros entram com o "
            "sinal invertido: juro subindo vale -1.")),
        dict(titulo="Markov-Switching", graficos=[g_ms], fontes=fontes_ms, texto=(
            "O Markov-Switching supõe que a economia alterna entre dois regimes, um normal e um fraco, e estima a "
            "probabilidade de estar no fraco a cada mês. Aqui ele é reestimado a cada mês só com os dados "
            "disponíveis até ali.\n\n"
            "Sobre o impulso, ele usa a média das distâncias dos 14 indicadores. Sobre a atividade, usa um fator "
            "comum de IBC-Br, produção industrial e varejo, com os meses da pandemia isolados, numa versão "
            "simplificada do modelo de Chauvet (2001). Acima de 50%, o modelo lê regime fraco.")),
        dict(titulo="O teste contra o CODACE", graficos=[teste], fontes=fontes_codace, texto=(
            "O gabarito são as recessões do CODACE, do 2º trimestre de 2014 ao 4º de 2016 e do 1º ao 2º de 2020. "
            "Com só duas recessões na amostra, as diferenças entre os modelos são indicativas.")),
        dict(titulo="Limitações", graficos=[], texto=(
            "Choques de fora da economia, como a pandemia, não são antecipados por nenhum indicador. Estímulo fiscal "
            "e safra agrícola sustentam a atividade sem aparecer no impulso, como em 2022 e 2023.\n\n"
            "O IBC-Br é revisado depois de publicado, e o teste usa a série de hoje. O último mês é preliminar, "
            "porque produção industrial e varejo saem depois do crédito e da confiança. A Pesquisa Trimestral de "
            "Condições de Crédito do BC não entra no cálculo; serve para revisar os pesos a cada trimestre.")),
    ]

    doc = dict(atualizado=datetime.date.today().isoformat(), referencia=chave(tu), formato="artigo",
               assunto="Ciclo econômico do Brasil", grupo="O Ciclo Econômico", fonte=FONTE,
               apresentacao=("Painel mensal que classifica a fase do ciclo econômico brasileiro a partir de 14 "
                             "indicadores de crédito, juros, confiança e atividade, com um teste de Markov-Switching "
                             "sobre ele. Em %s, a leitura é %s: o IBC-Br está %s%% %s da média de 24 meses e o "
                             "impulso dos indicadores está em %s."
                             % (mes(tu), fase_atual.lower(), br(abs(nivel), 2), "acima" if nivel >= 0 else "abaixo",
                                br(imp, 2, True))),
               secoes=secoes)
    txt = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if "—" in txt:
        raise SystemExit("travessão em texto visível")
    SAIDA.write_text(txt + "\n", encoding="utf-8")
    print("gravado", SAIDA, "referência", chave(tu))


if __name__ == "__main__":
    main()
