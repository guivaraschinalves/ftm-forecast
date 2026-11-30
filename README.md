# FtM Forecast

Modelos de ciclo e de previsão da economia brasileira, com os gráficos
desenhados no navegador, sem build: `index.html` + `app.js` + `styles.css` e um
arquivo de dados por assunto em `dados/`.

O motor de desenho é uma **cópia** do [ftm-analises](https://github.com/guivaraschinalves/ftm-analises)
(que por sua vez copia o do ftm-dados): tema escuro, paleta para daltônicos,
Inter, logo do FtM, faixas de fundo (`sombras`), tabelas e downloads em PNG,
JPG, PDF, SVG e CSV. Aqui ele só mudou em três pontos: o repositório dos
comentários (`REPO`), o prefixo das preferências no navegador
(`ftm_forecast_`) e a lista de arquivos, que vem do `data-fontes` do
`index.html`. Mudança de desenho feita lá tem de ser copiada para cá.

| Assunto | Dados | De onde vêm |
|---|---|---|
| **Ciclo econômico do Brasil** | `dados/ciclo.json` (e `dados/ciclo-resultados.csv`, mês a mês) | BCB/SGS: concessões totais `20631`, livres `20634`, direcionadas `20685`, livres PF `20662`, juros do crédito livre PJ `20718`, M1 `27788`, IBC-Br dessazonalizado `24364`, IPCA `433`, Selic `4189`, vendas de veículos `7389`; Focus (IPCA 12 meses à frente, suavizada, API Olinda); IBGE/SIDRA: PIM-PF por grandes categorias (tabela `8887`, variável `12607`) e PMC (tabela `8880`, variável `7170`); FGV IBRE (Sondagens do Consumidor e Empresarial, exportações do FGV Dados lidas do clone local do ftm-dados); recessões do CODACE (Blog do IBRE, 2024); `scripts/ciclo.py`, rodado à mão |

## Como rodar

```bash
pip install -r requirements.txt
python3 scripts/ciclo.py              # usa o cache dados/.cache-ciclo.csv
python3 scripts/ciclo.py --atualizar  # baixa tudo de novo
python3 -m http.server                # e abrir http://localhost:8000
```

As séries da FGV vêm das planilhas `xgvxConsulta*.xls` que ficam em
`ftm-dados/dados`, pelo leitor do próprio ftm-dados (`scripts/confianca.py`).
O script procura o clone em `~/projetos/ftm-dados`, ou no caminho da variável
`FTM_DADOS`. Sem ele, o `--atualizar` falha; o cache continua servindo.

Diferente dos scripts do ftm-dados, estes usam pandas, numpy e statsmodels.
Por isso rodam à mão, não na Action.

## O painel

Duas perguntas por mês:

- **Nível**: o IBC-Br está acima ou abaixo da própria média de 24 meses?
- **Impulso**: os 14 indicadores que costumam mudar antes da atividade estão
  melhores ou piores que o normal deles?

Cada indicador vira um sinal sem sazonalidade: as séries sem ajuste sazonal
(concessões, M1, veículos) pela variação real em 12 meses da média de 3 meses;
as dessazonalizadas (PIM-PF, PMC) pela média de 3 meses contra os 3 anteriores,
anualizada; juros e confiança pela mudança em 12 meses. O sinal é comparado
com a própria média e desvio-padrão **só do passado** (janela expansiva) e
vira nota: +1 acima de +0,5 desvio, -1 abaixo de -0,5, 0 no meio. Juros
entram com sinal invertido.

O impulso é a média ponderada das notas já divulgadas no mês, com os pesos
(0 a 3) de [`config_pesos.json`](config_pesos.json). A linha de base usa peso 1
em tudo; peso muda no arquivo, nunca no código.

| | Impulso + | Impulso - |
|---|---|---|
| **Nível +** | Expansão | Desaceleração |
| **Nível -** | Recuperação | Recessão |

A fase só muda depois de **2 meses seguidos** com a nova leitura. Nos meses em
que o IBC-Br ainda não saiu, o nível repete o último (até 2 meses) e a leitura
é marcada como preliminar.

## O Markov-Switching

`scripts/ms_ciclo.py`: dois modelos de 2 regimes em que só a média troca
(variância constante), **reestimados a cada mês só com os dados até ali**:

- **sobre o impulso**: a média dos z-scores dos 14 indicadores (cortados em ±3);
- **sobre a atividade**: 1º componente principal do crescimento de IBC-Br,
  PIM duráveis, bens de capital, não duráveis e PMC, com dummies para
  mar-ago/2020. É uma versão simplificada, em dois passos, do MS-DFM de
  Chauvet (2001).

Com a variância trocando de regime, o modelo separava meses calmos de meses
turbulentos (2008, 2020) e perdia a recessão longa de 2014-2016; por isso ela
ficou constante.

## O teste contra o CODACE

`scripts/avaliacao.py` compara as versões de jan/2012 em diante com as
recessões do CODACE (2T2014-4T2016 e 1T2020-2T2020): AUC, meses de recessão
lidos como recessão ou desaceleração, falso alarme, trocas de fase e
antecedência. O resultado sai na tabela do fim da página. Com duas recessões
na amostra, os cortes foram escolhidos pela lógica antes de rodar, não
ajustados até o número ficar bonito.

Decisões que o teste tomou: o nível pela média de 24 meses e não pelo filtro
HP unilateral (que dava 27% de falso alarme contra 3% a 7%); confiança da FGV
pela mudança em 12 meses e não pelo nível.

## Limitações

- Choques de fora da economia (a pandemia) não são antecipados.
- Estímulo fiscal e safra sustentam a atividade sem aparecer no impulso
  (2022-2023).
- O IBC-Br é revisado; o teste usa a série de hoje, não a da época.
- A PTC (Pesquisa Trimestral de Condições de Crédito) não entra no cálculo;
  serve para revisar os pesos a cada trimestre.
