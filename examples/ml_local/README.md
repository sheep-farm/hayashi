# Projeto exemplo: ML local no Hayashi 0.3.0

Exemplo autocontido que usa dois plugins first-party do Hayashi no mesmo script:

- **`ml`** (`hay-ml`) — embeddings locais, MLP pure Rust e KNN apoiado na crate
  de terceiros `smartcore`;
- **`greeners`** — linha de base econométrica (`logit`) sem sair do binário.

Não há rede, ficheiros de modelo externos, Python obrigatório nem `.so`.
O único gerador auxiliar (`data/gen.py`) usa apenas a biblioteca padrão do
Python para criar um CSV sintético determinístico; os CSV já estão incluídos.

## Estrutura

```text
examples/ml_local/
├── README.md
├── run.sh
├── main.hay
└── data/
    ├── gen.py
    ├── train.csv
    └── test.csv
```

## Executar

Do diretório raiz do repositório:

```bash
./examples/ml_local/run.sh
```

ou diretamente:

```bash
target/debug/hay examples/ml_local/main.hay
```

(ou `hay ...` se o binário instalado já incluir o plugin `ml`/versão atual).

Para regenerar os dados:

```bash
python3 examples/ml_local/data/gen.py
```

## O que o script faz

1. Carrega `train.csv` (120 linhas) e `test.csv` (40 linhas) — risco de crédito
   sintético com `age`, `income`, `debt_ratio`, `notes` e `default`.
2. Gera embeddings dos textos de `notes` com `ml::embed_table` e junta-os às
   features numéricas.
3. Treina um **KNN** (`smartcore`) sobre os embeddings e avalia no conjunto de
   teste.
4. Treina um **MLP** local determinístico sobre features numéricas + embeddings
   e avalia no conjunto de teste.
5. Treina um **logit** do Greeners sobre as features numéricas e mostra a
   linha de base econométrica.
6. Mostra similaridade de cosseno entre textos e algumas previsões individuais.

Saída esperada (aproximada; determinística):

```text
KNN backend:
smartcore
KNN test accuracy:
0.875
MLP test accuracy:
0.9
Greeners logit train accuracy:
0.7583...
```

O exemplo demonstra a fronteira de domínios: `ml` não depende de Greeners,
Greeners não depende de `ml`, e o script Hayashi compõe os dois através de
tabelas e valores neutros.
