# Exemplo: pesquisa operacional no Hayashi 0.3.0

Exemplo autocontido que usa o plugin first-party **`optim`** do Hayashi. Todos
os dados estão no próprio script; não há rede, ficheiros externos, Python nem
`.so`.

## Estrutura

```text
examples/optim_planning/
├── README.md
├── run.sh
└── main.hay
```

## Executar

Do diretório raiz do repositório:

```bash
./examples/optim_planning/run.sh
```

ou diretamente:

```bash
target/debug/hay examples/optim_planning/main.hay
```

## O que o script demonstra

1. **`optim::transport`** — plano de transporte de custo mínimo entre dois
   armazéns e três lojas, com nomes de origem/destino e tabela de embarques.
2. **`optim::knapsack`** — seleção 0/1 de projetos dentro de um orçamento.
3. **`optim::assignment`** — atribuição retangular (dois analistas, três
   tarefas) via algoritmo húngaro.
4. **`optim::cpm`** — caminho crítico, folgas e makespan de um projeto.
5. **`optim::qp`** — minimização quadrática convexa com restrição linear,
   resolvida pelo Clarabel em Rust puro.
6. **`optim::info`** — metadados do plugin e backends pure-Rust disponíveis.

Os resultados são valores neutros (dicts, arrays e tabelas Arrow) que podem
ser reutilizados por outros plugins e ferramentas do Hayashi.
