# BRKGAs cooperativos em OpenMP e MPI

Trabalho de Programação Concorrente e Distribuída, Engenharia de Computação, UNIFESP. A pergunta experimental é quantas avaliações de escalonamentos MM-SDCO cabem no mesmo orçamento de tempo quando os trabalhadores cooperam por memória compartilhada ou por mensagens.

## Como executar no Ubuntu ou WSL2

A partir da raiz do repositório, na branch `comparacao-openmp-mpi`, execute como usuário comum.

```bash
sudo apt update
sudo apt install build-essential openmpi-bin libopenmpi-dev python3-matplotlib
./openmp_vs_mpi/build.sh

# Teste curto, com uma população por trabalhador
./openmp_vs_mpi/bin/openmp instances/100_5_v2.txt 2 2 2026
mpirun --oversubscribe --bind-to none -np 3 ./openmp_vs_mpi/bin/mpi instances/100_5_v2.txt 2 2 2026

# Campanha de apresentação, no i7-9700K
/usr/bin/python3 openmp_vs_mpi/experiment.py --output openmp_vs_mpi/results/i7_30s
```

Os quatro argumentos dos binários são o caminho da instância, o número de BRKGAs, os segundos de busca e a semente. O build usa C++20 e `-O3` em ambos. Só o executável OpenMP usa `-fopenmp`. Os binários leem o arquivo de parâmetros do checkout usado na compilação. Cada execução imprime uma linha JSON.

Por padrão, o script executa as instâncias de 100 e 300 produtos com cinco máquinas, 1, 2, 4, 6, 7 e 8 trabalhadores, nas duas implementações, com três repetições de 30 segundos. São 72 execuções sequenciais e pelo menos 36 minutos de busca. Evite outras cargas de trabalho durante a medição. No WSL2, confira em `machine.json` quantas CPUs a VM disponibilizou.

Este exemplo reduz a duração e usa três contagens de trabalhadores.

```bash
/usr/bin/python3 openmp_vs_mpi/experiment.py \
    --instances 100_5_v2.txt 300_5_v2.txt --workers 1 7 8 \
    --seconds 5 --repetitions 3 --seed 2026 \
    --output openmp_vs_mpi/results/teste_local
```

Escolha um diretório vazio por campanha. Inclua um trabalhador para calcular o speedup. O script usa a mesma semente nas configurações de cada repetição e alterna a ordem dos executáveis. A semente determina o pool inicial e a sequência pseudoaleatória de cada trabalhador. O escalonamento das consultas concorrentes e a parada por tempo podem produzir vencedores diferentes ao repetir a execução.

## O que cada trabalhador faz

Cada trabalhador executa o BRKGA de `cpp/src/MH/BRKGA.h` com população própria e o mesmo Best Fit. O decoder ordena os produtos pelas chaves e testa a inserção em todas as posições de todas as máquinas com capacidade. Minimiza o custo de troca e penaliza produtos omitidos.

Com os parâmetros de `cpp/config/ParametersOffline.txt`, cada geração mantém 200 elites, produz 750 filhos por cruzamento e cria 50 mutantes. No cruzamento, cada chave vem do pai de elite com probabilidade 0,70. A busca local Nelder–Mead do RKO começa com uma solução da elite e duas soluções de índices distintos sorteados no pool de tamanho 20. Ao concluir uma geração com melhora do seu melhor indivíduo, o trabalhador submete um candidato. O pool ignora custos já presentes. Para custos novos, mantém a ordem e substitui a última entrada, inclusive se o novo candidato for pior que ela, como no original.

| Operação | OpenMP | MPI |
|---|---|---|
| Quem busca | Uma thread por população | Ranks 1 a p, uma população por rank |
| Quem mantém as 20 soluções | Pool único em memória compartilhada | Rank 0, dedicado ao pool |
| Consulta | Copia as duas soluções dentro de `critical(solution_pool)` | `GET_SOLUTIONS` envia dois índices e recebe dois pares de custo e vetor de chaves |
| Atualização | Insere sob a mesma região crítica | `UPDATE_POOL` envia custo e chaves e aguarda confirmação |
| Término | Junção das threads | Cada trabalhador envia `FINISHED` após a última resposta |

O coordenador usa `MPI_Probe` para identificar remetente e operação e atende até receber os p avisos de término. Cada trabalhador possui no máximo uma requisição de pool pendente. O protocolo transmite valores `double` contíguos e índices inteiros. A escolha do vencedor e a redução dos contadores acontecem após a busca.

### Ajustes comuns em relação ao benchmark histórico

- O laço de mutação anterior criava 250 mutantes e sobrescrevia 200 filhos já avaliados. Corrigimos o índice inicial para aplicar a fração configurada de 5%. O sorteio para a busca local usa os índices de elite de 0 a 199.
- Quando duas inserções diferem menos de 0,000001, o Best Fit pode escolher a máquina mais rápida. O custo incremental agora corresponde à aresta efetivamente escolhida nesse desempate. A impressão e a validação recuperam a sequência do próprio decoder.
- O histórico de 120 segundos pertence ao desenho experimental anterior. As medições desta comparação ficam todas em `openmp_vs_mpi/results/`.

## Como ler os resultados

| Campo de `individual.csv` | Definição |
|---|---|
| `evaluations`, `init_evaluations`, `total_evaluations` | Avaliações de busca concluídas, avaliações para formar o pool antes da busca e soma das duas. A reconstrução posterior serve apenas à verificação. |
| `elapsed_s`, `command_wall_s` | Tempo de parede da janela de busca até o término dos trabalhadores e tempo do comando completo, incluindo inicialização e validação. |
| `throughput` | Avaliações de busca divididas por `elapsed_s`. |
| `speedup` | Vazão com p trabalhadores dividida pela vazão com um, pareadas por implementação, instância e repetição. |
| `efficiency_workers`, `efficiency_resources` | Speedup dividido por p e pelo total de recursos. Em MPI são p + 1 processos. |
| `best_cost`, `time_to_best_s` | Menor objetivo avaliado e instante em que apareceu pela primeira vez. O melhor do pool inicial concorre no instante zero. |
| `pool_queries`, `pool_updates` | Consultas de dois membros e solicitações de inserção, incluindo candidatos recusados. |
| `pool_worker_s` | Segundos acumulados entre trabalhadores nessas operações. Inclui espera, cópia e, em MPI, empacotamento e resposta. Intervalos de vários trabalhadores podem se sobrepor. |
| `winning_keys`, `reconstructed_cost`, `feasible` | Chaves vencedoras, custo recalculado percorrendo as sequências e viabilidade. Verificam-se presença única de cada produto, taxa de produção e capacidade por máquina. |

O prazo é verificado antes de iniciar a próxima avaliação. Uma avaliação em curso, uma operação de pool ou o escalonamento podem estender o tempo observado. `aggregate.csv` contém a média e o desvio padrão amostral por configuração e a quantidade de execuções viáveis. Os cinco gráficos mostram vazão, speedup, eficiência, custo e tempo acumulado no pool. Com uma única repetição o desvio fica indefinido.

## Duas leituras para apresentar em cinco minutos

1. **Mesmo número de BRKGAs.** Compare OpenMP e MPI no mesmo ponto do eixo horizontal. Com oito trabalhadores, ambas buscam com oito populações. O MPI executa nove processos e ultrapassa os oito núcleos do i7-9700K (oversubscription).
2. **Mesmo número de recursos.** No i7, compare oito threads OpenMP com sete trabalhadores MPI e o coordenador. Ambos ocupam até oito recursos. A tabela `resource_comparison.csv` põe lado a lado as vazões médias de OpenMP 8, MPI 7 e MPI 8 para cada instância.
3. **Interpretação.** Mostre primeiro a vazão e use as contagens de operações junto ao tempo acumulado no pool para discutir onde houve espera. Confira o custo e a viabilidade antes de concluir sobre qualidade. As diferenças de vazão também refletem o escalonamento, a disputa por CPU e a evolução das populações.

## Validação no Codex

A campanha `results/functional/` usa três segundos por execução, três repetições e as duas instâncias. O ambiente dispõe de três CPUs lógicas visíveis e de uma cota equivalente a duas CPUs, conforme `machine.json`. A coluna `oversubscribed` sinaliza configurações que excedem essa cota. Use estes CSVs e gráficos para verificar a instrumentação e o protocolo. A comparação de desempenho para apresentação depende da campanha de 30 segundos no i7-9700K.

As 72 execuções concluíram, com soluções viáveis e custos reconstruídos de forma independente nas 72. Cinco execuções de três segundos com 300 produtos e sete ou oito trabalhadores MPI chegaram ao prazo antes da primeira consulta. Em dois testes adicionais de dez segundos com semente 2026, sete trabalhadores MPI registraram 18 consultas e nove solicitações de atualização, e oito trabalhadores registraram 17 consultas e seis solicitações. Ambos os testes adicionais terminaram com soluções viáveis.
