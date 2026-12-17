# Tabelle Riassuntive — Task 1 (Sokoban AI)

Parametri: `time_limit = 20.0s`, `memory_limit = 2048 MB`, 3 seed per configurazione.

## 1. Confronto per configurazione (Modello A vs B, Ottimale vs Satisficing)

| Mappa | Scenario | Casse | Modello | Planner | Risolte | Costo medio (risolte) | Tempo medio (s) | Stati espansi medi |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| 5x5 | S1 | 1 | A | optimal | 3/3 | 5.7 | 0.19 | 8.0 |
| 5x5 | S1 | 1 | A | satisficing | 3/3 | 5.7 | 0.22 | 11.3 |
| 5x5 | S1 | 1 | B | optimal | 3/3 | 10.7 | 0.17 | 19.3 |
| 5x5 | S1 | 1 | B | satisficing | 3/3 | 11.3 | 0.20 | 18.7 |
| 5x5 | S2 | 2 | A | optimal | 3/3 | 15.0 | 0.18 | 50.0 |
| 5x5 | S2 | 2 | A | satisficing | 3/3 | 20.3 | 0.22 | 112.3 |
| 5x5 | S2 | 2 | B | optimal | 3/3 | 25.7 | 0.22 | 435.3 |
| 5x5 | S2 | 2 | B | satisficing | 3/3 | 25.7 | 0.23 | 77.7 |
| 5x5 | S3 | 2 | A | optimal | 3/3 | 11.3 | 0.24 | 163.0 |
| 5x5 | S3 | 2 | A | satisficing | 3/3 | 24.7 | 0.29 | 249.7 |
| 5x5 | S3 | 2 | B | optimal | 3/3 | 19.3 | 0.29 | 814.3 |
| 5x5 | S3 | 2 | B | satisficing | 3/3 | 34.7 | 0.39 | 148.3 |
| 10x10 | S1 | 1 | A | optimal | 3/3 | 10.7 | 1.17 | 21.3 |
| 10x10 | S1 | 1 | A | satisficing | 3/3 | 21.3 | 1.06 | 153.7 |
| 10x10 | S1 | 1 | B | optimal | 3/3 | 16.3 | 1.09 | 162.0 |
| 10x10 | S1 | 1 | B | satisficing | 3/3 | 17.7 | 0.91 | 95.3 |
| 10x10 | S2 | 2 | A | optimal | 3/3 | 20.0 | 1.08 | 415.3 |
| 10x10 | S2 | 2 | A | satisficing | 3/3 | 39.3 | 0.86 | 309.7 |
| 10x10 | S2 | 2 | B | optimal | 3/3 | 30.7 | 3.07 | 3952.3 |
| 10x10 | S2 | 2 | B | satisficing | 3/3 | 40.0 | 0.95 | 303.3 |
| 10x10 | S2 | 3 | A | optimal | 2/3 | 33.5 | 9.70 | 2947.5 |
| 10x10 | S2 | 3 | A | satisficing | 3/3 | 62.7 | 0.97 | 419.7 |
| 10x10 | S2 | 3 | B | optimal | 0/3 | - | 21.14 | - |
| 10x10 | S2 | 3 | B | satisficing | 3/3 | 78.0 | 0.90 | 552.0 |
| 10x10 | S3 | 2 | A | optimal | 3/3 | 18.3 | 0.88 | 54.0 |
| 10x10 | S3 | 2 | A | satisficing | 3/3 | 27.3 | 0.90 | 99.7 |
| 10x10 | S3 | 2 | B | optimal | 3/3 | 26.7 | 1.26 | 532.0 |
| 10x10 | S3 | 2 | B | satisficing | 3/3 | 31.0 | 0.94 | 149.7 |
| 10x10 | S3 | 3 | A | optimal | 3/3 | 25.7 | 4.83 | 4409.3 |
| 10x10 | S3 | 3 | A | satisficing | 3/3 | 49.0 | 4.55 | 101217.0 |
| 10x10 | S3 | 3 | B | optimal | 2/3 | 34.5 | 9.36 | 2439.5 |
| 10x10 | S3 | 3 | B | satisficing | 2/3 | 55.5 | 7.57 | 987.0 |

## 2. Riepilogo globale per Modello e Modalità

| Modello | Planner | Risolte totali | Costo medio (istanze risolte da entrambi) | Tempo medio globale (s) |
| :---: | :--- | :---: | :---: | :---: |
| A | optimal | 23/24 | 16.8 | 2.28 |
| A | satisficing | 24/24 | 31.3 | 1.13 |
| B | optimal | 20/24 | 22.9 | 4.58 |
| B | satisficing | 23/24 | 35.9 | 1.51 |
