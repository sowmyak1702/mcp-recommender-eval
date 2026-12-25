## validation split  (3 cases)

| system | P@10 | R@10 | F1 | hit rate | NDCG@10 | obscure recall | valid out | halluc | off-pool | tool ok | tok/s | s/run | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:3b t=0.0 summary | 0.133 [0.100-0.200] | 0.087 [0.071-0.097] | 0.104 [0.083-0.133] | 1.000 [1.000-1.000] | 0.102 [0.064-0.173] | 0.000 [0.000-0.000] | 1.00 | 0.37 | 0.00 | 1.00 | 8.9 | 100 | 0 |
| baseline: cf_item_knn | 0.400 [0.200-0.600] | 0.269 [0.143-0.364] | 0.316 [0.167-0.400] | 1.000 [1.000-1.000] | 0.418 [0.152-0.602] | 0.000 [0.000-0.000] | - | - | - | - | - | - | 0 |
| baseline: top_rated | 0.200 [0.100-0.300] | 0.128 [0.091-0.150] | 0.154 [0.095-0.200] | 1.000 [1.000-1.000] | 0.150 [0.078-0.221] | 0.125 [0.000-0.250] | - | - | - | - | - | - | 0 |
| baseline: popular | 0.167 [0.100-0.300] | 0.104 [0.071-0.150] | 0.126 [0.083-0.200] | 1.000 [1.000-1.000] | 0.198 [0.066-0.307] | 0.000 [0.000-0.000] | - | - | - | - | - | - | 0 |
| baseline: random | 0.148 [0.105-0.203] | 0.098 [0.095-0.101] | 0.116 [0.100-0.135] | 0.782 [0.680-0.915] | 0.146 [0.107-0.197] | 0.098 [0.092-0.104] | - | - | - | - | - | - | 0 |

(each cell: mean over cases, repeats averaged first; [95% bootstrap CI over cases])

### validation: does the profile help? (P@10, paired by case)

| model | temp | profile minus no-profile | profile minus mismatched-profile |
|---|---|---|---|
| qwen2.5:3b | 0.0 | n/a | n/a |

(positive lift = the profile helps; an interval that includes 0 means no clear effect)

