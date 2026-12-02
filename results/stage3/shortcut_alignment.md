# Does SFT move the model toward the single-box rule?

| adapter | Spearman(margin, rule) | sign agreement | pair-level Spearman |
|---|---:|---:|---:|
| base | 0.125 | 0.521 | 0.022 |
| side_only | 0.366 | 0.635 | 0.116 |
| relation_only | 0.376 | 0.633 | 0.021 |
| full | 0.486 | 0.667 | 0.200 |
| full_s1 | 0.489 | 0.665 | 0.184 |
| qp_pair | -0.015 | 0.494 | -0.000 |
| qp_ce | 0.375 | 0.640 | 0.013 |
| qp_combo | -0.047 | 0.490 | -0.038 |
