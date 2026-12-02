# Single-box rule vs adapters

n = 480 examples (240 pairs), same-half fraction 0.444

| scorer | overall AUC | same-half AUC | diff-half AUC | acc |
|---|---:|---:|---:|---:|
| single-box rule | 0.871 [0.843, 0.897] | 0.721 | 1.000 | 0.804 |
| base | 0.600 [0.544, 0.657] | 0.590 | 0.611 | 0.571 |
| side_only | 0.717 [0.661, 0.771] | 0.616 | 0.794 | 0.615 |
| relation_only | 0.777 [0.722, 0.825] | 0.707 | 0.831 | 0.696 |
| full | 0.799 [0.747, 0.848] | 0.701 | 0.866 | 0.721 |
| qp_pair | 0.527 [0.469, 0.587] | 0.553 | 0.508 | 0.506 |
| qp_ce | 0.768 [0.714, 0.816] | 0.667 | 0.836 | 0.694 |
