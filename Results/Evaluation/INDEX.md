# Single-run notebook execution inventory

Snapshot: 2026-12-10T20:34:20.105363+00:00

All reported order and letter measurements come from small fixed diagnostic samples. Cross-font letter labels are automatic DTW pseudo-labels. The available saved validation manifests have no reviewed positive masks or verified negative masks; IoU, Dice, precision, recall and verified FPR cannot be estimated from them. Do not select a model from these diagnostics alone.

| Notebook | Checkpoint | Executed | Order gap | Full order margin | Pseudo cross-font letter gap | Font probe balanced accuracy | Final-layer rank |
|---|---|---:|---:|---:|---:|---:|---:|
| evaluation_E0.ipynb | completed 20/20 | yes | -0.027 | 0.00 | 0.021 | 0.50 | 11.6 |
| evaluation_E1.ipynb | completed 20/20 | yes | 0.023 | 0.00 | 0.006 | 0.50 | 16.6 |
| evaluation_E10.ipynb | completed 20/20 | yes | -0.006 | 0.00 | 0.041 | 0.50 | 13.2 |
| evaluation_E2.ipynb | completed 20/20 | yes | 0.014 | 0.00 | 0.009 | 0.50 | 19.0 |
| evaluation_E3.ipynb | completed 20/20 | yes | 0.034 | 0.00 | 0.018 | 0.50 | 13.8 |
| evaluation_E4_control_v2.ipynb | completed 20/20 | yes | 0.008 | 0.00 | 0.057 | 0.50 | 13.0 |
| evaluation_E4_depth1.ipynb | completed 20/20 | yes | 0.035 | 0.00 | 0.077 | 0.50 | 13.0 |
| evaluation_E4_depth3.ipynb | completed 20/20 | yes | 0.032 | 0.00 | 0.047 | 0.50 | 10.9 |
| evaluation_E4_depth5.ipynb | interim 16/20 | yes | -0.032 | 0.00 | 0.125 | 0.50 | 8.0 |
| evaluation_E5.ipynb | completed 20/20 | yes | 0.001 | 0.00 | 0.140 | 0.50 | 5.2 |
| evaluation_E6.ipynb | completed 20/20 | yes | 0.002 | 0.00 | 0.069 | 0.50 | 10.9 |
| evaluation_E6_control_v2.ipynb | completed 20/20 | yes | -0.025 | 0.00 | 0.026 | 0.50 | 12.9 |
| evaluation_E7_char128.ipynb | completed 20/20 | yes | -0.008 | 0.00 | 0.029 | 0.50 | 19.2 |
| evaluation_E7_depth1.ipynb | completed 20/20 | yes | 0.005 | 0.00 | 0.007 | 0.50 | 15.7 |
| evaluation_E7_depth3.ipynb | completed 20/20 | yes | 0.024 | 0.00 | 0.031 | 0.50 | 15.8 |
| evaluation_E7_depth5.ipynb | completed 20/20 | yes | 0.033 | 0.00 | 0.030 | 0.50 | 12.4 |
| evaluation_E8.ipynb | completed 20/20 | yes | -0.023 | 0.00 | 0.035 | 0.50 | 13.4 |
| evaluation_E9.ipynb | completed 20/20 | yes | 0.022 | 0.00 | 0.020 | 0.50 | 15.0 |
| evaluation_arabic_data_sum_nogate_hybridneg_v1.ipynb | completed 20/20 | yes | 0.333 | 1.00 | 0.270 | 0.75 | 26.3 |
| evaluation_arabicdata2_heightnorm_dropdtw_20261129a.ipynb | completed 20/20 | yes | 0.022 | 0.00 | 0.030 | 0.50 | 6.9 |
| evaluation_arabicdata2_original_dropdtw_20261127a.ipynb | completed 20/20 | yes | 0.019 | 0.00 | 0.033 | 0.50 | 8.5 |
| evaluation_book_c_phase4_sum_nogate_ft_20261108.ipynb | completed 20/20 | yes | 0.207 | 0.40 | 0.215 | 1.00 | 28.1 |
| evaluation_drop_arabicdata2_ab_b2_20261113a.ipynb | completed 20/20 | yes | 0.475 | 0.80 | 0.321 | 0.50 | 20.3 |
| evaluation_font_dann_blank08_gpu_smoke_20261205b.ipynb | completed 1/1 | yes | -0.000 | 0.00 | -0.004 | 0.50 | 17.0 |
| evaluation_font_dann_local_c_20261204.ipynb | completed 20/20 | yes | 0.011 | 0.00 | 0.018 | 0.50 | 12.4 |
| evaluation_original_font_dann.ipynb | completed 20/20 | yes | -0.002 | 0.00 | 0.023 | 0.50 | 16.3 |
| evaluation_phase3_local03_sum_nogate.ipynb | completed 20/20 | yes | 0.348 | 1.00 | 0.310 | 1.00 | 27.8 |
| evaluation_phase4_typed_context_local0.ipynb | completed 20/20 | yes | 0.273 | 0.80 | 0.282 | 1.00 | 26.2 |
| evaluation_phase4_typed_local03_sum_nogate.ipynb | completed 20/20 | yes | 0.378 | 1.00 | 0.338 | 1.00 | 26.4 |
| evaluation_real_abc_balanced_optional_space_20261108.ipynb | completed 20/20 | yes | 0.829 | 1.00 | 0.409 | 0.00 | 25.5 |
| evaluation_real_arabicdata2_ab_all80_20261112.ipynb | completed 20/20 | yes | 0.314 | 1.00 | 0.226 | 0.50 | 23.7 |
| evaluation_real_arabicdata2_ab_balanced_20261112.ipynb | interim 1/20 | yes | -0.002 | 0.00 | 0.011 | 1.00 | 16.4 |

Per-run tables and figures are in `Results/Evaluation/<run>/` and embedded in the corresponding notebook. `notebook_inventory.csv` contains exact paths, diagnostic counts and additional metrics.
