# Checkpoint inventory

Generated from `manifests/checkpoint_inventory.json` by `scripts/audit_checkpoints.py`. Every file below was loaded and run.

The five `new_models/all_features` files were last committed in `602b9ff` (2024-10-09). The strategy models each deploy one technique, so their output has two actions. `models_will/main_network_all_features (1).h5` is an older model with different input widths and is not used.

Training seed and exact training settings are **unknown**: neither is stored in the files or the repository.

| File | SHA-256 | Inputs | Outputs | Keras | Finite Q | Static branch used | Series branch used |
|---|---|---|---|---|---|---|---|
| `main_network_all_features.h5` | `9c4361fbb4db08a769a8feab5ab1bbe4d0354e7b322195d3af7b41b29c93227f` | [[None, 5], [None, 6, 1]] | (None, 5) | 3.5.0 | True | True | True |
| `main_network_all_features_CompleteTopologyShuffle.h5` | `929e8c1ffeadabfda9fc91181d2a7906b4be8df439a7eeee1bbe7c488e496821` | [[None, 5], [None, 6, 1]] | (None, 2) | 3.5.0 | True | True | True |
| `main_network_all_features_IPShuffle.h5` | `3e2c36209f0d3709faf5a03e581df7b6899c88bd914e69d8b7a441228f505705` | [[None, 5], [None, 6, 1]] | (None, 2) | 3.5.0 | True | True | True |
| `main_network_all_features_OSDiversity.h5` | `2967136d1ce81e44e9f33da2501a283e1ea8f87337875fba5d82ce12493b1205` | [[None, 5], [None, 6, 1]] | (None, 2) | 3.5.0 | True | True | True |
| `main_network_all_features_ServiceDiversity.h5` | `705ef349ab1d4e62ac5119a7c9800df9b2744b870ee2b64f209ac1a05eee9a55` | [[None, 5], [None, 6, 1]] | (None, 2) | 3.5.0 | True | True | True |
| `main_network_all_features (1).h5` | `a1c8bdcb730359c21b2d4975552f4ab6c0145d622e8238826b0c9f2654d30f64` | [[None, 6], [None, 2, 1]] | (None, 2) | 3.5.0 | True | True | True |

All are complete models with architecture and optimiser state, not weights only. Each has separate static (Dense) and time-series (LSTM) branches merged before the Q-value output layer. The reproduction uses `main_network_all_features.h5`, the five-action model.
