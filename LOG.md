# Experiment Log

### Change 0 - NetFlow - 2026-12-05

- **Change** Ran both models on all 16,554,209 eligible training flows with seed `0` on an A100 GPU.
- **Why** I wanted a full-data baseline for the model comparison.
- **Expected** The GNN could benefit from recent endpoint traffic. TabPFN could use pretrained attention and labeled training examples to classify the same flows.
- **Result** Validation macro F1 was 0.8170 for the GNN and 0.6789 for TabPFN. Both checkpoints came from epoch 1. [Run settings](output/20261205-092226-960967/settings.json) · [Validation results](output/20261205-092226-960967/validation_metrics.json)

### Change 1 - specialist - 2026-12-05

- **Change** Set `specialist.history_dropout` from `0.1` to `0` and trained the GNN on the full training split in Slurm job `708383`.
- **Why** I wanted to see whether dropping historical neighbors during training helps the model generalize to later traffic.
- **Expected** Keeping the full history could help the GNN pick up bursts of activity around the target flow.
- **Result** Validation macro F1 fell from 0.8170 to 0.8006 and log loss rose from 0.3538 to 0.3986. Attack recall fell from 79.56% to 76.73%, and the false-positive rate fell from 7.58% to 6.72%. The run selected epoch 1 after training for three epochs. Therefore, I will revert the dropout. [Run settings](output/20261206-035649-695104/settings.json) · [Validation results](output/20261206-035649-695104/validation_metrics.json)

### Change 2 - specialist - 2026-12-06

- **Change** Lowered `specialist.learning_rate` from `0.001` to `0.0005` for the full-data GNN run in Slurm job `708397`.
- **Why** I wanted to see whether smaller updates would help after validation loss rose in epoch 2 of the baseline.
- **Expected** Smaller updates after warmup could improve validation performance on later traffic.
- **Result** Validation macro F1 rose from 0.8170 to 0.8396 and log loss fell from 0.3538 to 0.3276. Attack recall rose from 79.56% to 82.75%, and the false-positive rate fell from 7.58% to 7.53%. The run selected epoch 2 after four epochs. I will keep this change. [Run settings](output/20261206-064931-112093/settings.json) · [Validation results](output/20261206-064931-112093/validation_metrics.json)

### Change 3 - specialist - 2026-12-06

- **Change** Increased `specialist.residual_blocks` from `1` to `2` at width `64` and learning rate `0.0005` in Slurm job `708398`.
- **Why** I wanted to see whether more depth would help the GNN combine the target flow with its endpoint history.
- **Expected** The second block could learn more interactions between the target features and the pooled history.
- **Result** Trainable parameters rose from 39,042 to 55,746. Full validation macro F1 fell from 0.8396 to 0.8118 and log loss rose from 0.3276 to 0.3767. Attack recall fell from 82.75% to 78.57%, and the false-positive rate fell from 7.53% to 7.12%. The run selected epoch 1 after three epochs. [Run settings](output/20261206-070747-266735/settings.json) · [Validation results](output/20261206-070747-266735/validation_metrics.json)

### Change 4 - specialist - 2026-12-06

- **Change** Set `specialist.width` to `40` and `specialist.residual_blocks` to `6` at learning rate `0.0005` in Slurm job `708400`.
- **Why** I wanted to try a deeper GNN with roughly the same number of trainable parameters as the generalist's LoRA adapters.
- **Expected** The extra blocks could help combine the flow features and endpoint history. The narrower layers would keep the trainable parameter count near the generalist's.
- **Result** The GNN had 48,762 trainable parameters, compared with 49,152 for LoRA. Against the one-block run, full validation macro F1 fell from 0.8396 to 0.7734 and log loss rose from 0.3276 to 0.4702. Attack recall fell from 82.75% to 72.55%, and the false-positive rate fell from 7.53% to 6.40%. The run selected epoch 2 after four epochs and took about 6 minutes to train. I will revert to the one block best model so far since both deepenings did worse. [Run settings](output/20261206-082728-452942/settings.json) · [Validation results](output/20261206-082728-452942/validation_metrics.json)

### Change 5 - specialist - 2026-12-06

- **Change** Raised `specialist.dropout` from `0.15` to `0.25` in the one-block, width-64 GNN in Slurm job `708416`.
- **Why** I wanted to see whether stronger hidden dropout would help after validation loss rose beyond epoch 2 of the best run.
- **Expected** Dropping more hidden activations during training could help the model learn features that carry over to later traffic.
- **Result** Full validation macro F1 fell from 0.8396 to 0.8325 and log loss rose from 0.3276 to 0.3840. Attack recall fell from 82.75% to 81.60%, and the false-positive rate fell from 7.53% to 7.25%. The run selected epoch 4 out of six and took about 7 minutes and 23 seconds to train. I will revert to 0.15 dropout. [Run settings](output/20261206-085942-809093/settings.json) · [Validation results](output/20261206-085942-809093/validation_metrics.json)

### Change 6 - specialist - 2026-12-06

- **Change** Increased `specialist.history_ms` from `60000` to `120000` in Slurm job `708417`.
- **Why** I wanted to see whether endpoints that communicate less often would benefit from a longer history.
- **Expected** A two-minute window could supply additional earlier flows for endpoints with few neighbors in the first minute.
- **Result** Full validation macro F1 fell from 0.8396 to 0.8376 and log loss rose from 0.3276 to 0.3358. Attack recall fell from 82.75% to 82.40%, and the false-positive rate fell from 7.53% to 7.39%. Average precision rose from 0.9765 to 0.9775. The run selected epoch 2 after four epochs. I will return to the 60 seconds previously used. [Run settings](output/20261206-094643-616448/settings.json) · [Validation results](output/20261206-094643-616448/validation_metrics.json)

### Change 7 - specialist - 2026-12-06

- **Change** Increased `specialist.neighbors_per_direction` from `16` to `32` with the 120-second history window in Slurm job `708418`.
- **Why** I wanted to see whether the 16-flow cap left out useful traffic at busy endpoints.
- **Expected** More neighbors could give the model a fuller picture of recent activity at busy endpoints.
- **Result** Compared with the 16-neighbor run at 120 seconds, full validation macro F1 rose from 0.8376 to 0.8491 and log loss fell from 0.3358 to 0.3189. Attack recall rose from 82.40% to 84.13%, and the false-positive rate rose from 7.39% to 7.61%. The run selected epoch 6, the last of six epochs. This was the highest validation macro F1 so far. I will keep the increased neighbors. [Run settings](output/20261206-101532-827530/settings.json) · [Validation results](output/20261206-101532-827530/validation_metrics.json)

### Change 8 - specialist - 2026-12-06

- **Change** Reduced `specialist.history_ms` from `120000` to `60000` with 32 neighbors per direction in Slurm job `708419`.
- **Why** I wanted to see whether the larger neighbor cap works as well with one minute of history.
- **Expected** If most useful flows were recent, the shorter window could give similar validation scores.
- **Result** Compared with 120 seconds at 32 neighbors, full validation macro F1 fell from 0.8491 to 0.8388 and log loss rose from 0.3189 to 0.3312. Attack recall fell from 84.13% to 82.64%, and the false-positive rate fell from 7.61% to 7.51%. The run selected epoch 4 after six epochs. I will go back to 2 minutes for final compariosn. [Run settings](output/20261206-111016-700477/settings.json) · [Validation results](output/20261206-111016-700477/validation_metrics.json)

### Final Change 9 - both models - 2026-12-06

- **Change** Set `model` to `"both"` and trained on all 16,554,209 flows in Slurm job `708420`. I used the 120-second window and 32 neighbors per direction from Change 7.
- **Why** I wanted to save both models from the same run for the final test comparison.
- **Expected** I expected both models to match their earlier validation scores with the same settings and seed.
- **Result** Full validation macro F1 was 0.8491 for the GNN and 0.6789 for TabPFN. The GNN matched the checkpoint from Change 7, and TabPFN matched the checkpoint from Change 0. The GNN selected epoch 6 of 6 and took 7 minutes and 11 seconds to train. TabPFN selected epoch 1 of 2 and took 15 minutes and 47 seconds to train. [Run settings](output/20261206-115108-768914/settings.json) · [Validation results](output/20261206-115108-768914/validation_metrics.json)

## Training-set size

### 10% training data - 2026-12-06

- **Run** I set `training_fraction` to `0.10` and trained both models on 1,655,420 flows in Slurm job `708462`. I kept the model settings, seed, and 8,578,404-flow validation split from the 100% run in job `708420`. [Run settings](output/20261206-213736-585029/settings.json)
- **Result** Validation macro F1 rose from 0.8491 to 0.8780 for the GNN and from 0.6789 to 0.7328 for TabPFN + LoRA. Both models selected epoch 2. Training took 20.5 seconds for the GNN and 73.0 seconds for TabPFN. [Validation results](output/20261206-213736-585029/validation_metrics.json)

### 25% training data - 2026-12-06

- **Run** I set `training_fraction` to `0.25` and trained both models on 4,138,552 flows in Slurm job `708463`. I used the same model settings, seed, and 8,578,404-flow validation split as the 10% and 100% runs. [Run settings](output/20261206-214835-965270/settings.json)
- **Result** Compared with the 10% run, validation macro F1 rose from 0.8780 to 0.8812 for the GNN and from 0.7328 to 0.8190 for TabPFN + LoRA. The GNN selected epoch 3 of 5 and trained for 54.7 seconds. TabPFN selected epoch 1 of 2 and trained for 173.4 seconds. [Validation results](output/20261206-214835-965270/validation_metrics.json)

### 50% training data - 2026-12-06

- **Run** I set `training_fraction` to `0.50` and trained both models on 8,277,104 flows in Slurm job `708464`. I used the same model settings, seed, and 8,578,404-flow validation split as the other runs. [Run settings](output/20261206-221522-145402/settings.json)
- **Result** Compared with the 25% run, validation macro F1 fell from 0.8812 to 0.8202 for the GNN and from 0.8190 to 0.7765 for TabPFN + LoRA. Both models selected epoch 2. Training took 90.9 seconds for the GNN and 346.7 seconds for TabPFN. [Validation results](output/20261206-221522-145402/validation_metrics.json)

### Validation macro F1 by training-set size

| Training set | Training flows | GNN | TabPFN + LoRA |
| --- | ---: | ---: | ---: |
| 10% | 1,655,420 | 0.8780 | 0.7328 |
| 25% | 4,138,552 | **0.8812** | **0.8190** |
| 50% | 8,277,104 | 0.8202 | 0.7765 |
| 100% | 16,554,209 | 0.8491 | 0.6789 |

## Final test evaluation - 2026-12-06

- **Run** I evaluated the two checkpoints from the 100% training run in Slurm job `708466`. Both models scored the same 2,387,620 held-out flows, including 213,368 attacks. [Slurm log](output/netflow-708466.log)
- **Result** Test macro F1 was 0.4858 for the GNN and 0.4780 for TabPFN + LoRA. The GNN found 2,978 attacks (1.40% recall) and TabPFN found 614 (0.29% recall). Prediction took 3.0 seconds for the GNN and 21.1 seconds for TabPFN. [Test results](output/20261206-115108-768914/test_metrics.json)