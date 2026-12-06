# Experiment Log

### Change 0 - NetFlow - 2026-12-05

- **Change** Ran both models on all 16,554,209 eligible training flows with seed `0` on an A100 GPU.
- **Why** I wanted a full-data baseline for the model comparison.
- **Expected** The GNN could benefit from recent endpoint traffic. TabPFN could use pretrained attention and labeled training examples to classify the same flows.
- **Result** Validation macro F1 was 0.8170 for the GNN and 0.6789 for TabPFN. Both checkpoints came from epoch 1. [Run settings](output/20261205-092226-960967/settings.json) · [Validation results](output/20261205-092226-960967/validation_metrics.json)
