# AI 5200 Project 3 - NetFlow Intrusion Detection

I train a temporal graph specialist and adapt TabPFN v2 on NF-ToN-IoT-v3. Both run on the HPC cluster from the same `config.json` and Slurm job.

## 1. Problem

I predict whether a completed network flow is benign (0) or an attack (1). I want to see how much recent traffic at the endpoints helps compared with a pretrained model that sees the same flow measurements as a table.

## 2. Data

The NF-ToN-IoT-v3 Parquet file has 27,520,260 flows. I split it chronologically using the flow start and completion times. I keep repeated capture records as separate events and drop invalid timestamps and flows that cross a split boundary. The loader reads the columns the models need and skips Parquet row groups wholly in the test period during training. [UQ dataset](https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4) · [Parquet mirror](https://huggingface.co/datasets/keys-i/netFlow/blob/main/data/NF-ToN-IoT-v3.parquet)

| Split | Dates (UTC) | Eligible rows |
| --- | --- | ---: |
| Training | April 23–25, 2019 | 16,554,209 |
| Validation | April 26–27, 2019 | 8,578,404 |
| Test | April 28–29, 2019 | Reserved for final evaluation |

Both models use 15 numeric flow measurements and one-hot protocol columns. I apply `log1p` to compress long tails while keeping valid extreme values. The selected training rows supply the medians for missing measurements, the scaling statistics, and the list of protocols. The GNN also uses endpoint addresses and times to look up earlier traffic.

To compare training sizes, set `training_fraction` in `config.json`. At lower percentages I keep the earliest part of each training hour in roughly the same proportions. Smaller samples are nested inside larger ones, and keeping consecutive rows preserves more of the local history. The validation and test splits stay fixed.

| `training_fraction` | Training flows |
| ---: | ---: |
| `0.10` | 1,655,420 |
| `0.25` | 4,138,552 |
| `0.50` | 8,277,104 |
| `1.0` | 16,554,209 |

## 3. Metric

Macro F1 gives the benign and attack classes equal weight. Both models use a 0.5 attack threshold. I also report average precision, log loss, attack recall, false-positive rate, and the confusion matrix. The lowest log loss on a shared, fixed validation sample selects each checkpoint. I then score each chosen checkpoint on the full validation interval. Set `validation_monitor_rows` to `0` to check the full validation interval after every epoch.

## 4. Work that influenced the approach

- Luay et al. motivated using inter-packet arrival measurements and completion timestamps. [Temporal Analysis of NetFlow Datasets](https://arxiv.org/abs/2503.04404)
- Lo et al. represented flows as edges with features. Rossi et al. treated graph interactions as timed events. I combined those ideas to give each flow context from earlier traffic at both endpoints. [E-GraphSAGE](https://arxiv.org/abs/2103.16329) · [Temporal Graph Networks](https://arxiv.org/abs/2006.10637)
- I chose TabPFN v2 because it was pretrained for prediction on tables. Hu et al. supplied the method for adapting its attention weights with low-rank updates. [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6) · [LoRA](https://arxiv.org/abs/2106.09685)

## 5. The model I built

I keep up to 16 incoming and 16 outgoing flows from the previous 60 seconds at each endpoint. Each neighbor must have finished before the target flow. A 10-second increase in age halves its weight. I pool the measurements and count the neighbors in each direction, then encode the target and pooled measurements before the residual classifier. Renaming endpoints preserves the neighborhood lookups, and permuting the retained neighbors within a group preserves the pooled representation.

The sorted endpoint indices use one entry per event and direction. The GNN gathers just the neighbors needed for the current batch. During training I randomly drop 10% of the historical neighbors to simulate gaps in capture. The target flow keeps its label. I use dropout, AdamW weight decay, and warmup followed by cosine learning-rate decay. I save the best checkpoint as soon as its validation log loss improves.

## 6. Generalist

I use LoRA on the query and value projections in the last four TabPFN v2 blocks. The pretrained weights stay frozen. The default rank is 8, with an alpha of 16. This keeps optimizer state small and lets the earlier blocks run without storing activations for backpropagation.

I split the training rows into two parts. Each update predicts a batch from one part using a small labeled context drawn from the other part. Every selected training flow contributes its own loss once per epoch. For validation and testing, I cache TabPFN's key and value tensors for a fixed 1,024-row training context and score the query rows in batches. The checkpoint stores the learned adapters. Evaluation reloads the original model and merges the adapters into its weights. [TabPFN v8.1.0](https://github.com/PriorLabs/TabPFN/releases/tag/v8.1.0)

## 7. Results

Full-dataset metrics are pending an HPC run. Each run writes the training curves to `output/<run>/curves.png` and the full validation results to `validation_metrics.json`, including training time, GPU memory, and trainable parameter counts. `settings.json` records the settings, dataset checksum, and row counts and hashes for each split.

## 8. Interpretation

The comparison tests whether recent graph history helps on later traffic from the same capture. I use the per-class recall and false-positive rate alongside macro F1 to see whether a model's score comes from catching more attacks or flagging more benign flows.

## Run on HPC

From the repository root on the HPC login node, set `training_fraction` and `model` in `config.json`. Leave `trained_run` at `null` to train. Slurm reads the settings when the job starts.

```bash
bash run_hpc.sh
```

The script reuses `.venv-hpc`, creates it with Python from Spack when needed, and downloads any missing default inputs into `data/`. It submits the job under `ai4200-001-2026f` and prints its Slurm job ID. Set `dataset` and `checkpoint` in `config.json` to use files at other paths.

### Check a job

Use `squeue` to see whether your jobs are pending (`PD`) or running (`R`). Replace `12345` with the job ID printed at submission.

```bash
squeue -u "$USER"
tail -F output/netflow-12345.log
sacct -j 12345 --format=JobID,State,Elapsed,Timelimit,ExitCode
```

The log is created when the job starts. It shows GNN epoch results and TabPFN progress every 1,000 optimizer steps. Press Ctrl+C to stop following the log. Use `sacct` to check the job's final state and runtime after it leaves the queue.

### Evaluate a saved run

After choosing a completed run with both models, set `trained_run` to its directory under `output/` and submit the same job. It uses that run's saved settings and checkpoints and writes `test_metrics.json` once. The two files `specialist.pt` and `generalist.pt` contain the GNN weights and TabPFN adapters, respectively.
