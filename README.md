# AI 5200 Project 3 - NetFlow Intrusion Detection

## 1. Problem

I predict whether a completed network flow is benign or an attack. A flow summarizes a conversation between two endpoints using measurements like bytes, packet counts, and timing. One flow can look ordinary on its own. I wanted to see whether the traffic around those endpoints would help flag it. I compare a graph neural network (GNN) that uses this history with TabPFN v2, a pretrained model that reads the flow measurements as a table.

## 2. Data

I used the NF-ToN-IoT-v3 Parquet file, which has 27,520,260 labeled flows. I split by time so both models learn from earlier traffic and are evaluated on later traffic. A flow must start and finish within its split. I drop invalid timestamps and flows that cross a cutoff. Repeated capture records stay in the data as separate events. The University of Queensland makes the dataset available with a commercial-use restriction. [UQ dataset](https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4) · [Parquet file](https://huggingface.co/datasets/keys-i/netFlow/blob/main/data/NF-ToN-IoT-v3.parquet)

| Split | Dates (UTC, 2019) | Eligible flows | Attack share |
| --- | --- | ---: | ---: |
| Training | April 23–25 | 16,554,209 | 26.8% |
| Validation | April 26–27 | 8,578,404 | 70.9% |
| Test | April 28–29 | Held out | |

Both models use the same 19 inputs for the target flow. That includes 15 measurements such as duration, bytes, packet counts, and inter-packet arrival times, plus four one-hot protocol columns. I apply `log1p` to shrink long tails while keeping large values that may be useful for detection. I fill missing or invalid measurements with the training median and standardize using the training mean and standard deviation. The GNN also uses IP addresses and completion times to find nearby flows in the graph.

## 3. Metric

I use macro F1 because the mix of benign and attack flows changes across the capture. It averages the F1 scores of the two classes equally. F1 balances precision and recall, so the model needs to catch attacks while keeping its alerts correct. I use the same 0.5 attack probability threshold for both models. Attack recall tells me how many attacks I caught, and the false-positive rate tells me how many benign flows I flagged. I also report average precision to see how well the models rank attacks across thresholds.

I choose each checkpoint by log loss on the same fixed, stratified sample of 100,000 validation flows. Log loss penalizes confident mistakes. After checkpoint selection I score both models on all 8,578,404 validation flows.

## 4. Work that influenced my approach

- Luay et al. found that the timing patterns in NetFlow can differ by attack type. That is why I kept packet arrival-time measurements and used completion times to order the graph history. [Temporal Analysis of NetFlow Datasets](https://arxiv.org/abs/2503.04404)
- Lo et al. used flow measurements as edge features in E-GraphSAGE. I used that setup because the label belongs to the flow between two IP addresses. Rossi et al. treated graph edges as timed events. I used that idea to look up only flows that had already finished when the target flow was scored. [E-GraphSAGE](https://arxiv.org/abs/2103.16329) · [Temporal Graph Networks](https://arxiv.org/abs/2006.10637)
- Hollmann et al. pretrained TabPFN on synthetic tables so it could learn from labeled examples on new tabular tasks. Hu et al. showed how to adapt a pretrained model with small low-rank weight updates. I used TabPFN for the flow table and LoRA to adapt it to this dataset. [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6) · [LoRA](https://arxiv.org/abs/2106.09685)

## 5. The model I built

I treat IP addresses as nodes and completed flows as directed edges. For each flow I keep up to 16 recent incoming and 16 recent outgoing flows at each endpoint, within a 60-second window. I keep the four groups separate so the model can tell which endpoint was sending or receiving traffic. A neighbor must have finished strictly before the target flow, and each split has its own graph. The cap keeps the work per flow bounded even when one endpoint is busy.

I take a weighted mean in each group, cutting a neighbor's weight in half for every 10 seconds of age. The window lets the model see short bursts, and the decay puts more weight on the flows closest to the target. I also keep the count in each group so one flow and a burst of similar flows can look different. Pooling gives the same result if I reorder the selected neighbors. Consistently renaming the IP addresses also gives the same result because the addresses are lookup keys.

The target flow and the four pooled groups share a 64-unit encoder. I combine those embeddings with the counts, then use one residual block to predict benign or attack. Using one block keeps the classifier small after the history is pooled. I train the whole network from scratch.

I drop each history neighbor with 10% probability during training to simulate missed records. The target flow and its label stay the same. I use 0.15 hidden dropout and AdamW weight decay of 0.01 to limit overfitting. I start at a learning rate of 0.0005 in the first epoch, then reach 0.001 and use cosine decay. The smaller first step keeps the initial updates less aggressive. I allow up to six epochs and stop after two epochs without better validation log loss.

On the full training run, the GNN's training loss fell from 0.126 to 0.106 over three epochs. Its monitored validation loss rose from 0.357 to 0.504, so I kept epoch 1. TabPFN also had lower training loss and higher validation loss in its second epoch, so I kept its first checkpoint too.

![Training loss and monitored validation log loss from the full HPC run](output/20261205-092226-960967/curves.png)

## 6. The generalist

I chose TabPFN v2 because it is pretrained to classify rows in tables and can use labeled examples as context. The 19 flow features fit its input. I use small context tables because v2 was designed for small to moderate tables, and the training split has over 16 million flows. [TabPFN v2 paper](https://doi.org/10.1038/s41586-024-08328-6) · [Pretrained classifier](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)

I freeze all 7,244,554 pretrained parameters and train rank-8 LoRA updates with alpha 16 on the query and value projections in both attention layers of the last four blocks. That lets me adapt both kinds of attention while training only 49,152 parameters, about 0.67% of the model. I use AdamW, a peak learning rate of 0.0003, warmup for the first 5% of updates, and cosine decay. I run up to two epochs and keep the checkpoint with the lowest monitored validation log loss.

I split the training rows into two halves. Each batch uses 256 labeled examples from the other half as context. Every training flow contributes a loss once per epoch. For prediction I use one fixed context of 1,024 labeled training flows. I cache the context's attention keys and values so I can reuse them across batches. The saved checkpoint contains the adapters, which I merge into the original TabPFN weights during evaluation.

**Built with PriorLabs-TabPFN.** [TabPFN v2 license](licenses/TabPFN-v2.txt)

## 7. Results

I trained both models on 16,554,209 flows with seed `0`, one NVIDIA A100-40GB GPU, and eight CPU threads. The scores below are from the full validation split. The held-out test period is reserved for the final evaluation.

| Measure | Temporal GNN | TabPFN v2 + LoRA |
| --- | ---: | ---: |
| Validation macro F1 | **0.8170** | 0.6789 |
| Validation average precision | 0.9757 | 0.9567 |
| Validation log loss | 0.3538 | 1.0160 |
| Attack recall | 79.56% | 57.46% |
| False-positive rate | 7.58% | 4.80% |
| Trainable parameters | 39,042 | 49,152 |
| Best epoch / epochs run | 1 / 3 | 1 / 2 |
| Training time | 2m 49s | 13m 04s |
| Full validation prediction time | 10.5s | 77.4s |
| Peak allocated GPU memory | 3.586 GiB | 0.899 GiB |

Training time includes the validation sample scored after each epoch. The GNN took another 3.2 seconds to build the training and validation graphs. Shared data preparation took 27.2 seconds. The run folder contains the checkpoint files, curves, and exact settings. [Run settings](output/20261205-092226-960967/settings.json) · [Validation metrics and confusion matrices](output/20261205-092226-960967/validation_metrics.json)

## 8. Interpretation

At the same threshold, the GNN caught about 80 out of every 100 attacks on validation, compared with 57 for TabPFN. It also flagged about eight out of every 100 benign flows, compared with five for TabPFN. The difference in average precision was much smaller than the difference in macro F1. TabPFN ranked attacks well, but fewer of them crossed 0.5. The attack share rose from 26.8% in training to 70.9% in validation, so the two models had to handle quite a different mix of traffic at the same threshold.

The GNN can use a burst at an endpoint to help classify a flow whose own measurements are ambiguous. TabPFN can compare a row against labeled training examples and used less peak GPU memory on HPC. The comparison combines differences in architecture and inputs and measures performance on later traffic from the same capture.

## Run on HPC

From the repository root on the login node, run the command below. It sets up a Python environment from Spack, installs `requirements.txt`, downloads the Parquet file and original TabPFN weights, and submits the GPU job. The Slurm account is set in `run_hpc.sh`.

```bash
bash run_hpc.sh
```

The default `config.json` trains both models on every eligible training flow. Set `dataset` and `checkpoint` to use files at other paths. Slurm reads `config.json` when the job starts, so check the job log for the run directory before changing settings for another submission.

For a GNN trial on HPC, set `model` to `"specialist"` and `trained_run` to `null`, edit the values under `specialist`, and submit with the same command. Once the job finishes, record the settings and validation results in the log. [HPC experiment log](LOG.md)

Replace `12345` with the job ID printed when you submit. The log appears once the job starts.

```bash
squeue -u "$USER"
tail -F output/netflow-12345.log
sacct -j 12345 --format=JobID,State,Elapsed,ExitCode
```

### Evaluate a saved run

After selecting the final models on validation, set `trained_run` in `config.json` to the selected run directory and run `bash run_hpc.sh` again. For the run shown above, the value is `output/20261205-092226-960967`. The job uses the saved config, checks that the dataset and weights match, and writes `test_metrics.json` beside `validation_metrics.json`. `specialist.pt` contains the trained GNN and `generalist.pt` contains the TabPFN adapters. Set `trained_run` back to `null` to train again.
