# NetFlow Intrusion Detection with a Temporal GNN and TabPFN

AI 5200 - Project 3

## 1. Problem

The problem I address is "Can recent traffic at two IP addresses help identify a malicious flow between them?" I approached this question as a binary classification problem. Once a flow ends, the detector assigns it an attack probability using measurements available at that point. For example, a short connection with a small packet count may be difficult to classify on its own. A burst of similar connections from the same source gives the detector additional evidence.

I built a temporal graph neural network (GNN) for this task and trained it from scratch. For comparison, I adapted TabPFN v2, a pretrained classifier for tabular data. Both models scored the same flows. The GNN achieved higher average precision on the held-out days, but both models missed most attacks at the selected decision threshold. The types of attacks present on those days are key to interpreting why the model performed so poorly on the test set. 

## 2. Data

I used the University of Queensland's NF-ToN-IoT-v3 dataset. Each record describes one network flow and includes endpoint addresses, start and end times, traffic measurements, a binary label, and an attack category. The Parquet file contains 27,520,260 records. I retained repeated capture records as separate events because their timing and frequency contribute to the endpoint histories. The university publishes the dataset with a commercial-use restriction. [Dataset record](https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4) · [Parquet file used in this project](https://huggingface.co/datasets/keys-i/netFlow/blob/main/data/NF-ToN-IoT-v3.parquet)

I split the capture by time to test how well each detector transferred to later traffic. A flow had to start and finish within one split. This excluded 27 records that crossed a cutoff. Within each split, I sorted flows by completion time, keeping the source file order for ties.

| Split | Dates in April 2019 (UTC) | Eligible flows | Attack flows | Attack share |
| --- | --- | ---: | ---: | ---: |
| Training | 23–25 | 16,554,209 | 4,431,246 | 26.8% |
| Validation | 26–27 | 8,578,404 | 6,083,407 | 70.9% |
| Test | 28–29 | 2,387,620 | 213,368 | 8.9% |

Both models received the same 19 features for the target flow. Fifteen describe duration, bytes, packet counts, minimum and maximum time to live, packet lengths, retransmissions, and inter-packet arrival times. Four one-hot columns represent the protocols observed during training. The GNN also used the endpoint addresses and completion times to look up earlier flows. The attack category was used only to interpret the split after evaluation.

For the numerical features, I treated negative or non-finite measurements as missing and applied `log1p` to the valid values. This compressed long tails while retaining large bursts of traffic. I filled missing values with the training median, then standardized each column using the training mean and standard deviation. Each training-size experiment fitted these transformations on its own training subset. [Data preparation](models/data.py)

## 3. Metric

I used macro F1 as the primary metric because both a missed intrusion and a false alarm matter, and the proportion of attacks changed considerably across the capture. I calculated F1 separately for benign and attack flows and averaged the two scores with equal weight. Attack recall gives the fraction of actual attacks detected, while the false-positive rate gives the fraction of benign flows flagged. Both models used an attack probability threshold of 0.5 throughout.

During training, I selected checkpoints by the lowest log loss on the same seeded, class-stratified sample of 100,000 validation flows. Log loss takes the confidence of each prediction into account and penalizes confident mistakes. I then scored the saved checkpoints on the entire validation split, andI also reported the average precision because it measures how well a model ranks attacks across thresholds.

## 4. Work that Influenced my Approach

Lo et al.'s E-GraphSAGE treats flows as graph edges and classifies those edges. I adopted that representation because the label belongs to a particular interaction between hosts. Rossi et al.'s work on temporal graph networks motivated a second design choice. I treated each completed flow as a timed event and limited its neighborhood to earlier events. Luay et al.'s analysis of NetFlow timing also motivated retaining inter-packet arrival statistics and tracking the age of each neighboring flow. [E-GraphSAGE](https://arxiv.org/abs/2103.16329) · [Temporal Graph Networks](https://arxiv.org/abs/2006.10637) · [Temporal Analysis of NetFlow Datasets](https://arxiv.org/abs/2503.04404)

For the generalist, Hollmann et al.'s TabPFN v2 was a good fit for the numerical flow table. It was pretrained on synthetic tabular tasks and uses labeled examples as context for a new prediction. Hu et al.'s low-rank adaptation method gave me a way to specialize its attention layers while keeping the pretrained weights frozen. [TabPFN v2](https://doi.org/10.1038/s41586-024-08328-6) · [LoRA](https://arxiv.org/abs/2106.09685)

## 5. The Model I Built

### How the GNN Classifies One Flow

Consider a target flow from host A to host B. The GNN keeps four separate histories for this connection. It looks up traffic received by A, sent by A, received by B, and sent by B. Each group contains up to the 32 most recent eligible flows within the preceding 120 seconds. An index by endpoint and completion order lets the model retrieve a bounded history even for a busy host. The graph starts fresh at each split boundary, and flows finishing at the same instant as the target cannot enter its history.

```mermaid
flowchart TD
    T["Target flow (19 features)"] --> E["Shared edge encoder (19 to 64)"]
    H["Four endpoint histories"] --> P["Age-weighted mean per group"]
    P --> E
    H --> C["Four log-scaled counts"]
    E --> F["Combine five embeddings and four counts (324 to 64)"]
    C --> F
    F --> R["Residual branch (64 to 128 to 64)"]
    R --> A["Add"]
    F --> A
    A --> O["Benign and attack probabilities"]
```

Within each group, I average the neighbors' measurements using weights that halve every 10 seconds. A flow completed 30 seconds ago receives one-quarter the weight of a flow completed 10 seconds ago. One flow and twenty identical flows have the same weighted mean, even though the burst may matter for detection. I therefore also give the model the number of contributing flows in each group as `log(1 + count)`. An empty group contributes a zero embedding and a zero count, so the classifier can still score a previously unseen endpoint.

This pooling step is where the graph enters the prediction. Earlier flows pass information to the target through a shared endpoint. The target and the four pooled histories then pass through the same linear layer and GELU activation. Sharing the encoder lets a pattern in the 19 measurements have the same representation wherever it appears. Its position among the four groups tells the classifier which endpoint sent or received the traffic.

Each encoding has 64 values, so concatenating the five embeddings and four counts gives 324 inputs, which the fusion layer projects to 64. A residual branch applies layer normalization, expands to 128 units, applies GELU and dropout, and projects back to 64. Adding that update to the fusion output lets the classifier use the original flow representation alongside the learned correction. Finally, layer normalization and a two-output linear classifier produce the logits. At inference, softmax converts them to benign and attack probabilities. The specialist has 39,042 trainable parameters. [Specialist implementation](models/specialist.py)

### Which changes Should Preserve a Prediction?

| Change to the input | How the specialist handles it |
| --- | --- |
| Consistently rename IP addresses | The same flows still share endpoints, so the four neighborhoods and prediction are preserved. IP values serve only as lookup keys. |
| Reorder the already-selected neighbors within a group | Each age stays paired with its flow. The weighted sum, total weight, and count are order-independent, so the pooled representation is preserved up to numerical precision. |
| Shift all timestamps by the same amount within a fixed split | Completion order and elapsed times are preserved. The window and decay depend on relative age, so the selected neighbors and their weights stay the same. |
| Reverse the direction of traffic or change the time between flows | These changes can alter the meaning of the event. Separate incoming and outgoing groups preserve direction, and age weighting preserves the distinction between a recent burst and older activity. |

The order invariance applies after neighbor selection. If multiple older flows tie at the 32-neighbor cutoff, the stable source row order determines which ones enter the group. Similarly, moving a flow across a split boundary changes the history available to it.

### Training and Validation Decisions

I trained with cross-entropy and AdamW in batches of 2,048 flows. As a label-preserving augmentation, I independently dropped historical neighbors with probability 0.10 during training and recomputed the group summaries. This simulates missing records while keeping the target flow and its label intact. I used 0.15 hidden dropout and 0.01 weight decay for regularization. To limit the first updates from random initialization, I warmed up at 0.00025 for one epoch. The rate then reached 0.0005 and followed cosine decay to 0.000025 for smaller adjustments near the end of training. I allowed up to six epochs, with early stopping after two epochs without improvement in monitored validation loss.

The initial GNN gave me a reason to try smaller updates. From epoch 1 to epoch 3 its training loss fell from 0.126 to 0.106, but monitored validation loss rose from 0.357 to 0.504. I halved the peak learning rate and tested changes to the neighborhood, network depth, and dropout. The table compares full validation macro F1 for those trials. [Initial training curves](output/20261205-092226-960967/specialist_curves.csv) · [Experiment log](LOG.md)

| Change tested | Validation macro F1 | Decision |
| --- | ---: | --- |
| Disable history dropout in the initial model | 0.8170 → 0.8006 | Keep the 10% neighbor dropout. |
| Halve the peak learning rate from 0.001 to 0.0005 | 0.8170 → 0.8396 | Keep the smaller updates. |
| Add a second residual block at width 64 | 0.8396 → 0.8118 | Keep one block. A six-block, width-40 model also scored lower at 0.7734. |
| Increase hidden dropout from 0.15 to 0.25 | 0.8396 → 0.8325 | Keep 0.15. |
| Increase the neighbor cap from 16 to 32 at a 120-second window | 0.8376 → 0.8491 | Keep 32 per direction. Shortening the window to 60 seconds with this cap scored 0.8388. |

In the final full-data run, GNN training loss fell from 0.118 to 0.089. Monitored validation loss reached its minimum of 0.321 at epoch 6. For TabPFN, training loss fell slightly in epoch 2 while validation loss rose from 0.960 to 1.799. I therefore kept epoch 6 for the GNN and epoch 1 for TabPFN. The figure shows the training and monitored validation losses for each epoch. [GNN epoch data](output/20261206-115108-768914/specialist_curves.csv) · [TabPFN epoch data](output/20261206-115108-768914/generalist_curves.csv)

![Training and monitored validation loss by epoch for the full-data GNN and TabPFN runs](output/20261206-115108-768914/curves.png)

The 25% GNN run illustrates why I kept the checkpoint with the lowest monitored loss. Its training loss continued to fall through epoch 5, but its validation loss was lowest at epoch 3. Keeping that epoch gave a monitored macro F1 of 0.881, compared with 0.839 at the last epoch. The learning-rate trials tested the peak rate with the same warmup and cosine schedule throughout. The effect of the schedule shape itself remains unmeasured. [25% GNN training curves](output/20261206-214835-965270/specialist_curves.csv)

## 6. The Generalist

I chose TabPFN v2 because each flow was already a row of numerical measurements, the input its pretraining was designed for. Its attention layers relate features within a flow and compare flows across a table. Giving it the same 19 target features as the specialist let me test what tabular pretraining could contribute without constructing a host graph. I froze all 7,244,554 pretrained parameters and fitted rank-8 LoRA updates to the query and value projections in both attention paths of the last four blocks. This gave 16 adapted projections and 49,152 trainable parameters. The update to each frozen weight matrix is the product of two small matrices scaled by `alpha / rank = 16 / 8`. The update starts at zero, so training begins with the pretrained projection.

Fitting millions of flows required a different batching scheme from the GNN. I shuffled the rows within each class and divided them evenly between two halves. From each half, I selected a fixed set of 256 labeled examples, which served as context for batches of up to 2,048 query flows from the opposite half. This let every training flow contribute to the loss once per epoch while keeping its own label out of its context. I trained the adapters with cross-entropy and AdamW, weight decay of 0.01, a peak learning rate of 0.0003, warmup over the first 5% of updates, and cosine decay. The full run took 16,168 updates over two epochs.

For prediction, I merged the selected adapters into the backbone and used a fixed context of 1,024 labeled training flows. I cached the context's attention keys and values and scored up to 4,096 query flows per batch. This kept the evaluation context consistent across the validation and test periods and reduced repeated computation. [Generalist implementation](models/generalist.py) · [Pretrained weights](https://huggingface.co/Prior-Labs/TabPFN-v2-clf)

**Built with PriorLabs-TabPFN.** [Prior Labs license](licenses/TabPFN-v2.txt)

## 7. Results

### Effect of Training-Set Size

I kept the seed, hyperparameters, and validation rows fixed for the four training sizes. For each smaller subset, I took approximately the requested proportion of each training hour's flows in completion order. This retained stretches of consecutive traffic for the GNN. It also changed the traffic mix and the number of optimizer updates per epoch, so the scores reflect all three effects. [Training-size runs](LOG.md#training-set-size)

| Training share | Training flows | GNN validation macro F1 | TabPFN + LoRA validation macro F1 |
| --- | ---: | ---: | ---: |
| 10% | 1,655,420 | 0.8780 | 0.7328 |
| 25% | 4,138,552 | **0.8812** | **0.8190** |
| 50% | 8,277,104 | 0.8202 | 0.7765 |
| 100% | 16,554,209 | 0.8491 | 0.6789 |

Both models had their highest validation macro F1 at 25%. For the final comparison, I used the checkpoints trained on all eligible training flows and evaluated that pair once on the held-out period. The 25% results answer the separate question of how validation performance changed with training size. [Best validation run](output/20261206-214835-965270/validation_metrics.json) · [Full-data run settings](output/20261206-115108-768914/settings.json)

### Held-Out Performance & Compute

Both final models trained in Slurm job `708420`, using seed 0, one NVIDIA A100 PCIe 40 GB GPU, and eight CPU threads. Job `708466` loaded their saved weights and scored the 2,387,620 test flows. The stored GNN and adapter files are the checkpoints used for these results. [GNN weights](output/20261206-115108-768914/specialist.pt) · [TabPFN adapter weights](output/20261206-115108-768914/generalist.pt)

| Measure | Temporal GNN | TabPFN v2 + LoRA |
| --- | ---: | ---: |
| Validation macro F1 | 0.8491 | 0.6789 |
| **Test macro F1** | **0.4858** | **0.4780** |
| Test average precision | 0.3298 | 0.0850 |
| Test log loss | 0.4847 | 0.5491 |
| Test attack recall | 1.40% | 0.29% |
| Test false-positive rate | 1.32% | 0.55% |
| Trainable parameters | 39,042 | 49,152 |
| Selected epoch / epochs trained | 6 / 6 | 1 / 2 |
| Training time | 7 min 11 s | 15 min 47 s |
| Test prediction time | 3.0 s | 21.1 s |
| Peak GPU allocation during training and validation | 3.586 GiB | 0.899 GiB |

Training time includes validation monitoring after each epoch. Shared data preparation took 38.0 seconds, and building the training and validation graphs took another 4.1 seconds. Test setup took 0.49 seconds for the GNN and 2.02 seconds for TabPFN before the prediction times shown above. [Validation results](output/20261206-115108-768914/validation_metrics.json) · [Test results and confusion matrices](output/20261206-115108-768914/test_metrics.json)

## 8. Interpretation

The GNN caught 2,978 of the 213,368 test attacks and flagged 28,722 benign flows. TabPFN caught 614 attacks and flagged 11,947 benign flows. Consequently, the GNN caught more attacks at the cost of more false alarms. Its average precision of 0.3298 also shows better ranking across thresholds. Nevertheless, both models missed more than 98% of attacks at the fixed cutoff. Predicting benign for every flow would have achieved 0.4766 macro F1 on this split, close to both final scores.

The primary conributing factor to this drop is I grouped the attack-labeled rows in the original Parquet file by their `Attack` category, using the same start and end cutoffs as the models. Training contained DDoS, scanning, injection, and DoS. Validation contained XSS, DDoS, and password attacks. The held-out period contained 203,384 backdoor flows, 6,013 man-in-the-middle flows, and 3,971 ransomware flows. Every test attack belonged to a category absent from training and validation, and backdoors accounted for 95.3% of test attacks. The task was binary throughout, so detecting those flows required the models to recognize traffic patterns that transferred across attack types.

The lower attack share on the test days affects precision. Recall, however, is calculated among actual attack flows. GNN recall fell from 84.13% on validation to 1.40% on test, and TabPFN recall fell from 57.46% to 0.29%. Those drops show how rarely either model recognized the later attacks at the same cutoff.

The choice of split also mattered when comparing these results with published scores. With a random split, flows from the same attack campaign can appear on both sides of the evaluation. Nguyen et al. found that 87.1% of the 93 studies they reviewed omitted temporal splitting. In their own experiments, they found NF-ToN-IoT-v3 runs with validation macro F1 near 0.94 and test scores between 0.375 and 0.621. Their results help put the size of the drop here in context, although the model configurations and split definitions differ. [Nguyen et al., Sections 6 and 9.7](https://www.techscience.com/cmc/online/detail/28882)

For this capture, the specialist ranked attacks better and predicted faster. Its endpoint histories gave it access to recent activity around a flow. TabPFN drew on pretrained features and labeled examples and used less GPU memory. Because the two models differ in both their inputs and architectures, the experiment measures their overall performance. Isolating the benefit of graph history would require comparing the same GNN with and without that history.

For future considerations to improve detection on later traffic, I would start by training on additional captures that cover a wider range of attack families. For the training-size experiments, I would randomly select windows from different points in each training hour and repeat the runs with several seeds. This would preserve the order of flows within each window and show how much the 25% result depends on which traffic is sampled. I would also use validation data to choose a decision threshold that catches more attacks at an acceptable false-positive rate, then evaluate those changes on a new held-out period.

## Reproducing the HPC Runs

The final setup used Python 3.11.15, PyTorch 2.15.0+cu132, and TabPFN 8.1.0. The repository contains the training code, HPC batch script, saved checkpoints, and results. The script obtains the public Parquet file and the original TabPFN weights when they are missing. [Dependencies](requirements.txt) · [Slurm script](run_hpc.sh) · [Experiment settings](config.json)

1. From the Tech HPC login node, clone the repository and enter it.

   ```bash
   git clone https://github.com/doeverett42/AI-Intrusion-Detector.git
   cd AI-Intrusion-Detector
   ```

2. For a new full training run, set `trained_run` to `null`, `model` to `"both"`, and `training_fraction` to `1.0` in `config.json`. For a training-size trial, change only the fraction to `0.10`, `0.25`, or `0.50`. Run the following command from the repo root.

   ```bash
   bash run_hpc.sh
   ```

3. The job log prints the new timestamped run directory. Each run saves its exact settings, weights, epoch curves, and full validation metrics there. Replace `12345` below with the submitted job ID.

   ```bash
   squeue -u "$USER"
   tail -F output/netflow-12345.log
   ```

4. To evaluate a newly trained pair, set `trained_run` to its run directory in `config.json` and submit with `bash run_hpc.sh` again. The evaluator loads the saved settings, verifies the data and checkpoint hashes, rebuilds the training-fitted transformations, and writes `test_metrics.json`. The checked-in configuration points to the completed full-data run. Its test metrics are already available in the results table above, and the evaluator protects that file from replacement.

<details>
<summary>Reproduce the attack-category counts in Section 8</summary>

Run this from the repo root after the HPC setup downloads the data. It reads four columns and counts the labeled attacks in each period.

```bash
.venv-hpc/bin/python - <<'PY'
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from models.data import END, LABEL, START, flow_times

config = json.loads(Path("config.json").read_text())
validation, test = [
    pd.Timestamp(config["split"][key], tz="UTC").value // 1_000_000
    for key in ("validation_start", "test_start")
]
counts = {name: Counter() for name in ("train", "validation", "test")}
archive = pq.ParquetFile(config["dataset"])
for batch in archive.iter_batches(columns=[START, END, LABEL, "Attack"]):
    frame = batch.to_pandas()
    start, end, valid = flow_times(frame)
    attack = valid & (frame[LABEL] == 1)
    periods = {
        "train": end < validation,
        "validation": (start >= validation) & (end < test),
        "test": start >= test,
    }
    for name, period in periods.items():
        counts[name].update(frame.loc[attack & period, "Attack"].value_counts().to_dict())

for name, families in counts.items():
    print(name, families.most_common())
PY
```

</details>