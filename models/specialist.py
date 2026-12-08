# ------------------------------------------------------------------------------
# Specialist model: temporal GNN for binary flow classification
#
# A completed flow is a directed edge. At each endpoint, gather up to 32
# incoming and 32 outgoing flows completed strictly earlier, within 120 s.
# Addresses identify neighbors only. Pool each group by age (10 s half-life)
# and retain its log1p count. A missing group contributes a zero embedding.
#
# The shared 19-to-64 encoder maps the target and four pooled histories.
# Five embeddings and four counts give 324 inputs to the 64-unit fusion layer.
# One residual block (64 -> 128 -> 64) precedes the two-class output.
# Train all 39,042 parameters from scratch with AdamW, peak rate 0.0005,
# weight decay 0.01, history dropout 0.10, and hidden dropout 0.15.
#
# Highest validation macro F1: 0.8812 at 25% training data (epoch 3).
# Final full-data checkpoint: epoch 6, validation 0.8491, held-out test 0.4858.
# Run settings and checkpoint paths are listed in the README.
#
# References
# Lo et al. (2022). E-GraphSAGE.
# https://arxiv.org/abs/2103.16329
# Rossi et al. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs.
# https://arxiv.org/abs/2006.10637
# ------------------------------------------------------------------------------

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import DESTINATION, END, SOURCE, score


DIRECTIONS = 4

# Index earlier traffic by endpoint so each batch can gather its neighbors.
class FlowGraph:
    # Build incoming and outgoing indexes from flows sorted by completion time.
    def __init__(self, frame, features, settings, device):
        completion_times = frame[END].to_numpy(dtype=np.int64, copy=True)
        if (completion_times[1:] < completion_times[:-1]).any():
            raise ValueError("Sort flows by completion time before building their graph")

        self.features = torch.as_tensor(features, device=device)
        self.ends = torch.from_numpy(completion_times).to(device)
        self.history_ms = settings["history_ms"]
        self.offsets = torch.arange(settings["neighbors_per_direction"], device=device)
        self.stride = len(frame) + 1

        # Use endpoint IDs as lookup keys for the incoming and outgoing indexes.
        endpoints = pd.concat([frame[SOURCE], frame[DESTINATION]], ignore_index=True)
        codes = pd.factorize(endpoints, sort=False)[0] + 1
        sources, destinations = np.split(codes, 2)
        self.sources = torch.from_numpy(sources).to(device)
        self.destinations = torch.from_numpy(destinations).to(device)

        # Sort the keys by endpoint and then by completion order.
        row_numbers = np.arange(len(frame), dtype=np.int64)
        outgoing = np.sort(sources * self.stride + row_numbers)
        self.outgoing = torch.from_numpy(outgoing).to(device)
        incoming = np.sort(destinations * self.stride + row_numbers)
        self.incoming = torch.from_numpy(incoming).to(device)

    # Return earlier neighbors for an endpoint, their ages, and a mask for valid entries.
    def get_neighbors(self, endpoint, events, first_row_at_time, end):
        cursor = torch.searchsorted(events, endpoint * self.stride + first_row_at_time)
        positions = cursor[:, None] - 1 - self.offsets
        keys = events[positions.clamp_min(0)]
        rows = keys % self.stride
        age = end[:, None] - self.ends[rows]

        present = (positions >= 0) & (endpoint[:, None] != 0)
        present &= (
            (keys // self.stride == endpoint[:, None])
            & (age > 0)
            & (age <= self.history_ms)
        )

        return rows, age.masked_fill(~present, 0), present

    # Gather the target features and four groups of neighbors for each flow in the batch.
    def model_inputs(self, rows):
        end = self.ends[rows]
        # Start at the first row for each timestamp to keep the history strictly earlier.
        first_row_at_time = torch.searchsorted(self.ends, end)

        source = self.sources[rows]
        destination = self.destinations[rows]
        directions = (
            (source, self.incoming),
            (source, self.outgoing),
            (destination, self.incoming),
            (destination, self.outgoing)
        )
        neighbors = [
            self.get_neighbors(host, events, first_row_at_time, end)
            for host, events in directions
        ]

        # Stack neighbor indices, ages, and masks as [batch, direction, neighbor].
        indices, ages, present = (torch.stack(parts, dim=1) for parts in zip(*neighbors))
        return self.features[rows], self.features[indices], ages, present


class ResidualBlock(nn.Module):
    # Build a branch that expands the features and projects them back to the input width.
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width)
        )

    # Add the learned update to the original features through the skip connection.
    def forward(self, features):
        return features + self.branch(features)


class FlowGNN(nn.Module):
    # Build the shared edge encoder, history fusion layer, and residual classifier.
    def __init__(self, in_features, settings):
        super().__init__()
        width = settings["width"]
        dropout = settings["dropout"]
        self.history_half_life_ms = settings["history_half_life_ms"]
        self.history_dropout = settings["history_dropout"]

        self.edge_encoder = nn.Sequential(nn.Linear(in_features, width), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear((1 + DIRECTIONS) * width + DIRECTIONS, width),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.blocks = nn.Sequential(*[
            ResidualBlock(width, dropout) for _ in range(settings["residual_blocks"])
        ])
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    # Pool the endpoint history and classify the target flow.
    def forward(self, target, history, ages, present):
        # Drop some historical neighbors during training to simulate gaps in the capture.
        if self.training and self.history_dropout:
            present = present & (
                torch.rand(present.shape, device=present.device) >= self.history_dropout
            )

        # Pool over the neighbor axis to get one feature vector per direction.
        weights = torch.exp2(-ages / self.history_half_life_ms) * present
        totals = weights.sum(dim=2, keepdim=True)
        pooled = (history * weights.unsqueeze(-1)).sum(dim=2) / totals.clamp_min(1e-12)
        counts = present.sum(dim=2)

        # Use zero embeddings for directions with no history.
        context = self.edge_encoder(pooled).masked_fill(counts.unsqueeze(-1) == 0, 0)
        target_embedding = self.edge_encoder(target)
        flow = self.fuse(
            torch.cat([target_embedding, context.flatten(1), counts.log1p()], dim=1)
        )

        return self.classifier(self.blocks(flow))

# Return benign and attack probabilities in batches for the requested rows.
def predict(model, graph, batch_size, rows=None):
    model.eval()
    device = graph.features.device
    count = len(graph.features) if rows is None else len(rows)
    probabilities = np.empty((count, 2), dtype=np.float32)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            batch = (
                torch.arange(start, stop, device=device)
                if rows is None
                else torch.as_tensor(rows[start:stop], device=device)
            )
            logits = model(*graph.model_inputs(batch))
            probabilities[start:stop] = logits.float().softmax(dim=1).cpu().numpy()

    return probabilities


# Return the learning-rate multiplier for the current epoch using warmup and cosine decay.
def learning_rate_factor(epoch, epochs, warmup_epochs):
    if epoch < warmup_epochs:
        return (epoch + 1) / (warmup_epochs + 1)
    progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs - 1)
    return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2


# Train on each flow once in shuffled order and return the mean loss for the epoch.
def train_epoch(model, graph, labels, batch_size, optimizer, loss_fn, generator, amp):
    model.train()
    total_loss = torch.zeros((), device=labels.device)
    order = torch.randperm(len(labels), generator=generator, device=labels.device)

    for rows in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(*graph.model_inputs(rows))
            loss = loss_fn(logits.float(), labels[rows])
        loss.backward()
        optimizer.step()

        # Weight each batch loss by the number of flows it contains.
        total_loss += loss.detach() * len(rows)

    return total_loss.item() / len(labels)


# Train the GNN from scratch and reload the checkpoint with the lowest validation log loss.
def train(
    train_graph, train_labels, val_graph, val_labels,
    settings, seed, monitor_rows, checkpoint
):
    device = train_graph.features.device
    torch.manual_seed(seed)
    model = FlowGNN(train_graph.features.shape[1], settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    epochs = settings["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: learning_rate_factor(epoch, epochs, settings["warmup_epochs"])
    )
    loss_fn = nn.CrossEntropyLoss()
    batch_size = settings["batch_size"]
    labels = torch.as_tensor(train_labels, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    monitored_labels = val_labels if monitor_rows is None else val_labels[monitor_rows]

    history = []
    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_graph, labels, batch_size, optimizer, loss_fn, generator, amp
        )
        validation = score(
            monitored_labels, predict(model, val_graph, batch_size, monitor_rows)
        )
        validation_loss = validation["loss"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_macro_f1": validation["macro_f1"],
            "learning_rate": scheduler.get_last_lr()[0]
        })
        print(
            f"GNN epoch {epoch}: train loss {train_loss:.4f}, "
            f"validation loss {validation_loss:.4f}",
            flush=True
        )

        # Replace the checkpoint when validation loss improves.
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        elif epoch - best_epoch >= settings["patience"]:
            break

        if epoch < epochs:
            scheduler.step()

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model, best_epoch, history
