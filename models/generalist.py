# ------------------------------------------------------------------------------
# Generalist model: TabPFN v2 with LoRA for binary flow classification
#
# Freeze 7,244,554 pretrained parameters. In each of the last four blocks,
# adapt the query and value projections in both feature and row attention.
# Rank 8 and alpha 16 give 49,152 trainable parameters across 16 projections.
# Fit these adapters with AdamW, peak rate 0.0003, and weight decay 0.01.
#
# Each training batch has up to 2,048 query flows and 256 labeled examples
# from the opposite half of the training split. At inference, merge the LoRA
# updates into the backbone and cache one fixed 1,024-flow training context.
#
# Highest validation macro F1: 0.8190 at 25% training data (epoch 1).
# Final full-data checkpoint: epoch 1, validation 0.6789, held-out test 0.4780.
# Run settings and checkpoint paths are listed in the README.
#
# References
# Hollmann et al. (2025). Accurate predictions on small data with a tabular foundation model.
# https://doi.org/10.1038/s41586-024-08328-6
# Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.
# https://arxiv.org/abs/2106.09685
# ------------------------------------------------------------------------------

import math

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from .data import score, stratified_rows

# Add a trainable low-rank update to a frozen weight matrix.
class LoRAWeight(nn.Module):
    # Initialize the two low-rank matrices and set the scale of their update.
    def __init__(self, weight, rank, alpha):
        super().__init__()
        out_features, in_features = weight.shape
        if rank > min(out_features, in_features):
            raise ValueError("lora_rank exceeds the size of a TabPFN attention projection")

        self.down = nn.Parameter(weight.new_empty((rank, in_features)))
        self.up = nn.Parameter(weight.new_zeros((out_features, rank)))
        self.scale = alpha / rank

        # A zero up matrix keeps the initial update at zero.
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    # Add the scaled product of the adapter matrices to the projection weight.
    def forward(self, weight):
        return weight + (self.up @ self.down) * self.scale


# Freeze the backbone and attach LoRA to the query and value projections in the last blocks.
def add_adapters(model, settings):
    model.requires_grad_(False)
    depth = settings["lora_layers"]
    if depth > len(model.blocks):
        raise ValueError(f"lora_layers exceeds the {len(model.blocks)} blocks in the checkpoint")

    for block in model.blocks[-depth:]:
        for attention in (
            block.per_sample_attention_between_features,
            block.per_column_attention_between_cells
        ):
            for projection in (attention.q_projection, attention.v_projection):
                update = LoRAWeight(
                    projection.weight, settings["lora_rank"], settings["lora_alpha"]
                )
                parametrize.register_parametrization(projection, "weight", update)


# Load the TabPFN v2 classifier and attach its configured adapters.
def load_backbone(checkpoint, settings, device):
    # TabPFN 8.1.0 exposes the native v2 module and its attention cache.
    from tabpfn.architectures.tabpfn_v2 import TabPFNV2
    from tabpfn.model_loading import load_model

    model, _, _, _ = load_model(path=checkpoint, cache_trainset_representation=False)
    if not isinstance(model, TabPFNV2) or model.n_out < 2:
        raise ValueError("Choose a pretrained TabPFN v2 classification checkpoint")

    model = model.to(device)
    add_adapters(model, settings)
    return model


# Copy the trainable adapter weights to the CPU for checkpointing.
def adapter_state(model):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


# Check the saved adapter names and shapes, then load the weights.
def restore_adapters(model, state):
    adapters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if adapters.keys() != state.keys():
        raise ValueError("The LoRA checkpoint does not match the expected attention projections")

    with torch.no_grad():
        for name, parameter in adapters.items():
            if parameter.shape != state[name].shape:
                raise ValueError(f"Wrong LoRA shape for {name}")
            parameter.copy_(state[name])


# Fold the LoRA updates into the projection weights for evaluation.
def merge_adapters(model):
    with torch.no_grad():
        for layer in list(model.modules()):
            if parametrize.is_parametrized(layer, "weight"):
                parametrize.remove_parametrizations(
                    layer, "weight", leave_parametrized=True
                )

    return model.eval()


# Sample labeled training flows by class for the prediction context.
def select_context(features, labels, rows, seed):
    indices = stratified_rows(labels, rows, seed)
    return features[indices], labels[indices]


# Shuffle each class and divide its rows between two disjoint training halves.
def training_partitions(labels, seed):
    rng = np.random.default_rng(seed)
    benign = rng.permutation(np.flatnonzero(labels == 0))
    attacks = rng.permutation(np.flatnonzero(labels == 1))
    return [np.concatenate([benign[half::2], attacks[half::2]]) for half in range(2)]


# Add the table axis expected by TabPFN.
def to_table(features, labels, device):
    # Features are [rows, tables, features] and labels are [labeled rows, tables].
    x = torch.as_tensor(features, device=device).unsqueeze(1)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device).unsqueeze(1)
    return x, y


# Return benign and attack probabilities in flow order using a shared context.
def predict(model, context, features, batch_size):
    model.eval()
    device = next(model.parameters()).device
    context_x, context_y = to_table(*context, device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    probabilities = np.empty((len(features), 2), dtype=np.float32)

    # Reuse the context's attention keys and values for every query batch.
    with (
        torch.inference_mode(),
        parametrize.cached(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp)
    ):
        _, cache = model(context_x, context_y, return_kv_cache=True)
        for start in range(0, len(features), batch_size):
            stop = min(start + batch_size, len(features))
            query = torch.as_tensor(features[start:stop], device=device).unsqueeze(1)
            logits = model(query, None, kv_cache=cache, x_is_test_only=True)
            # Class 0 is benign and class 1 is attack.
            probabilities[start:stop] = (
                logits[:, 0, :2].float().softmax(dim=-1).cpu().numpy()
            )

    return probabilities


# Warm up for roughly 5 percent of updates, then use cosine decay.
def learning_rate_factor(step, total_steps):
    warmup = max(1, total_steps // 20)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2


# Fit the LoRA weights and reload the adapter checkpoint with the lowest validation log loss.
def train(
    train_features, train_labels, val_features, val_labels,
    base_checkpoint, settings, seed, device, monitor_rows, checkpoint
):
    torch.manual_seed(seed)
    model = load_backbone(base_checkpoint, settings, device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameter_count = sum(parameter.numel() for parameter in parameters)
    frozen_count = sum(
        parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    # Draw a fixed set of labeled examples from each half.
    rng = np.random.default_rng(seed)
    parts = training_partitions(train_labels, seed)
    contexts = []
    for index, rows in enumerate(parts):
        context_rows = rows[stratified_rows(
            train_labels[rows], settings["training_context_rows"], seed + index
        )]
        contexts.append(
            to_table(train_features[context_rows], train_labels[context_rows], device)
        )

    batch_size = settings["batch_size"]
    total_steps = settings["epochs"] * sum(math.ceil(len(rows) / batch_size) for rows in parts)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: learning_rate_factor(step, total_steps)
    )
    loss_fn = nn.CrossEntropyLoss()

    # Score the monitored validation rows using one fixed training context.
    context = select_context(
        train_features, train_labels, settings["inference_context_rows"], seed
    )
    monitored_features = val_features if monitor_rows is None else val_features[monitor_rows]
    monitored_labels = val_labels if monitor_rows is None else val_labels[monitor_rows]
    amp = torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()

    history = []
    best_epoch = 0
    best_loss = float("inf")
    step = 0

    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss = torch.zeros((), device=device)

        # Use each row as a query once per epoch with labeled context from the other half.
        for index, rows in enumerate(parts):
            rng.shuffle(rows)
            context_x, context_y = contexts[1 - index]

            for start in range(0, len(rows), batch_size):
                query_rows = rows[start:start + batch_size]
                query, targets = to_table(
                    train_features[query_rows], train_labels[query_rows], device
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    logits = model(torch.cat([context_x, query], dim=0), context_y)
                    loss = loss_fn(logits[:, 0, :2].float(), targets[:, 0].long())
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += loss.detach() * len(query_rows)
                step += 1
                if step % 1000 == 0:
                    print(f"TabPFN optimizer step {step:,}/{total_steps:,}", flush=True)

        train_loss = total_loss.item() / len(train_labels)
        probabilities = predict(
            model, context, monitored_features, settings["prediction_batch_size"]
        )
        validation = score(monitored_labels, probabilities)
        validation_loss = validation["loss"]
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_macro_f1": validation["macro_f1"],
            "learning_rate": scheduler.get_last_lr()[0],
            "optimizer_steps": step
        })
        print(
            f"TabPFN epoch {epoch}: train loss {train_loss:.4f}, "
            f"validation loss {validation_loss:.4f}",
            flush=True
        )

        # Write the adapter weights to a temporary file before replacing the checkpoint.
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(adapter_state(model), temporary)
            temporary.replace(checkpoint)
        elif epoch - best_epoch >= settings["patience"]:
            break

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Check that training changed at least one up matrix from zero.
    if not any(
        tensor.count_nonzero().item()
        for name, tensor in weights.items()
        if name.endswith(".up")
    ):
        raise RuntimeError("The TabPFN LoRA updates stayed zero")

    restore_adapters(model, weights)
    details = {
        "adaptation": "LoRA",
        "trainable_parameters": parameter_count,
        "frozen_parameters": frozen_count,
        "training_context_rows": [len(x) for x, _ in contexts],
        "inference_context_rows": len(context[1]),
        "training_queries_per_epoch": len(train_labels),
        "optimizer_steps": step,
        "epochs_run": len(history),
        "best_epoch": best_epoch
    }

    return merge_adapters(model), context, history, details


# Reload the fine-tuned classifier and rebuild its labeled prediction context.
def restore(base_checkpoint, weights, train_features, train_labels, settings, seed, device):
    model = load_backbone(base_checkpoint, settings, device)
    restore_adapters(model, weights)
    context = select_context(
        train_features, train_labels, settings["inference_context_rows"], seed
    )
    return merge_adapters(model), context
