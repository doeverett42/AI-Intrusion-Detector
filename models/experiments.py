# run both models on the same full-data splits and record their checkpoints and metrics
# reload the selected run to score the held-out test period once

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from . import data, specialist
from .settings import check_config


ROOT = Path(__file__).resolve().parents[1]
RUN_FORMAT = 2


def read_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def save_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def choose_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The CUDA PyTorch build and an allocated GPU are required for device cuda")
    return requested


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def run_specialist(frames, features, labels, config, device, output_dir, monitor):
    settings = config["specialist"]
    start_time = perf_counter()
    train_graph = specialist.FlowGraph(frames["train"], features["train"], settings, device)
    val_graph = specialist.FlowGraph(frames["validation"], features["validation"], settings, device)
    device_sync(device)
    graph_seconds = perf_counter() - start_time

    start_time = perf_counter()
    model, best_epoch, curves = specialist.train(
        train_graph, labels["train"], val_graph, labels["validation"], settings,
        config["seed"], monitor, output_dir / "specialist.pt"
    )
    device_sync(device)
    training_seconds = perf_counter() - start_time
    start_time = perf_counter()
    probabilities = specialist.predict(model, val_graph, settings["batch_size"])
    return probabilities, curves, {
        "training_seconds": round(training_seconds, 3),
        "validation_prediction_seconds": round(perf_counter() - start_time, 3),
        "graph_seconds": round(graph_seconds, 3),
        "best_epoch": best_epoch,
        "epochs_run": len(curves),
        "trainable_parameters": sum(p.numel() for p in model.parameters())
    }


def run_generalist(features, labels, config, device, output_dir, monitor):
    from . import generalist

    settings = config["generalist"]
    start_time = perf_counter()
    model, context, curves, details = generalist.train(
        features["train"], labels["train"], features["validation"], labels["validation"],
        ROOT / config["checkpoint"], settings, config["seed"], device, monitor, output_dir / "generalist.pt"
    )
    device_sync(device)
    details["training_seconds"] = round(perf_counter() - start_time, 3)
    start_time = perf_counter()
    probabilities = generalist.predict(model, context, features["validation"], settings["prediction_batch_size"])
    details["validation_prediction_seconds"] = round(perf_counter() - start_time, 3)
    details["tabpfn_version"] = version("tabpfn")
    return probabilities, curves, details


def save_curve_plot(path, histories):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, history in histories.items():
        label = "GNN" if name == "specialist" else "TabPFN v2 + LoRA"
        axes[0].plot(history["epoch"], history["train_loss"], marker=".", label=label)
        axes[1].plot(history["epoch"], history["validation_loss"], marker=".", label=label)
    for axis, title in zip(axes, ("Training loss", "Monitored validation log loss"), strict=True):
        axis.set(title=title, xlabel="Epoch", ylabel="Loss")
        axis.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        axis.legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def train_models(config):
    device = choose_device(config["device"])
    set_seed(config["seed"])
    dataset = ROOT / config["dataset"]
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    models = ("specialist", "generalist") if config["model"] == "both" else (config["model"],)
    checkpoint_sha256 = None
    if "generalist" in models:
        checkpoint = ROOT / config["checkpoint"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"TabPFN v2 checkpoint not found: {checkpoint}")
        checkpoint_sha256 = checksum(checkpoint)

    start_time = perf_counter()
    dataset_sha256 = checksum(dataset)
    frames, split_details = data.load_splits(
        dataset, config["split"], training_fraction=config["training_fraction"]
    )
    features, labels, feature_names = data.prepare(frames, config["preprocessing"])
    preparation_seconds = round(perf_counter() - start_time, 3)

    # share one validation sample for checkpoint selection, then score the full validation interval
    requested = config["validation_monitor_rows"]
    monitor = None
    if 0 < requested < len(labels["validation"]):
        monitor = data.stratified_rows(labels["validation"], requested, config["seed"])
    monitor_count = len(labels["validation"]) if monitor is None else len(monitor)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output_dir = ROOT / (config["output_dir"] or f"output/{run_id}")
    output_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "run_format": RUN_FORMAT,
        "config": config,
        "dataset_sha256": dataset_sha256,
        "pretrained_checkpoint_sha256": checkpoint_sha256,
        "features": feature_names,
        "device": device,
        "compute_device": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "preparation_seconds": preparation_seconds,
        "primary_metric": data.PRIMARY_METRIC,
        "attack_threshold": data.THRESHOLD,
        "validation_monitor_rows": monitor_count,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": version("scikit-learn"),
        **split_details
    }
    save_json(output_dir / "settings.json", settings)
    print(
        f"{len(labels['train']):,} of {split_details['available_training_rows']:,} training flows and "
        f"{len(labels['validation']):,} validation flows on {device}",
        flush=True
    )
    print(f"Run directory: {output_dir}", flush=True)

    scores = {}
    histories = {}
    for name in models:
        print(f"\nTraining {name}", flush=True)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if name == "specialist":
            probabilities, curves, details = run_specialist(frames, features, labels, config, device, output_dir, monitor)
        else:
            probabilities, curves, details = run_generalist(features, labels, config, device, output_dir, monitor)

        if device == "cuda":
            details["peak_allocated_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        details["weights_sha256"] = checksum(output_dir / f"{name}.pt")
        histories[name] = pd.DataFrame(curves)
        histories[name].to_csv(output_dir / f"{name}_curves.csv", index=False)
        scores[name] = {**data.score(labels["validation"], probabilities), **details}
        save_json(output_dir / "validation_metrics.json", scores)
        print(f"{name} full validation macro F1: {scores[name]['macro_f1']:.4f}", flush=True)
        del probabilities

    save_curve_plot(output_dir / "curves.png", histories)
    return output_dir


def score_test_models(output_dir, frames, features, labels, config, device, checkpoint, validation):
    from . import generalist

    scores = {}
    specialist_settings = config["specialist"]
    start_time = perf_counter()
    graph = specialist.FlowGraph(frames["test"], features["test"], specialist_settings, device)
    model = specialist.FlowGNN(features["train"].shape[1], specialist_settings).to(device)
    model.load_state_dict(torch.load(output_dir / "specialist.pt", map_location=device, weights_only=True))
    device_sync(device)
    setup_seconds = perf_counter() - start_time

    start_time = perf_counter()
    probabilities = specialist.predict(model, graph, specialist_settings["batch_size"])
    scores["specialist"] = {
        "test_setup_seconds": round(setup_seconds, 3),
        "test_prediction_seconds": round(perf_counter() - start_time, 3),
        **data.score(labels["test"], probabilities)
    }
    del model, graph, probabilities

    generalist_settings = config["generalist"]
    start_time = perf_counter()
    weights = torch.load(output_dir / "generalist.pt", map_location="cpu", weights_only=True)
    model, context = generalist.restore(
        checkpoint, weights, features["train"], labels["train"], generalist_settings, config["seed"], device
    )
    device_sync(device)
    setup_seconds = perf_counter() - start_time

    start_time = perf_counter()
    probabilities = generalist.predict(model, context, features["test"], generalist_settings["prediction_batch_size"])
    scores["generalist"] = {
        "test_setup_seconds": round(setup_seconds, 3),
        "test_prediction_seconds": round(perf_counter() - start_time, 3),
        **data.score(labels["test"], probabilities)
    }
    for name, metrics in scores.items():
        for key in ("best_epoch", "trainable_parameters", "training_seconds"):
            metrics[key] = validation[name][key]
    return scores


def evaluate_final(output_dir):
    """Score the held-out split using a completed full-data run."""
    settings = read_json(output_dir / "settings.json")
    if settings.get("run_format") != RUN_FORMAT:
        raise ValueError("Choose a completed run from the current full-dataset pipeline")
    config = check_config(settings["config"])
    result_path = output_dir / "test_metrics.json"
    if result_path.exists():
        raise FileExistsError(f"Final test metrics already exist at {result_path}")

    validation = read_json(output_dir / "validation_metrics.json")
    if validation.keys() != {"specialist", "generalist"}:
        raise ValueError("The chosen run needs validation results for both models")
    for name in validation:
        if checksum(output_dir / f"{name}.pt") != validation[name]["weights_sha256"]:
            raise ValueError(f"The saved {name} weights differ from the trained run")

    dataset = ROOT / config["dataset"]
    checkpoint = ROOT / config["checkpoint"]
    if checksum(dataset) != settings["dataset_sha256"]:
        raise ValueError("The dataset file has changed since the training run")
    if checksum(checkpoint) != settings["pretrained_checkpoint_sha256"]:
        raise ValueError("The original TabPFN checkpoint has changed since the training run")

    # avoid opening the test split twice if jobs start together
    lock = output_dir / ".test.lock"
    with lock.open("x") as file:
        file.write("Final test evaluation in progress\n")
    try:
        if result_path.exists():
            raise FileExistsError(f"Final test metrics already exist at {result_path}")
        device = choose_device(config["device"])
        set_seed(config["seed"])
        frames, split_details = data.load_splits(
            dataset, config["split"], include_test=True, training_fraction=config["training_fraction"]
        )
        for name, summary in settings["splits"].items():
            if summary["sha256"] != split_details["splits"][name]["sha256"]:
                raise ValueError(f"The {name} flows differ from the training run")

        # rebuild train-only transforms and evaluation contexts from the saved training subset
        del frames["validation"]
        features, labels, feature_names = data.prepare(frames, config["preprocessing"])
        if feature_names != settings["features"]:
            raise ValueError("The prepared feature columns differ from the training run")
        scores = score_test_models(output_dir, frames, features, labels, config, device, checkpoint, validation)
        save_json(result_path, {"device": device, "test": split_details["splits"]["test"], "models": scores})
    finally:
        lock.unlink()

    for name, metrics in scores.items():
        print(f"{name} test macro F1: {metrics['macro_f1']:.4f}", flush=True)
    return output_dir


def run_experiment(config):
    if isinstance(config, dict) and config.get("trained_run") is not None:
        run_path = config["trained_run"]
        if not isinstance(run_path, str) or not run_path.strip():
            raise ValueError("Set trained_run to the path of a completed run or null")
        return evaluate_final(ROOT / run_path)
    return train_models(check_config(config))


def run_from_file(path="config.json"):
    return run_experiment(read_json(ROOT / path))


if __name__ == "__main__":
    run_from_file()
