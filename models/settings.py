# validate the full-data HPC settings and fill in omitted defaults

from datetime import date
import math


DEFAULT_CONFIG = {
    "dataset": "data/NF-ToN-IoT-v3.parquet",
    "checkpoint": "data/tabpfn-v2-classifier-v2_default.ckpt",
    "model": "both",
    "device": "cuda",
    "seed": 0,
    "training_fraction": 1.0,
    "validation_monitor_rows": 100_000,
    "output_dir": None,
    "split": {"validation_start": "2019-04-26", "test_start": "2019-04-28"},
    "preprocessing": {"log_numeric": True, "standardize": True},
    "specialist": {
        "width": 64,
        "residual_blocks": 1,
        "neighbors_per_direction": 16,
        "history_ms": 60_000,
        "history_half_life_ms": 10_000,
        "history_dropout": 0.1,
        "dropout": 0.15,
        "batch_size": 2048,
        "epochs": 6,
        "patience": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.01,
        "warmup_epochs": 1
    },
    "generalist": {
        "training_context_rows": 256,
        "inference_context_rows": 1024,
        "batch_size": 2048,
        "prediction_batch_size": 4096,
        "epochs": 2,
        "patience": 1,
        "learning_rate": 0.0003,
        "weight_decay": 0.01,
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_layers": 4
    }
}


def merge_settings(defaults, overrides, name):
    if not isinstance(overrides, dict):
        raise ValueError(f"{name} must be a JSON object")
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Unknown {name} keys: {', '.join(sorted(unknown))}")
    return {**defaults, **overrides}


def check_integers(settings, names, minimum):
    for name in names:
        if type(settings[name]) is not int or settings[name] < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")


def check_optimizer(settings):
    for name in ("learning_rate", "weight_decay"):
        value = settings[name]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, nonnegative number")
    if settings["learning_rate"] == 0:
        raise ValueError("learning_rate must be greater than zero")


def check_config(config):
    """Resolve the training settings before loading data or model weights."""
    if not isinstance(config, dict):
        raise ValueError("Expected a JSON object for the run settings")
    settings = merge_settings(
        DEFAULT_CONFIG, {k: v for k, v in config.items() if k not in ("_description", "trained_run")}, "config"
    )
    for name in ("split", "preprocessing", "specialist", "generalist"):
        settings[name] = merge_settings(DEFAULT_CONFIG[name], settings[name], name)

    if settings["model"] not in ("both", "specialist", "generalist"):
        raise ValueError("Set model to both, specialist, or generalist")
    if settings["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError("Set device to auto, cpu, or cuda")
    for name in ("dataset", "checkpoint", "output_dir"):
        value = settings[name]
        optional = name == "output_dir" or (name == "checkpoint" and settings["model"] == "specialist")
        if value is None and optional:
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} needs a file or directory path")

    check_integers(settings, ("seed", "validation_monitor_rows"), 0)
    if settings["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    if 0 < settings["validation_monitor_rows"] < 2:
        raise ValueError("validation_monitor_rows must be zero for all rows, or at least 2")
    fraction = settings["training_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("training_fraction must be greater than 0 and at most 1")

    # the dates define UTC boundaries for both models
    split = settings["split"]
    try:
        validation_start = date.fromisoformat(split["validation_start"])
        test_start = date.fromisoformat(split["test_start"])
    except (TypeError, ValueError) as error:
        raise ValueError("Set split dates to UTC calendar dates in YYYY-MM-DD format") from error
    if validation_start >= test_start:
        raise ValueError("split.validation_start must be before split.test_start")
    split.update(validation_start=validation_start.isoformat(), test_start=test_start.isoformat())
    if not all(type(value) is bool for value in settings["preprocessing"].values()):
        raise ValueError("preprocessing settings must be true or false")

    specialist = settings["specialist"]
    check_integers(
        specialist, ("width", "history_ms", "history_half_life_ms", "batch_size", "epochs", "patience"), 1
    )
    check_integers(specialist, ("residual_blocks", "neighbors_per_direction", "warmup_epochs"), 0)
    if specialist["warmup_epochs"] >= specialist["epochs"]:
        raise ValueError("specialist.warmup_epochs must be less than specialist.epochs")
    for name in ("dropout", "history_dropout"):
        value = specialist[name]
        if type(value) not in (float, int) or not 0 <= value < 1:
            raise ValueError(f"specialist.{name} must be at least 0 and below 1")
    check_optimizer(specialist)

    generalist = settings["generalist"]
    check_integers(generalist, ("batch_size", "prediction_batch_size", "epochs", "patience", "lora_rank", "lora_layers"), 1)
    check_integers(generalist, ("training_context_rows", "inference_context_rows"), 2)
    alpha = generalist["lora_alpha"]
    if type(alpha) not in (float, int) or not 0 < alpha < float("inf"):
        raise ValueError("generalist.lora_alpha must be a finite, positive number")
    # bound each native v2 table while the optimizer visits the whole training set
    if (
        generalist["training_context_rows"] + generalist["batch_size"] > 10_000
        or generalist["inference_context_rows"] > 10_000
    ):
        raise ValueError("Keep the training table and the inference context within 10,000 rows for TabPFN v2")
    check_optimizer(generalist)
    return settings
