# read all eligible NF-ToN-IoT-v3 flows and build the shared chronological splits
# fit feature transforms on training rows and score both models the same way

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, log_loss


START = "FLOW_START_MILLISECONDS"
END = "FLOW_END_MILLISECONDS"
SOURCE = "IPV4_SRC_ADDR"
DESTINATION = "IPV4_DST_ADDR"
PROTOCOL = "PROTOCOL"
LABEL = "Label"
HOUR_MS = 3_600_000
THRESHOLD = 0.5
PRIMARY_METRIC = "macro_f1"
MIN_ROWS_PER_CLASS = 4

# use flow measurements from the same table for both models
# source https://doi.org/10.48610/44d7c5e
NUMERIC_FEATURES = [
    "FLOW_DURATION_MILLISECONDS",
    "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
    "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_IAT_AVG", "DST_TO_SRC_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_STDDEV"
]
REQUIRED_COLUMNS = [START, END, SOURCE, DESTINATION, PROTOCOL, LABEL, *NUMERIC_FEATURES]


def check_columns(columns):
    missing = set(REQUIRED_COLUMNS) - set(columns)
    if missing:
        raise ValueError(f"Missing NF-ToN-IoT-v3 columns: {', '.join(sorted(missing))}")


def read_batches(path, test_ms, include_test):
    """Read only the fields used by the two models and preserve source row numbers."""
    if path.suffix.lower() == ".csv":
        check_columns(pd.read_csv(path, nrows=0).columns)
        with pd.read_csv(path, usecols=REQUIRED_COLUMNS, chunksize=250_000) as chunks:
            yield from chunks
        return
    if path.suffix.lower() != ".parquet":
        raise ValueError("The dataset must be an NF-ToN-IoT-v3 Parquet or CSV file")

    import pyarrow.parquet as pq

    archive = pq.ParquetFile(path)
    check_columns(archive.schema.names)
    start_column = archive.schema.names.index(START)
    first_row = 0
    for group_id in range(archive.num_row_groups):
        group = archive.metadata.row_group(group_id)
        starts = group.column(start_column).statistics
        # avoid opening row groups wholly in the held-out test interval during training
        skip = not include_test and starts is not None and starts.has_min_max and starts.min >= test_ms
        if not skip:
            table = archive.read_row_group(group_id, columns=REQUIRED_COLUMNS)
            frame = table.to_pandas(types_mapper=pd.ArrowDtype)
            frame.index += first_row
            yield frame
        first_row += group.num_rows


def flow_times(frame):
    start = pd.to_numeric(frame[START], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    end = pd.to_numeric(frame[END], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    valid = (start >= 0) & (start <= end) & np.isfinite(end)
    valid &= (start == np.floor(start)) & (end == np.floor(end))
    return start, end, valid


def label_counts(frame):
    labels = frame[LABEL]
    if not labels.isin([0, 1]).all():
        raise ValueError("The Label column must contain 0 for benign and 1 for attack")
    attacks = int(labels.sum())
    return len(labels) - attacks, attacks


def frame_summary(frame):
    benign, attack = label_counts(frame)
    # the dataset hash and these source row indices pin down the exact split
    source_rows = frame.index.to_numpy(dtype="<i8")
    return {
        "rows": len(frame),
        "benign": benign,
        "attack": attack,
        "first_start_ms": int(frame[START].min()),
        "last_end_ms": int(frame[END].iloc[-1]),
        "sha256": hashlib.sha256(np.ascontiguousarray(source_rows)).hexdigest()
    }


def sample_training_flows(train, fraction):
    if fraction == 1:
        return train

    # rank position within each hour so each fraction keeps contiguous past traffic
    hours = train[END].to_numpy(dtype=np.int64) // HOUR_MS
    boundaries = np.flatnonzero(hours[1:] != hours[:-1]) + 1
    priority = np.empty(len(hours), dtype=np.float64)
    edges = np.r_[0, boundaries, len(hours)]
    for start, stop in zip(edges[:-1], edges[1:]):
        priority[start:stop] = np.arange(1, stop - start + 1) / (stop - start)
    limit = int(len(train) * fraction)
    selected = np.zeros(len(train), dtype=bool)
    selected[np.argsort(priority, kind="stable")[:limit]] = True
    return train.iloc[selected]


def load_splits(path, split, include_test=False, *, training_fraction=1.0):
    """Split by time, then apply the requested fraction to the training split."""
    validation_ms = int(pd.Timestamp(split["validation_start"], tz="UTC").timestamp() * 1000)
    test_ms = int(pd.Timestamp(split["test_start"], tz="UTC").timestamp() * 1000)
    chunks = {"train": [], "validation": []}
    if include_test:
        chunks["test"] = []
    invalid_times = crossing = 0

    for raw in read_batches(path, test_ms, include_test):
        start, end, valid = flow_times(raw)
        invalid_times += int((~valid).sum())
        crosses_validation = (start < validation_ms) & (end >= validation_ms)
        crosses_test = (start < test_ms) & (end >= test_ms)
        crossing += int((valid & (crosses_validation | crosses_test)).sum())
        # a record that straddles a cutoff cannot provide history to another split
        masks = {
            "train": valid & (end < validation_ms),
            "validation": valid & (start >= validation_ms) & (end < test_ms)
        }
        if include_test:
            masks["test"] = valid & (start >= test_ms)
        for name, mask in masks.items():
            if mask.any():
                frame = raw.loc[mask].copy(deep=False)
                frame[START] = start[mask].astype(np.int64)
                frame[END] = end[mask].astype(np.int64)
                frame[LABEL] = pd.to_numeric(frame[LABEL], errors="coerce")
                chunks[name].append(frame)

    frames = {}
    for name, parts in chunks.items():
        if not parts:
            raise ValueError(f"The chronological cutoffs selected no {name} flows")
        frame = pd.concat(parts, copy=False)
        parts.clear()
        # the source row order breaks timestamp ties reproducibly
        frames[name] = frame.sort_values(END, kind="stable")
    available_training_rows = len(frames["train"])
    frames["train"] = sample_training_flows(frames["train"], training_fraction)
    for name, frame in frames.items():
        if min(label_counts(frame)) < MIN_ROWS_PER_CLASS:
            raise ValueError(f"The {name} split needs at least {MIN_ROWS_PER_CLASS} flows per label")
    return frames, {
        "available_training_rows": available_training_rows,
        "invalid_timestamp_rows_in_scanned_groups": invalid_times,
        "boundary_crossing_rows": crossing,
        "splits": {name: frame_summary(frame) for name, frame in frames.items()}
    }


def numeric_column(frame, column, log_numeric):
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
        dtype=np.float32, na_value=np.nan, copy=True
    )
    values[(values < 0) | (~np.isfinite(values))] = np.nan
    if log_numeric:
        np.log1p(values, out=values)
    return values


def protocol_column(frame):
    values = pd.to_numeric(frame[PROTOCOL], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    valid = (values >= 0) & (values <= 255) & (values == np.floor(values))
    return np.where(valid, values, -1).astype(np.int16)


def prepare(frames, preprocessing):
    """Use the selected training rows to fit one shared float32 feature matrix per split."""
    train_protocol = protocol_column(frames["train"])
    protocols = np.unique(train_protocol)
    feature_names = NUMERIC_FEATURES + [f"PROTOCOL_{protocol}" for protocol in protocols]
    features = {
        name: np.empty((len(frame), len(feature_names)), dtype=np.float32)
        for name, frame in frames.items()
    }

    # transform one column at a time to avoid multiple full-size pandas matrices
    for index, column in enumerate(NUMERIC_FEATURES):
        train = numeric_column(frames["train"], column, preprocessing["log_numeric"])
        finite = np.isfinite(train)
        median = np.median(train[finite]) if finite.any() else 0.0
        np.nan_to_num(train, copy=False, nan=median)
        mean, scale = 0.0, 1.0
        if preprocessing["standardize"]:
            mean = float(train.mean(dtype=np.float64))
            scale = float(train.std(dtype=np.float64)) or 1.0
        features["train"][:, index] = (train - mean) / scale
        for name, frame in frames.items():
            if name != "train":
                values = numeric_column(frame, column, preprocessing["log_numeric"])
                np.nan_to_num(values, copy=False, nan=median)
                features[name][:, index] = (values - mean) / scale

    # an unseen protocol gets an all-zero one-hot vector
    for name, frame in frames.items():
        values = train_protocol if name == "train" else protocol_column(frame)
        for index, protocol in enumerate(protocols, start=len(NUMERIC_FEATURES)):
            features[name][:, index] = values == protocol
    labels = {name: frame[LABEL].to_numpy(dtype=np.int8, copy=True) for name, frame in frames.items()}
    return features, labels, feature_names


def stratified_rows(labels, count, seed):
    """Choose rows deterministically while retaining both observed classes."""
    if count >= len(labels):
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    benign = np.flatnonzero(labels == 0)
    attacks = np.flatnonzero(labels == 1)
    attack_count = round(count * len(attacks) / len(labels))
    attack_count = max(1, count - len(benign), attack_count)
    attack_count = min(count - 1, len(attacks), attack_count)
    selected = np.concatenate([
        rng.choice(benign, size=count - attack_count, replace=False),
        rng.choice(attacks, size=attack_count, replace=False)
    ])
    rng.shuffle(selected)
    return selected


def score(labels, probabilities):
    # the first column is benign and the second is attack
    if (
        probabilities.shape != (len(labels), 2)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Expected one pair of valid class probabilities per flow")

    attack_prob = probabilities[:, 1]
    predictions = attack_prob >= THRESHOLD
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    recall = tp / (tp + fn)
    false_positive_rate = fp / (fp + tn)
    return {
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "average_precision": float(average_precision_score(labels, attack_prob)),
        "balanced_accuracy": float((recall + 1 - false_positive_rate) / 2),
        "attack_recall": float(recall),
        "false_positive_rate": float(false_positive_rate),
        "loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "confusion_matrix": matrix.tolist()
    }
