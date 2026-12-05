#!/bin/bash
# run from the login node to prepare the environment and submit a GPU job
# inside Slurm, train the models or evaluate a saved run using config.json

#SBATCH --job-name=netflow-models
#SBATCH --account=ai4200-001-2026f
#SBATCH --output=output/netflow-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00

set -euo pipefail

# use the prepared environment once Slurm starts the job
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    cd "$SLURM_SUBMIT_DIR"
    export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    export PYTHONUNBUFFERED=1

    printf 'Starting Slurm job %s\n' "$SLURM_JOB_ID"
    exec "${PROJECT3_PYTHON:-$PWD/.venv-hpc/bin/python}" -m models.experiments
fi

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p data output

# let one login session prepare the shared files at a time
exec 9>output/.setup.lock
flock 9

venv="$PWD/.venv-hpc"
if [[ ! -x "$venv/bin/python" || ! -x "$venv/bin/pip" ]]; then
    spack_environment=$(spack load --sh --first 'python@3.11:')
    eval "$spack_environment"
    python3 -m venv "$venv"
fi

# install once and repeat if the requirements change
if [[ ! -x "$venv/bin/hf" ]] || ! cmp -s requirements.txt "$venv/requirements-installed.txt"; then
    mkdir -p "$venv/tmp"
    TMPDIR="$venv/tmp" "$venv/bin/python" -m pip install --no-cache-dir -r requirements.txt huggingface_hub
    cp requirements.txt "$venv/requirements-installed.txt"
fi

# download missing default inputs and check any paths set in config.json
"$venv/bin/python" - <<'PY'
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from models.settings import DEFAULT_CONFIG, check_config

config = json.loads(Path("config.json").read_text(encoding="utf-8"))
if isinstance(config, dict) and config.get("trained_run") is not None:
    run_path = config["trained_run"]
    if not isinstance(run_path, str) or not run_path.strip():
        raise ValueError("Set trained_run to the path of a completed run or null")
    saved_settings = Path(run_path) / "settings.json"
    config = json.loads(saved_settings.read_text(encoding="utf-8"))["config"]
config = check_config(config)

files = [("dataset", "keys-i/netFlow", "dataset", ".")]
if config["model"] != "specialist":
    files.append(("checkpoint", "Prior-Labs/TabPFN-v2-clf", "model", "data"))

for key, repo_id, repo_type, local_dir in files:
    path = Path(config[key])
    if path.is_file() and path.stat().st_size > 0:
        continue

    default_path = Path(DEFAULT_CONFIG[key])
    if path.resolve() != default_path.resolve():
        raise FileNotFoundError(f"Configured {key} is missing or empty: {path}")

    hf_hub_download(
        repo_id=repo_id,
        filename=default_path.relative_to(local_dir).as_posix(),
        repo_type=repo_type,
        local_dir=local_dir
    )
PY

exec 9>&-
export PROJECT3_PYTHON="$venv/bin/python"
exec sbatch run_hpc.sh
