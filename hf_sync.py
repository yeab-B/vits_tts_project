"""Hugging Face Hub helper for verified VITS checkpoint backup and resume."""

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger("hf_sync")

_STEP_RE = re.compile(r"^([GD])_(\d+)\.pth$")
# Restored on resume, next to the latest G_/D_ step checkpoints.
_STATE_FILES = ("G_best.pth", "best_metric.json", "train_history.jsonl", "val_history.jsonl")


def _get_hf_api(token: Optional[str] = None):
  tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
  if not tok:
    raise RuntimeError("No Hugging Face token; add the Kaggle secret vits_tts_small (a token with write access).")
  from huggingface_hub import HfApi
  return HfApi(token=tok), tok


def check_write_access(repo_id: str, token: Optional[str] = None) -> None:
  """Create the repo (private) and upload a tiny file; raise if the token cannot write."""
  api, _ = _get_hf_api(token)
  api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
  api.upload_file(
      path_or_fileobj=b"ok\n", path_in_repo="write_test.txt",
      repo_id=repo_id, repo_type="model",
  )


def _sha256(path: str) -> str:
  digest = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _verify(api, repo_id: str, local_files: dict) -> None:
  """Raise unless every local file is on the Hub with matching size (and hash for LFS files)."""
  infos = api.get_paths_info(repo_id=repo_id, paths=list(local_files), repo_type="model")
  remote = {info.path: info for info in infos}
  for name, path in local_files.items():
    info = remote.get(name)
    if info is None:
      raise RuntimeError(f"{name} is missing on Hugging Face")
    if info.size != os.path.getsize(path):
      raise RuntimeError(f"{name} has the wrong size on Hugging Face")
    if info.lfs is not None and info.lfs.sha256 != _sha256(path):
      raise RuntimeError(f"{name} has the wrong content on Hugging Face")


def sync_checkpoint_to_hf(
    repo_id: str,
    model_dir: str,
    g_path: str,
    d_path: str,
    extra_files: Iterable[str] = (),
    token: Optional[str] = None,
    retries: int = 3,
    retry_wait: float = 30.0,
) -> None:
  """Upload the checkpoint pair and training state in one commit, then verify it.

  Older step checkpoints are deleted and the repo history is squashed, so only the
  latest copy takes up storage. Raises RuntimeError if the save cannot be verified.
  """
  paths = [g_path, d_path]
  paths += [os.path.join(model_dir, name) for name in ("config.json", *_STATE_FILES)]
  paths += list(extra_files)
  local_files = {os.path.basename(p): p for p in paths if os.path.isfile(p)}

  error = None
  for attempt in range(1, retries + 1):
    try:
      from huggingface_hub import CommitOperationAdd, CommitOperationDelete

      api, _ = _get_hf_api(token)
      api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
      operations = [
          CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
          for name, path in local_files.items()
      ]
      operations += [
          CommitOperationDelete(path_in_repo=f)
          for f in api.list_repo_files(repo_id=repo_id, repo_type="model")
          if _STEP_RE.match(f) and f not in local_files
      ]
      api.create_commit(
          repo_id=repo_id, repo_type="model", operations=operations,
          commit_message=f"Save {os.path.basename(g_path)}",
      )
      _verify(api, repo_id, local_files)
      break
    except Exception as exc:
      error = exc
      logger.warning("Upload attempt %d/%d failed: %s", attempt, retries, exc)
      if attempt < retries:
        time.sleep(retry_wait)
  else:
    raise RuntimeError(f"Upload to {repo_id} failed after {retries} attempts: {error}")

  try:
    api.super_squash_history(repo_id=repo_id, repo_type="model")
  except Exception as exc:  # The save itself is already verified.
    logger.warning("Saved, but old versions could not be erased: %s", exc)


def download_latest_from_hf(repo_id: str, model_dir: str, token: Optional[str] = None) -> bool:
  """Restore the latest checkpoint pair and training state.

  Returns False only when the repo has no checkpoint yet. Any download problem
  raises, so training never silently restarts from epoch 1.
  """
  api, tok = _get_hf_api(token)
  if not api.repo_exists(repo_id=repo_id, repo_type="model"):
    return False

  from huggingface_hub import hf_hub_download

  files = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
  steps = {"G": set(), "D": set()}
  for name in files:
    match = _STEP_RE.match(name)
    if match:
      steps[match.group(1)].add(int(match.group(2)))
  paired = steps["G"] & steps["D"]
  if not paired:
    if steps["G"] or steps["D"]:
      raise RuntimeError(f"{repo_id} has no matching G/D checkpoint pair.")
    return False

  latest = max(paired)
  Path(model_dir).mkdir(parents=True, exist_ok=True)
  wanted = [f"G_{latest}.pth", f"D_{latest}.pth"] + [f for f in _STATE_FILES if f in files]
  for name in wanted:
    hf_hub_download(
        repo_id=repo_id, filename=name, repo_type="model", token=tok, local_dir=model_dir,
    )
    logger.info("Downloaded %s from %s", name, repo_id)
  return True
