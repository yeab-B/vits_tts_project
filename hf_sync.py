"""Hugging Face Hub helper for verified VITS checkpoint backup and resume."""

# Fingerprint (hash) of files
import hashlib
# Log messages
import logging
# Computer settings
import os
# Text pattern matching
import re
# Waiting
import time
# File paths
from pathlib import Path
# Type hints
from typing import Iterable, Optional

# Logger of this file
logger = logging.getLogger("hf_sync")

# Pattern of saved file names: G_123.pth or D_123.pth
_STEP_RE = re.compile(r"^([GD])_(\d+)\.pth$")
# Restored on resume, next to the latest G_/D_ step checkpoints.
# Other files that are saved together
_STATE_FILES = ("G_best.pth", "best_metric.json", "train_history.jsonl", "val_history.jsonl")


# Connects to Hugging Face
def _get_hf_api(token: Optional[str] = None):
  # Find the token (password) in the settings
  tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
  # If there is none
  if not tok:
    # Stop with a message
    raise RuntimeError("No Hugging Face token; add the Kaggle secret vits_tts_small (a token with write access).")
  # Load the Hugging Face library
  from huggingface_hub import HfApi
  # Give back the connection and token
  return HfApi(token=tok), tok


# Checks that we can upload
def check_write_access(repo_id: str, token: Optional[str] = None) -> None:
  """Create the repo (private) and upload a tiny file; raise if the token cannot write."""
  # Connect
  api, _ = _get_hf_api(token)
  # Create a private storage if missing
  api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
  # Upload a tiny test file
  api.upload_file(
      # Its content and name
      path_or_fileobj=b"ok\n", path_in_repo="write_test.txt",
      # Where
      repo_id=repo_id, repo_type="model",
  )


# Calculates the fingerprint of a file
def _sha256(path: str) -> str:
  # New calculator
  digest = hashlib.sha256()
  # Open the file
  with open(path, "rb") as f:
    # Read 1 MB at a time
    for chunk in iter(lambda: f.read(1 << 20), b""):
      # Add it
      digest.update(chunk)
  # Give the fingerprint
  return digest.hexdigest()


# Checks that the upload is correct
def _verify(api, repo_id: str, local_files: dict) -> None:
  """Raise unless every local file is on the Hub with matching size (and hash for LFS files)."""
  # Ask Hugging Face about the files
  infos = api.get_paths_info(repo_id=repo_id, paths=list(local_files), repo_type="model")
  # Organize the answer by name
  remote = {info.path: info for info in infos}
  # Each local file
  for name, path in local_files.items():
    # Its online version
    info = remote.get(name)
    # If missing
    if info is None:
      # Stop
      raise RuntimeError(f"{name} is missing on Hugging Face")
    # If the size differs
    if info.size != os.path.getsize(path):
      # Stop
      raise RuntimeError(f"{name} has the wrong size on Hugging Face")
    # If the content differs
    if info.lfs is not None and info.lfs.sha256 != _sha256(path):
      # Stop
      raise RuntimeError(f"{name} has the wrong content on Hugging Face")


# Uploads one saved epoch
def sync_checkpoint_to_hf(
    # Storage name
    repo_id: str,
    # Local model folder
    model_dir: str,
    # Model file
    g_path: str,
    # Judge file
    d_path: str,
    # Other files
    extra_files: Iterable[str] = (),
    # Token
    token: Optional[str] = None,
    # Number of tries
    retries: int = 3,
    # Seconds between tries
    retry_wait: float = 30.0,
) -> None:
  """Upload the checkpoint pair and training state in one commit, then verify it.

  Older step checkpoints are deleted and the repo history is squashed, so only the
  latest copy takes up storage. Raises RuntimeError if the save cannot be verified.
  """
  # The two main files
  paths = [g_path, d_path]
  # Add settings and histories
  paths += [os.path.join(model_dir, name) for name in ("config.json", *_STATE_FILES)]
  # Add the extra files
  paths += list(extra_files)
  # Keep only files that exist
  local_files = {os.path.basename(p): p for p in paths if os.path.isfile(p)}

  # No error yet
  error = None
  # Try several times
  for attempt in range(1, retries + 1):
    # Try
    try:
      # Upload actions
      from huggingface_hub import CommitOperationAdd, CommitOperationDelete

      # Connect
      api, _ = _get_hf_api(token)
      # Make sure the storage exists
      api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
      # Files to add
      operations = [
          # One upload
          CommitOperationAdd(path_in_repo=name, path_or_fileobj=path)
          # For each file
          for name, path in local_files.items()
      ]
      # Also
      operations += [
          # Delete
          CommitOperationDelete(path_in_repo=f)
          # Look at the files online
          for f in api.list_repo_files(repo_id=repo_id, repo_type="model")
          # Old numbered files that are not being uploaded
          if _STEP_RE.match(f) and f not in local_files
      ]
      # Do all changes in one step
      api.create_commit(
          # Where and what
          repo_id=repo_id, repo_type="model", operations=operations,
          # A message for this save
          commit_message=f"Save {os.path.basename(g_path)}",
      )
      # Check the upload
      _verify(api, repo_id, local_files)
      # Success: stop trying
      break
    # If it failed
    except Exception as exc:
      # Remember the error
      error = exc
      # Warn
      logger.warning("Upload attempt %d/%d failed: %s", attempt, retries, exc)
      # If tries remain
      if attempt < retries:
        # Wait
        time.sleep(retry_wait)
  # If all tries failed
  else:
    # Stop with an error
    raise RuntimeError(f"Upload to {repo_id} failed after {retries} attempts: {error}")

  # Try to clean old versions
  try:
    # Keep only the latest, to save space
    api.super_squash_history(repo_id=repo_id, repo_type="model")
  # If cleaning fails
  except Exception as exc:  # The save itself is already verified.
    # Only warn
    logger.warning("Saved, but old versions could not be erased: %s", exc)


# Downloads the last saved epoch
def download_latest_from_hf(repo_id: str, model_dir: str, token: Optional[str] = None) -> bool:
  """Restore the latest checkpoint pair and training state.

  Returns False only when the repo has no checkpoint yet. Any download problem
  raises, so training never silently restarts from epoch 1.
  """
  # Connect
  api, tok = _get_hf_api(token)
  # If the storage does not exist
  if not api.repo_exists(repo_id=repo_id, repo_type="model"):
    # Nothing to restore
    return False

  # Download tool
  from huggingface_hub import hf_hub_download

  # List the files online
  files = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
  # Numbers found for G and D
  steps = {"G": set(), "D": set()}
  # Each file
  for name in files:
    # Is it a saved model file?
    match = _STEP_RE.match(name)
    # Yes
    if match:
      # Note its number
      steps[match.group(1)].add(int(match.group(2)))
  # Numbers that have both G and D
  paired = steps["G"] & steps["D"]
  # If none
  if not paired:
    # If only half exists
    if steps["G"] or steps["D"]:
      # Stop
      raise RuntimeError(f"{repo_id} has no matching G/D checkpoint pair.")
    # Nothing to restore
    return False

  # The newest
  latest = max(paired)
  # Create the folder
  Path(model_dir).mkdir(parents=True, exist_ok=True)
  # Files to download
  wanted = [f"G_{latest}.pth", f"D_{latest}.pth"] + [f for f in _STATE_FILES if f in files]
  # Each one
  for name in wanted:
    # Download it
    hf_hub_download(
        # Into the model folder
        repo_id=repo_id, filename=name, repo_type="model", token=tok, local_dir=model_dir,
    )
    # Write a message
    logger.info("Downloaded %s from %s", name, repo_id)
  # Done
  return True
