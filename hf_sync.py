"""Hugging Face Hub helper for rolling VITS checkpoint backup and resume."""

import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger("hf_sync")


def _get_hf_api(token: Optional[str] = None):
  tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
  if not tok:
    return None, None
  try:
    from huggingface_hub import HfApi
    return HfApi(token=tok), tok
  except ImportError:
    logger.warning("huggingface_hub is not installed; skipping HF sync.")
    return None, None


def sync_checkpoint_to_hf(
    repo_id: str,
    g_path: str,
    d_path: str,
    config_path: Optional[str] = None,
    keep_last: int = 1,
    token: Optional[str] = None,
) -> bool:
  """Upload latest G/D checkpoints (and config) to HF Hub, replacing older ones."""
  if not repo_id:
    return False
  api, tok = _get_hf_api(token)
  if api is None:
    logger.info("HF_TOKEN not set; skipping upload to %s.", repo_id)
    return False

  try:
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    for local_file in (g_path, d_path, config_path):
      if local_file and os.path.isfile(local_file):
        name = os.path.basename(local_file)
        api.upload_file(
            path_or_fileobj=local_file,
            path_in_repo=name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Update {name}",
        )

    if keep_last > 0:
      files = api.list_repo_files(repo_id=repo_id, repo_type="model")
      for prefix in ("G_", "D_"):
        ckpts = sorted(
            [
                f for f in files
                if f.startswith(prefix) and f.endswith(".pth") and f[len(prefix):-4].isdigit()
            ],
            key=lambda f: int(f[len(prefix):-4]),
        )
        for old in ckpts[:-keep_last]:
          api.delete_file(
              path_in_repo=old,
              repo_id=repo_id,
              repo_type="model",
              commit_message=f"Prune old checkpoint {old}",
          )
    logger.info("Synced latest checkpoints to Hugging Face repo %s.", repo_id)
    return True
  except Exception as exc:
    logger.warning("Failed to sync checkpoints to %s: %s", repo_id, exc)
    return False


def download_latest_from_hf(
    repo_id: str,
    model_dir: str,
    token: Optional[str] = None,
) -> bool:
  """Download latest G_*.pth and D_*.pth from HF Hub into model_dir if present."""
  if not repo_id:
    return False
  api, tok = _get_hf_api(token)
  if api is None:
    return False

  try:
    from huggingface_hub import hf_hub_download

    files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    downloaded = False
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    for prefix in ("G_", "D_"):
      step_ckpts = sorted(
          [
              f for f in files
              if f.startswith(prefix) and f.endswith(".pth") and f[len(prefix):-4].isdigit()
          ],
          key=lambda f: int(f[len(prefix):-4]),
      )
      ckpts = step_ckpts or [f for f in files if f.startswith(prefix) and f.endswith(".pth")]
      if ckpts:
        latest = ckpts[-1]
        hf_hub_download(
            repo_id=repo_id,
            filename=latest,
            repo_type="model",
            token=tok,
            local_dir=model_dir,
        )
        downloaded = True
        logger.info("Downloaded %s from %s -> %s", latest, repo_id, model_dir)
    return downloaded
  except Exception as exc:
    logger.warning("Could not download checkpoints from %s: %s", repo_id, exc)
    return False
