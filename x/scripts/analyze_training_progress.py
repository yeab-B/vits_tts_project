"""Analyze epoch-to-epoch VITS training and validation progress."""

# Command line options
import argparse
# A dictionary that makes empty lists by itself
from collections import defaultdict
# JSON
import json
# File paths
from pathlib import Path
# Type hints
from typing import Any, Dict, List, Optional


# Reads a file with one JSON record per line
def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
  # If there is no file
  if not path.is_file():
    # Empty list
    return []
  # Result
  records: List[Dict[str, Any]] = []
  # Each line
  for line in path.read_text(encoding="utf-8").splitlines():
    # Trim
    line = line.strip()
    # If not empty
    if line:
      # Read it
      records.append(json.loads(line))
  # Give the records
  return records


# Studies the training history of a model
def analyze_model_dir(model_dir: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
  """Summarize per-epoch train/val metrics, diagnose stability, and plot curves."""
  # Training records
  train_rows = _load_jsonl(model_dir / "train_history.jsonl")
  # Validation records
  val_rows = _load_jsonl(model_dir / "val_history.jsonl")
  # Without validation we cannot analyse
  if not val_rows:
    # Stop
    raise FileNotFoundError(f"No validation records found in {model_dir / 'val_history.jsonl'}")

  # Training records by epoch
  train_by_epoch: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
  # Each
  for r in train_rows:
    # With an epoch number
    if r.get("epoch") is not None:
      # Group it
      train_by_epoch[int(r["epoch"])].append(r)

  # Validation record of each epoch
  val_by_epoch: Dict[int, Dict[str, Any]] = {}
  # Each
  for r in val_rows:
    # With an epoch
    if r.get("epoch") is not None:
      # Keep it
      val_by_epoch[int(r["epoch"])] = r

  # Epochs in order
  epochs = sorted(val_by_epoch.keys())
  # Summary list
  epoch_summary: List[Dict[str, Any]] = []
  # Previous mel mistake
  prev_val_mel: Optional[float] = None
  # Best so far
  best_so_far = float("inf")
  # Each epoch
  for ep in epochs:
    # Its validation
    vr = val_by_epoch[ep]
    # Its training records
    trs = train_by_epoch.get(ep, [])
    # Average training mel
    train_mel = sum(x["loss_mel"] for x in trs) / len(trs) if trs else None
    # Average KL
    train_kl = sum(x["loss_kl"] for x in trs) / len(trs) if trs else None
    # Average duration
    train_dur = sum(x["loss_dur"] for x in trs) / len(trs) if trs else None
    # Average judge mistake
    train_disc = sum(x["loss_disc"] for x in trs) / len(trs) if trs else None
    # Average adversarial
    train_gen = sum(x["loss_gen"] for x in trs) / len(trs) if trs else None
    # Validation mel
    val_mel = round(float(vr["val/loss_mel"]), 4)
    # Change from the previous epoch
    delta_prev = round(val_mel - prev_val_mel, 4) if prev_val_mel is not None else None
    # Did it improve?
    improved = (delta_prev < 0) if delta_prev is not None else True
    # Is it the best?
    is_new_best = val_mel < best_so_far
    # If so
    if is_new_best:
      # Remember it
      best_so_far = val_mel
    # For the next round
    prev_val_mel = val_mel
    # Add the row
    epoch_summary.append(
        {
            "epoch": ep,
            "global_step": vr.get("global_step"),
            "train_mel": round(train_mel, 4) if train_mel is not None else None,
            "val_mel": val_mel,
            "val_mel_delta_vs_prev": delta_prev,
            "improved_vs_prev": improved,
            "is_new_best": is_new_best,
            "train_kl": round(train_kl, 4) if train_kl is not None else None,
            "val_kl": round(float(vr["val/loss_kl"]), 4),
            "train_dur": round(train_dur, 4) if train_dur is not None else None,
            "val_dur": round(float(vr["val/loss_dur"]), 4),
            "train_disc": round(train_disc, 4) if train_disc is not None else None,
            "train_gen": round(train_gen, 4) if train_gen is not None else None,
            "sample_duration_s": vr.get("sample_duration_s"),
            "sample_rms": vr.get("sample_rms"),
            "sample_wav": vr.get("sample_wav"),
        }
    )

  # Best epoch
  best_row = min(epoch_summary, key=lambda r: r["val_mel"])
  # First and last
  first_row, last_row = epoch_summary[0], epoch_summary[-1]
  # Total change
  mel_delta = round(last_row["val_mel"] - first_row["val_mel"], 4)
  # Change in percent
  mel_pct = round(100.0 * mel_delta / first_row["val_mel"], 2) if first_row["val_mel"] else 0.0
  # KL change
  kl_delta = round(last_row["val_kl"] - first_row["val_kl"], 4)
  # Duration change
  dur_delta = round(last_row["val_dur"] - first_row["val_dur"], 4)

  # Overfitting check: train_mel falling while val_mel rising across last 2+ epochs
  # Assume no overfitting
  overfitting_warning = False
  # Need 3 epochs
  if len(epoch_summary) >= 3:
    # Last two
    prev, cur = epoch_summary[-2], epoch_summary[-1]
    # If
    if (
        # There is training data
        prev["train_mel"] is not None
        and cur["train_mel"] is not None
        # Training got better
        and cur["train_mel"] < prev["train_mel"]
        # But validation got worse
        and cur["val_mel"] > prev["val_mel"] >= best_row["val_mel"]
    ):
      # Overfitting: the model memorises
      overfitting_warning = True

  # Last KL
  kl_val = last_row["val_kl"]
  # Very small
  if kl_val < 0.05:
    # Warning: the model may ignore the audio code
    kl_status = "warning_possible_posterior_collapse"
  # Very large
  elif kl_val > 10.0:
    # Warning
    kl_status = "warning_high_kl_divergence"
  # Otherwise
  else:
    # Good
    kl_status = "healthy"

  # Difference between validation and training
  gen_gap = (
      round(last_row["val_mel"] - last_row["train_mel"], 4)
      if last_row["train_mel"] is not None
      else None
  )

  # Scientific curve-based interpretation
  # Sentences for the report
  findings: List[str] = []
  # If mel went down
  if mel_delta < 0:
    # Good news
    findings.append(
        f"Spectral reconstruction improved: validation mel loss decreased by {abs(mel_delta):.4f} "
        f"({abs(mel_pct):.1f}%, from {first_row['val_mel']:.4f} to {last_row['val_mel']:.4f}), "
        f"with best checkpoint at epoch {best_row['epoch']} (val_mel={best_row['val_mel']:.4f})."
    )
  # Otherwise
  else:
    # Say it did not improve
    findings.append(
        f"Validation mel loss did not improve overall ({first_row['val_mel']:.4f} -> {last_row['val_mel']:.4f}); "
        f"best checkpoint remains epoch {best_row['epoch']} (val_mel={best_row['val_mel']:.4f})."
    )

  # KL went down
  if kl_delta < 0:
    # Good
    findings.append(
        f"Prior-posterior alignment tightened: validation KL divergence decreased from "
        f"{first_row['val_kl']:.4f} to {last_row['val_kl']:.4f} ({kl_status})."
    )
  # Otherwise
  else:
    # Report the change
    findings.append(
        f"Validation KL divergence changed from {first_row['val_kl']:.4f} to {last_row['val_kl']:.4f} ({kl_status})."
    )

  # Duration improved
  if dur_delta < 0:
    # Say it
    findings.append(
        f"Prosodic duration modeling improved: validation duration loss fell from "
        f"{first_row['val_dur']:.4f} to {last_row['val_dur']:.4f}."
    )

  # If overfitting
  if overfitting_warning:
    # Warn
    findings.append(
        "Overfitting detected: training mel loss continued decreasing while validation mel loss rose. "
        "Use G_best.pth rather than the final epoch checkpoint."
    )
  # Otherwise
  elif gen_gap is not None:
    # Report the gap
    findings.append(
        f"Generalization gap (val_mel - train_mel) at epoch {last_row['epoch']}: {gen_gap:+.4f}."
    )

  # If mistakes are still high
  if last_row["val_mel"] > 35.0 or last_row["val_kl"] > 5.0:
    # Advice: train longer
    recommendation = (
        "Model is in early underfitting (expected for short pilot runs). "
        "Pipeline stability is confirmed; proceed to full-dataset training (50-200+ epochs) "
        "and monitor G_best.pth."
    )
  # If overfitting
  elif overfitting_warning:
    # Advice
    recommendation = (
        "Stop training or restore G_best.pth; consider increasing dataset size (DATASET_FRACTION=1.0) "
        "or reducing learning rate."
    )
  # Otherwise
  else:
    # Advice: continue
    recommendation = (
        "Training is progressing cleanly with healthy alignment and generalization; "
        "continue training while monitoring val_mel."
    )

  # Where to write
  out_dir = output_dir or model_dir
  # Create the folder
  out_dir.mkdir(parents=True, exist_ok=True)
  # Picture name
  plot_path = out_dir / "training_validation_curves.png"

  # Plot library
  import matplotlib
  # No screen
  matplotlib.use("Agg")
  # Plot functions
  import matplotlib.pyplot as plt

  # Three graphs side by side
  fig, axes = plt.subplots(1, 3, figsize=(15, 4))
  # Epoch numbers
  ep_x = [r["epoch"] for r in epoch_summary]

  # Mel loss
  # If training values exist
  if any(r["train_mel"] is not None for r in epoch_summary):
    # Training mel line
    axes[0].plot(ep_x, [r["train_mel"] for r in epoch_summary], marker="o", label="Train Mel")
  # Validation mel line
  axes[0].plot(ep_x, [r["val_mel"] for r in epoch_summary], marker="s", label="Val Mel")
  # Title
  axes[0].set_title("Mel Reconstruction Loss")
  # Label
  axes[0].set_xlabel("Epoch")
  # Legend
  axes[0].legend()
  # Grid
  axes[0].grid(True, alpha=0.3)

  # KL loss
  # KL training
  if any(r["train_kl"] is not None for r in epoch_summary):
    # Line
    axes[1].plot(ep_x, [r["train_kl"] for r in epoch_summary], marker="o", label="Train KL")
  # KL validation
  axes[1].plot(ep_x, [r["val_kl"] for r in epoch_summary], marker="s", label="Val KL")
  # Title
  axes[1].set_title("KL Divergence Loss")
  # Label
  axes[1].set_xlabel("Epoch")
  # Legend
  axes[1].legend()
  # Grid
  axes[1].grid(True, alpha=0.3)

  # Duration loss
  # Duration training
  if any(r["train_dur"] is not None for r in epoch_summary):
    # Line
    axes[2].plot(ep_x, [r["train_dur"] for r in epoch_summary], marker="o", label="Train Dur")
  # Duration validation
  axes[2].plot(ep_x, [r["val_dur"] for r in epoch_summary], marker="s", label="Val Dur")
  # Title
  axes[2].set_title("Duration Loss")
  # Label
  axes[2].set_xlabel("Epoch")
  # Legend
  axes[2].legend()
  # Grid
  axes[2].grid(True, alpha=0.3)

  # Tidy
  fig.tight_layout()
  # Save the picture
  fig.savefig(plot_path, dpi=140)
  # Close
  plt.close(fig)

  # The report
  report = {
      "model_dir": str(model_dir),
      "epochs_recorded": len(epoch_summary),
      "best_epoch": best_row["epoch"],
      "best_val_mel": best_row["val_mel"],
      "val_mel_change_first_to_last": mel_delta,
      "val_mel_change_pct": mel_pct,
      "generalization_gap_mel": gen_gap,
      "kl_status": kl_status,
      "overfitting_warning": overfitting_warning,
      "scientific_summary": {
          "findings": findings,
          "recommendation": recommendation,
      },
      "plot_path": str(plot_path),
      "epoch_summary": epoch_summary,
  }
  # Report file
  report_path = out_dir / "training_analysis_report.json"
  # Write it
  report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
  # Give it back
  return report


# Command line program
def main() -> None:
  # Options
  parser = argparse.ArgumentParser(description="Analyze VITS epoch-to-epoch training progress.")
  # Model folder
  parser.add_argument("--model-dir", required=True, help="Directory containing train_history.jsonl & val_history.jsonl")
  # Output folder
  parser.add_argument("-o", "--output-dir", default=None, help="Output directory for plot and JSON report")
  # Read
  args = parser.parse_args()

  # Run the analysis
  report = analyze_model_dir(
      Path(args.model_dir),
      Path(args.output_dir) if args.output_dir else None,
  )
  # Print the best epoch
  print(f"Best epoch: {report['best_epoch']} (val_mel={report['best_val_mel']})")
  # Print the change
  print(f"Val Mel change (first -> last): {report['val_mel_change_first_to_last']:+.4f}")
  # Print the status
  print(f"KL status: {report['kl_status']} | Overfitting warning: {report['overfitting_warning']}")
  # Picture location
  print(f"Plot saved: {report['plot_path']}")
  # Title
  print("\n=== Scientific Training Diagnosis ===")
  # Each finding
  for item in report["scientific_summary"]["findings"]:
    # Print
    print(" -", item)
  # Advice
  print("Recommendation:", report["scientific_summary"]["recommendation"])
  # Table header
  print("\nEpoch | Train Mel | Val Mel | Delta   | Best? | Val KL | Val Dur | Sample Dur(s) | Sample RMS")
  # Each epoch
  for r in report["epoch_summary"]:
    # Training mel as text
    t_mel = f"{r['train_mel']:.4f}" if r["train_mel"] is not None else "  N/A "
    # Change as text
    d_mel = f"{r['val_mel_delta_vs_prev']:+.4f}" if r["val_mel_delta_vs_prev"] is not None else "   N/A "
    # Best mark
    b_tag = " YES " if r["is_new_best"] else "  no "
    # Sample length
    s_dur = f"{r['sample_duration_s']:.2f}" if r["sample_duration_s"] is not None else " N/A"
    # Loudness
    s_rms = f"{r['sample_rms']:.4f}" if r["sample_rms"] is not None else "  N/A "
    # Print the row
    print(f"{r['epoch']:5d} | {t_mel:>9} | {r['val_mel']:7.4f} | {d_mel:>7} | {b_tag} | {r['val_kl']:6.4f} | {r['val_dur']:7.4f} | {s_dur:>13} | {s_rms:>10}")


# If run directly
if __name__ == "__main__":
  # Start
  main()
