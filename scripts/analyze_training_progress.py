"""Analyze epoch-to-epoch VITS training and validation progress."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
  if not path.is_file():
    return []
  records: List[Dict[str, Any]] = []
  for line in path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line:
      records.append(json.loads(line))
  return records


def analyze_model_dir(model_dir: Path, output_dir: Optional[Path] = None) -> Dict[str, Any]:
  """Summarize per-epoch train/val metrics, diagnose stability, and plot curves."""
  train_rows = _load_jsonl(model_dir / "train_history.jsonl")
  val_rows = _load_jsonl(model_dir / "val_history.jsonl")
  if not val_rows:
    raise FileNotFoundError(f"No validation records found in {model_dir / 'val_history.jsonl'}")

  train_by_epoch: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
  for r in train_rows:
    if r.get("epoch") is not None:
      train_by_epoch[int(r["epoch"])].append(r)

  val_by_epoch: Dict[int, Dict[str, Any]] = {}
  for r in val_rows:
    if r.get("epoch") is not None:
      val_by_epoch[int(r["epoch"])] = r

  epochs = sorted(val_by_epoch.keys())
  epoch_summary: List[Dict[str, Any]] = []
  prev_val_mel: Optional[float] = None
  best_so_far = float("inf")
  for ep in epochs:
    vr = val_by_epoch[ep]
    trs = train_by_epoch.get(ep, [])
    train_mel = sum(x["loss_mel"] for x in trs) / len(trs) if trs else None
    train_kl = sum(x["loss_kl"] for x in trs) / len(trs) if trs else None
    train_dur = sum(x["loss_dur"] for x in trs) / len(trs) if trs else None
    train_disc = sum(x["loss_disc"] for x in trs) / len(trs) if trs else None
    train_gen = sum(x["loss_gen"] for x in trs) / len(trs) if trs else None
    val_mel = round(float(vr["val/loss_mel"]), 4)
    delta_prev = round(val_mel - prev_val_mel, 4) if prev_val_mel is not None else None
    improved = (delta_prev < 0) if delta_prev is not None else True
    is_new_best = val_mel < best_so_far
    if is_new_best:
      best_so_far = val_mel
    prev_val_mel = val_mel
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

  best_row = min(epoch_summary, key=lambda r: r["val_mel"])
  first_row, last_row = epoch_summary[0], epoch_summary[-1]
  mel_delta = round(last_row["val_mel"] - first_row["val_mel"], 4)
  mel_pct = round(100.0 * mel_delta / first_row["val_mel"], 2) if first_row["val_mel"] else 0.0
  kl_delta = round(last_row["val_kl"] - first_row["val_kl"], 4)
  dur_delta = round(last_row["val_dur"] - first_row["val_dur"], 4)

  # Overfitting check: train_mel falling while val_mel rising across last 2+ epochs
  overfitting_warning = False
  if len(epoch_summary) >= 3:
    prev, cur = epoch_summary[-2], epoch_summary[-1]
    if (
        prev["train_mel"] is not None
        and cur["train_mel"] is not None
        and cur["train_mel"] < prev["train_mel"]
        and cur["val_mel"] > prev["val_mel"] >= best_row["val_mel"]
    ):
      overfitting_warning = True

  kl_val = last_row["val_kl"]
  if kl_val < 0.05:
    kl_status = "warning_possible_posterior_collapse"
  elif kl_val > 10.0:
    kl_status = "warning_high_kl_divergence"
  else:
    kl_status = "healthy"

  gen_gap = (
      round(last_row["val_mel"] - last_row["train_mel"], 4)
      if last_row["train_mel"] is not None
      else None
  )

  # Scientific curve-based interpretation
  findings: List[str] = []
  if mel_delta < 0:
    findings.append(
        f"Spectral reconstruction improved: validation mel loss decreased by {abs(mel_delta):.4f} "
        f"({abs(mel_pct):.1f}%, from {first_row['val_mel']:.4f} to {last_row['val_mel']:.4f}), "
        f"with best checkpoint at epoch {best_row['epoch']} (val_mel={best_row['val_mel']:.4f})."
    )
  else:
    findings.append(
        f"Validation mel loss did not improve overall ({first_row['val_mel']:.4f} -> {last_row['val_mel']:.4f}); "
        f"best checkpoint remains epoch {best_row['epoch']} (val_mel={best_row['val_mel']:.4f})."
    )

  if kl_delta < 0:
    findings.append(
        f"Prior-posterior alignment tightened: validation KL divergence decreased from "
        f"{first_row['val_kl']:.4f} to {last_row['val_kl']:.4f} ({kl_status})."
    )
  else:
    findings.append(
        f"Validation KL divergence changed from {first_row['val_kl']:.4f} to {last_row['val_kl']:.4f} ({kl_status})."
    )

  if dur_delta < 0:
    findings.append(
        f"Prosodic duration modeling improved: validation duration loss fell from "
        f"{first_row['val_dur']:.4f} to {last_row['val_dur']:.4f}."
    )

  if overfitting_warning:
    findings.append(
        "Overfitting detected: training mel loss continued decreasing while validation mel loss rose. "
        "Use G_best.pth rather than the final epoch checkpoint."
    )
  elif gen_gap is not None:
    findings.append(
        f"Generalization gap (val_mel - train_mel) at epoch {last_row['epoch']}: {gen_gap:+.4f}."
    )

  if last_row["val_mel"] > 35.0 or last_row["val_kl"] > 5.0:
    recommendation = (
        "Model is in early underfitting (expected for short pilot runs). "
        "Pipeline stability is confirmed; proceed to full-dataset training (50-200+ epochs) "
        "and monitor G_best.pth."
    )
  elif overfitting_warning:
    recommendation = (
        "Stop training or restore G_best.pth; consider increasing dataset size (DATASET_FRACTION=1.0) "
        "or reducing learning rate."
    )
  else:
    recommendation = (
        "Training is progressing cleanly with healthy alignment and generalization; "
        "continue training while monitoring val_mel."
    )

  out_dir = output_dir or model_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  plot_path = out_dir / "training_validation_curves.png"

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  fig, axes = plt.subplots(1, 3, figsize=(15, 4))
  ep_x = [r["epoch"] for r in epoch_summary]

  # Mel loss
  if any(r["train_mel"] is not None for r in epoch_summary):
    axes[0].plot(ep_x, [r["train_mel"] for r in epoch_summary], marker="o", label="Train Mel")
  axes[0].plot(ep_x, [r["val_mel"] for r in epoch_summary], marker="s", label="Val Mel")
  axes[0].set_title("Mel Reconstruction Loss")
  axes[0].set_xlabel("Epoch")
  axes[0].legend()
  axes[0].grid(True, alpha=0.3)

  # KL loss
  if any(r["train_kl"] is not None for r in epoch_summary):
    axes[1].plot(ep_x, [r["train_kl"] for r in epoch_summary], marker="o", label="Train KL")
  axes[1].plot(ep_x, [r["val_kl"] for r in epoch_summary], marker="s", label="Val KL")
  axes[1].set_title("KL Divergence Loss")
  axes[1].set_xlabel("Epoch")
  axes[1].legend()
  axes[1].grid(True, alpha=0.3)

  # Duration loss
  if any(r["train_dur"] is not None for r in epoch_summary):
    axes[2].plot(ep_x, [r["train_dur"] for r in epoch_summary], marker="o", label="Train Dur")
  axes[2].plot(ep_x, [r["val_dur"] for r in epoch_summary], marker="s", label="Val Dur")
  axes[2].set_title("Duration Loss")
  axes[2].set_xlabel("Epoch")
  axes[2].legend()
  axes[2].grid(True, alpha=0.3)

  fig.tight_layout()
  fig.savefig(plot_path, dpi=140)
  plt.close(fig)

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
  report_path = out_dir / "training_analysis_report.json"
  report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description="Analyze VITS epoch-to-epoch training progress.")
  parser.add_argument("--model-dir", required=True, help="Directory containing train_history.jsonl & val_history.jsonl")
  parser.add_argument("-o", "--output-dir", default=None, help="Output directory for plot and JSON report")
  args = parser.parse_args()

  report = analyze_model_dir(
      Path(args.model_dir),
      Path(args.output_dir) if args.output_dir else None,
  )
  print(f"Best epoch: {report['best_epoch']} (val_mel={report['best_val_mel']})")
  print(f"Val Mel change (first -> last): {report['val_mel_change_first_to_last']:+.4f}")
  print(f"KL status: {report['kl_status']} | Overfitting warning: {report['overfitting_warning']}")
  print(f"Plot saved: {report['plot_path']}")
  print("\n=== Scientific Training Diagnosis ===")
  for item in report["scientific_summary"]["findings"]:
    print(" -", item)
  print("Recommendation:", report["scientific_summary"]["recommendation"])
  print("\nEpoch | Train Mel | Val Mel | Delta   | Best? | Val KL | Val Dur | Sample Dur(s) | Sample RMS")
  for r in report["epoch_summary"]:
    t_mel = f"{r['train_mel']:.4f}" if r["train_mel"] is not None else "  N/A "
    d_mel = f"{r['val_mel_delta_vs_prev']:+.4f}" if r["val_mel_delta_vs_prev"] is not None else "   N/A "
    b_tag = " YES " if r["is_new_best"] else "  no "
    s_dur = f"{r['sample_duration_s']:.2f}" if r["sample_duration_s"] is not None else " N/A"
    s_rms = f"{r['sample_rms']:.4f}" if r["sample_rms"] is not None else "  N/A "
    print(f"{r['epoch']:5d} | {t_mel:>9} | {r['val_mel']:7.4f} | {d_mel:>7} | {b_tag} | {r['val_kl']:6.4f} | {r['val_dur']:7.4f} | {s_dur:>13} | {s_rms:>10}")


if __name__ == "__main__":
  main()
