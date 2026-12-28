"""Unified single-speaker and multi-speaker VITS trainer."""

import glob
import json
import math
import os

import numpy as np
from scipy.io import wavfile
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import commons
import hf_sync
import utils
from data_utils import (
    DistributedBucketSampler,
    TextAudioCollate,
    TextAudioLoader,
    TextAudioSpeakerCollate,
    TextAudioSpeakerLoader,
)
from losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from models import MultiPeriodDiscriminator, SynthesizerTrn
from text.symbols import symbols


# cuDNN caused "CUDA illegal memory access" in the generator backward pass
# on Kaggle (Tesla T4, torch 2.11.0+cu130), so it is turned off.
torch.backends.cudnn.enabled = False
global_step = 0


def main():
    """Start one process per visible CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError("VITS training requires CUDA; enable a Kaggle GPU accelerator.")

    n_gpus = torch.cuda.device_count()
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    hps = utils.get_hparams()
    if n_gpus == 1:
        run(0, 1, hps)
    else:
        mp.spawn(run, nprocs=n_gpus, args=(n_gpus, hps))


def _uses_speakers(hps):
    n_speakers = int(getattr(hps.data, "n_speakers", 0))
    if n_speakers == 1:
        raise ValueError("data.n_speakers must be 0 for single-speaker or >= 2 for multi-speaker training.")
    return n_speakers > 1


def _build_loaders(rank, n_gpus, hps, use_speakers):
    if use_speakers:
        dataset_cls = TextAudioSpeakerLoader
        collate_fn = TextAudioSpeakerCollate()
    else:
        dataset_cls = TextAudioLoader
        collate_fn = TextAudioCollate()

    train_dataset = dataset_cls(hps.data.training_files, hps.data)
    train_sampler = DistributedBucketSampler(
        train_dataset,
        hps.train.batch_size,
        [32, 300, 400, 500, 600, 700, 800, 900, 1000],
        num_replicas=n_gpus,
        rank=rank,
        shuffle=True,
    )
    train_loader = DataLoader(
        train_dataset,
        num_workers=getattr(hps.train, "num_workers", 8),
        shuffle=False,
        pin_memory=True,
        collate_fn=collate_fn,
        batch_sampler=train_sampler,
    )

    eval_loader = None
    if rank == 0:
        eval_dataset = dataset_cls(hps.data.validation_files, hps.data)
        eval_loader = DataLoader(
            eval_dataset,
            num_workers=getattr(hps.train, "num_workers", 8),
            shuffle=False,
            batch_size=hps.train.batch_size,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
        )
    return train_loader, eval_loader


def run(rank, n_gpus, hps):
    """Distributed worker shared by single- and multi-speaker configurations."""
    global global_step
    use_speakers = _uses_speakers(hps)
    logger = writer = writer_eval = None

    dist.init_process_group(
        backend="nccl", init_method="env://", world_size=n_gpus, rank=rank
    )
    try:
        torch.manual_seed(hps.train.seed)
        torch.cuda.set_device(rank)

        if rank == 0:
            logger = utils.get_logger(hps.model_dir)
            logger.info("Training mode: %s", "multi-speaker" if use_speakers else "single-speaker")
            logger.info(hps)
            utils.check_git_hash(hps.model_dir)
            writer = SummaryWriter(log_dir=hps.model_dir)
            writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

        train_loader, eval_loader = _build_loaders(rank, n_gpus, hps, use_speakers)
        net_g = SynthesizerTrn(
            len(symbols),
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            n_speakers=int(getattr(hps.data, "n_speakers", 0)),
            **hps.model,
        ).cuda(rank)
        net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).cuda(rank)

        optim_g = torch.optim.AdamW(
            net_g.parameters(), hps.train.learning_rate,
            betas=hps.train.betas, eps=hps.train.eps,
        )
        optim_d = torch.optim.AdamW(
            net_d.parameters(), hps.train.learning_rate,
            betas=hps.train.betas, eps=hps.train.eps,
        )
        net_g = DDP(net_g, device_ids=[rank])
        net_d = DDP(net_d, device_ids=[rank])

        g_checkpoints = glob.glob(os.path.join(hps.model_dir, "G_*.pth"))
        d_checkpoints = glob.glob(os.path.join(hps.model_dir, "D_*.pth"))
        hf_repo_id = getattr(hps.train, "hf_repo_id", None)
        if rank == 0 and hf_repo_id and not (g_checkpoints and d_checkpoints):
            if hf_sync.download_latest_from_hf(hf_repo_id, hps.model_dir):
                logger.info("Restored the last saved epoch from %s", hf_repo_id)
            else:
                logger.info("No saved checkpoint in %s; starting at epoch 1", hf_repo_id)
        if n_gpus > 1:
            dist.barrier()
        g_checkpoints = glob.glob(os.path.join(hps.model_dir, "G_*.pth"))
        d_checkpoints = glob.glob(os.path.join(hps.model_dir, "D_*.pth"))
        if g_checkpoints and d_checkpoints:
            _, _, _, epoch_start = utils.load_checkpoint(
                utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), net_g, optim_g
            )
            utils.load_checkpoint(
                utils.latest_checkpoint_path(hps.model_dir, "D_*.pth"), net_d, optim_d
            )
            global_step = (epoch_start - 1) * len(train_loader)
        else:
            epoch_start = 1
            global_step = 0
            if rank == 0 and (g_checkpoints or d_checkpoints):
                logger.warning("Incomplete G/D checkpoint pair; starting a fresh run.")

        scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
            optim_g, gamma=hps.train.lr_decay, last_epoch=epoch_start - 2
        )
        scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
            optim_d, gamma=hps.train.lr_decay, last_epoch=epoch_start - 2
        )
        scaler = torch.amp.GradScaler("cuda", enabled=hps.train.fp16_run)
        best_meta_path = os.path.join(hps.model_dir, "best_metric.json")
        best_val_mel = float("inf")
        if os.path.isfile(best_meta_path):
            try:
                with open(best_meta_path, "r", encoding="utf-8") as f:
                    best_val_mel = float(json.load(f).get("best_val_mel", float("inf")))
            except Exception:
                pass

        if rank == 0:
            if epoch_start > hps.train.epochs:
                logger.info("All %d epochs are already trained.", hps.train.epochs)
            else:
                logger.info("Training epochs %d to %d", epoch_start, hps.train.epochs)

        for epoch in range(epoch_start, hps.train.epochs + 1):
            try:
                train_and_evaluate(
                    rank, epoch, hps, use_speakers,
                    [net_g, net_d], [optim_g, optim_d],
                    [scheduler_g, scheduler_d], scaler,
                    [train_loader, eval_loader], logger,
                    [writer, writer_eval] if rank == 0 else None,
                )
            except torch.cuda.OutOfMemoryError as exc:
                raise RuntimeError(
                    f"CUDA out of memory at epoch {epoch} (batch_size={hps.train.batch_size}). "
                    "Reduce train.batch_size (e.g. 16 -> 8 or 4) and restart."
                ) from exc
            scheduler_g.step()
            scheduler_d.step()
            if rank == 0:
                val_metrics = evaluate(
                    hps, net_g, eval_loader, writer_eval, use_speakers, rank, epoch=epoch, logger=logger
                )
                if val_metrics["val/loss_mel"] < best_val_mel:
                    best_val_mel = val_metrics["val/loss_mel"]
                    utils.save_checkpoint(
                        net_g, optim_g, hps.train.learning_rate, epoch + 1,
                        os.path.join(hps.model_dir, "G_best.pth"),
                    )
                    utils.save_checkpoint(
                        net_d, optim_d, hps.train.learning_rate, epoch + 1,
                        os.path.join(hps.model_dir, "D_best.pth"),
                    )
                    with open(best_meta_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {"best_val_mel": best_val_mel, "epoch": epoch, "global_step": global_step},
                            f,
                            indent=2,
                        )
                    logger.info("New best validation mel loss: %.4f (epoch %d)", best_val_mel, epoch)

                if getattr(hps.train, "save_every_epoch", True):
                    keep_last = int(getattr(hps.train, "keep_last_checkpoints", 1))
                    g_ckpt_path = os.path.join(hps.model_dir, f"G_{global_step}.pth")
                    d_ckpt_path = os.path.join(hps.model_dir, f"D_{global_step}.pth")
                    utils.save_checkpoint(
                        net_g, optim_g, hps.train.learning_rate, epoch + 1, g_ckpt_path,
                    )
                    utils.save_checkpoint(
                        net_d, optim_d, hps.train.learning_rate, epoch + 1, d_ckpt_path,
                    )
                    utils.prune_checkpoints(hps.model_dir, "G_*.pth", keep_last=keep_last)
                    utils.prune_checkpoints(hps.model_dir, "D_*.pth", keep_last=keep_last)
                    if hf_repo_id:
                        try:
                            hf_sync.sync_checkpoint_to_hf(
                                hf_repo_id,
                                hps.model_dir,
                                g_ckpt_path,
                                d_ckpt_path,
                                extra_files=getattr(hps.train, "hf_extra_files", []),
                            )
                        except Exception as exc:
                            logger.error("\u274c Epoch %d NOT saved to Hugging Face: %s", epoch, exc)
                            raise
                        logger.info("\u2705 Epoch %d saved to Hugging Face (%s)", epoch, hf_repo_id)
    finally:
        if writer is not None:
            writer.close()
        if writer_eval is not None:
            writer_eval.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _move_batch_to_device(batch, rank, use_speakers):
    if use_speakers:
        x, x_lengths, spec, spec_lengths, y, y_lengths, speakers = batch
        speakers = speakers.cuda(rank, non_blocking=True)
    else:
        x, x_lengths, spec, spec_lengths, y, y_lengths = batch
        speakers = None
    values = [x, x_lengths, spec, spec_lengths, y, y_lengths]
    values = [value.cuda(rank, non_blocking=True) for value in values]
    return (*values, speakers)


def train_and_evaluate(
    rank, epoch, hps, use_speakers, nets, optims, schedulers, scaler,
    loaders, logger, writers,
):
    net_g, net_d = nets
    optim_g, optim_d = optims
    scheduler_g, scheduler_d = schedulers
    train_loader, eval_loader = loaders
    writer, writer_eval = writers if writers is not None else (None, None)
    train_loader.batch_sampler.set_epoch(epoch)

    global global_step
    net_g.train()
    net_d.train()
    for batch_idx, batch in enumerate(train_loader):
        x, x_lengths, spec, spec_lengths, y, y_lengths, speakers = _move_batch_to_device(
            batch, rank, use_speakers
        )
        with torch.amp.autocast("cuda", enabled=hps.train.fp16_run):
            model_inputs = (x, x_lengths, spec, spec_lengths)
            if speakers is not None:
                model_inputs += (speakers,)
            y_hat, l_length, attn, ids_slice, x_mask, z_mask, latents = net_g(*model_inputs)
            z, z_p, m_p, logs_p, m_q, logs_q = latents

            mel = spec_to_mel_torch(
                spec, hps.data.filter_length, hps.data.n_mel_channels,
                hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
            )
            y_mel = commons.slice_segments(
                mel, ids_slice, hps.train.segment_size // hps.data.hop_length
            )
            y_hat_mel = mel_spectrogram_torch(
                y_hat.squeeze(1).float(), hps.data.filter_length, hps.data.n_mel_channels,
                hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                hps.data.mel_fmin, hps.data.mel_fmax,
            )
            y = commons.slice_segments(
                y, ids_slice * hps.data.hop_length, hps.train.segment_size
            )
            y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
            with torch.amp.autocast("cuda", enabled=False):
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                    y_d_hat_r, y_d_hat_g
                )
        if not torch.isfinite(loss_disc):
            raise FloatingPointError(f"Non-finite discriminator loss at step {global_step}: {loss_disc.item()}")

        optim_d.zero_grad(set_to_none=True)
        scaler.scale(loss_disc).backward()
        scaler.unscale_(optim_d)
        grad_norm_d = commons.clip_grad_value_(net_d.parameters(), None)
        scaler.step(optim_d)

        with torch.amp.autocast("cuda", enabled=hps.train.fp16_run):
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
            with torch.amp.autocast("cuda", enabled=False):
                loss_dur = l_length.float().sum()
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen, losses_gen = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl
        if not torch.isfinite(loss_gen_all):
            raise FloatingPointError(
                f"Non-finite generator loss at step {global_step}: "
                f"gen={loss_gen.item()}, fm={loss_fm.item()}, mel={loss_mel.item()}, "
                f"dur={loss_dur.item()}, kl={loss_kl.item()}"
            )

        optim_g.zero_grad(set_to_none=True)
        scaler.scale(loss_gen_all).backward()
        scaler.unscale_(optim_g)
        grad_norm_g = commons.clip_grad_value_(net_g.parameters(), None)
        scaler.step(optim_g)
        scaler.update()

        if rank == 0:
            if global_step % hps.train.log_interval == 0:
                lr = optim_g.param_groups[0]["lr"]
                losses = [loss_disc, loss_gen, loss_fm, loss_mel, loss_dur, loss_kl]
                logger.info("Train Epoch: {} [{:.0f}%]".format(
                    epoch, 100.0 * batch_idx / len(train_loader)
                ))
                logger.info([value.item() for value in losses] + [global_step, lr])
                scalar_dict = {
                    "loss/g/total": loss_gen_all,
                    "loss/d/total": loss_disc,
                    "learning_rate": lr,
                    "grad_norm_d": grad_norm_d,
                    "grad_norm_g": grad_norm_g,
                    "loss/g/fm": loss_fm,
                    "loss/g/mel": loss_mel,
                    "loss/g/dur": loss_dur,
                    "loss/g/kl": loss_kl,
                }
                scalar_dict.update({f"loss/g/{i}": v for i, v in enumerate(losses_gen)})
                scalar_dict.update({f"loss/d_r/{i}": v for i, v in enumerate(losses_disc_r)})
                scalar_dict.update({f"loss/d_g/{i}": v for i, v in enumerate(losses_disc_g)})
                image_dict = {
                    "slice/mel_org": utils.plot_spectrogram_to_numpy(y_mel[0].detach().cpu().numpy()),
                    "slice/mel_gen": utils.plot_spectrogram_to_numpy(y_hat_mel[0].detach().cpu().numpy()),
                    "all/mel": utils.plot_spectrogram_to_numpy(mel[0].detach().cpu().numpy()),
                    "all/attn": utils.plot_alignment_to_numpy(attn[0, 0].detach().cpu().numpy()),
                }
                utils.summarize(writer, global_step, images=image_dict, scalars=scalar_dict)
                utils.append_jsonl_record(
                    os.path.join(hps.model_dir, "train_history.jsonl"),
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "lr": float(lr),
                        "loss_disc": float(loss_disc.item()),
                        "loss_gen": float(loss_gen.item()),
                        "loss_fm": float(loss_fm.item()),
                        "loss_mel": float(loss_mel.item()),
                        "loss_dur": float(loss_dur.item()),
                        "loss_kl": float(loss_kl.item()),
                        "loss_gen_all": float(loss_gen_all.item()),
                    },
                )

            if global_step > 0 and global_step % hps.train.eval_interval == 0:
                evaluate(hps, net_g, eval_loader, writer_eval, use_speakers, rank, epoch=epoch, logger=logger)
                keep_last = int(getattr(hps.train, "keep_last_checkpoints", 1))
                utils.save_checkpoint(
                    net_g, optim_g, hps.train.learning_rate, epoch,
                    os.path.join(hps.model_dir, f"G_{global_step}.pth"),
                )
                utils.save_checkpoint(
                    net_d, optim_d, hps.train.learning_rate, epoch,
                    os.path.join(hps.model_dir, f"D_{global_step}.pth"),
                )
                utils.prune_checkpoints(hps.model_dir, "G_*.pth", keep_last=keep_last)
                utils.prune_checkpoints(hps.model_dir, "D_*.pth", keep_last=keep_last)
        global_step += 1

    if rank == 0:
        logger.info("====> Epoch: %s", epoch)


def evaluate(hps, generator, eval_loader, writer_eval, use_speakers, rank, epoch=None, logger=None):
    if eval_loader is None or len(eval_loader) == 0:
        raise RuntimeError("Validation loader is empty; check data.validation_files.")
    generator.eval()
    gen_module = generator.module if hasattr(generator, "module") else generator
    total_mel = 0.0
    total_kl = 0.0
    total_dur = 0.0
    n_batches = 0
    image_dict = {}
    audio_dict = {}

    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(eval_loader):
                x, x_lengths, spec, spec_lengths, y, y_lengths, speakers = _move_batch_to_device(
                    batch, rank, use_speakers
                )
                model_inputs = (x, x_lengths, spec, spec_lengths)
                if speakers is not None:
                    model_inputs += (speakers,)
                y_hat_seg, l_length, attn, ids_slice, x_mask, z_mask, latents = gen_module(*model_inputs)
                _, z_p, m_p, logs_p, _, logs_q = latents

                mel_full = spec_to_mel_torch(
                    spec, hps.data.filter_length, hps.data.n_mel_channels,
                    hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
                )
                y_mel = commons.slice_segments(
                    mel_full, ids_slice, hps.train.segment_size // hps.data.hop_length
                )
                y_hat_mel_seg = mel_spectrogram_torch(
                    y_hat_seg.squeeze(1).float(), hps.data.filter_length,
                    hps.data.n_mel_channels, hps.data.sampling_rate,
                    hps.data.hop_length, hps.data.win_length,
                    hps.data.mel_fmin, hps.data.mel_fmax,
                )
                b_mel = F.l1_loss(y_mel, y_hat_mel_seg).item() * hps.train.c_mel
                b_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask).item() * hps.train.c_kl
                b_dur = l_length.float().sum().item()
                if not (math.isfinite(b_mel) and math.isfinite(b_kl) and math.isfinite(b_dur)):
                    raise FloatingPointError("Non-finite validation metric detected.")
                total_mel += b_mel
                total_kl += b_kl
                total_dur += b_dur
                n_batches += 1

                if batch_idx == 0:
                    x1, x_len1, y1, y_len1 = x[:1], x_lengths[:1], y[:1], y_lengths[:1]
                    spk1 = speakers[:1] if speakers is not None else None
                    if spk1 is not None:
                        y_hat_inf, _, mask_inf, *_ = gen_module.infer(x1, x_len1, spk1, max_len=1000)
                    else:
                        y_hat_inf, _, mask_inf, *_ = gen_module.infer(x1, x_len1, max_len=1000)
                    y_hat_lengths = mask_inf.sum([1, 2]).long() * hps.data.hop_length
                    y_hat_mel_inf = mel_spectrogram_torch(
                        y_hat_inf.squeeze(1).float(), hps.data.filter_length,
                        hps.data.n_mel_channels, hps.data.sampling_rate,
                        hps.data.hop_length, hps.data.win_length,
                        hps.data.mel_fmin, hps.data.mel_fmax,
                    )
                    image_dict = {"gen/mel": utils.plot_spectrogram_to_numpy(y_hat_mel_inf[0].cpu().numpy())}
                    gen_wav_tensor = y_hat_inf[0, :, :y_hat_lengths[0]]
                    audio_dict = {"gen/audio": gen_wav_tensor}
                    sample_audio_np = gen_wav_tensor.squeeze(0).detach().cpu().float().numpy()
                    if global_step == 0:
                        image_dict["gt/mel"] = utils.plot_spectrogram_to_numpy(mel_full[0].cpu().numpy())
                        audio_dict["gt/audio"] = y1[0, :, :y_len1[0]]
                        gt_np = y1[0, :, :y_len1[0]].squeeze(0).detach().cpu().float().numpy()
                        val_samples_dir = os.path.join(hps.model_dir, "val_samples")
                        os.makedirs(val_samples_dir, exist_ok=True)
                        gt_path = os.path.join(val_samples_dir, "gt_reference.wav")
                        if not os.path.exists(gt_path) and gt_np.size > 0:
                            wavfile.write(gt_path, hps.data.sampling_rate, np.clip(np.round(gt_np * 32767.0), -32768, 32767).astype(np.int16))

        sample_meta = {}
        if epoch is not None and "sample_audio_np" in locals() and sample_audio_np.size > 0:
            val_samples_dir = os.path.join(hps.model_dir, "val_samples")
            os.makedirs(val_samples_dir, exist_ok=True)
            sample_wav_path = os.path.join(val_samples_dir, f"epoch_{int(epoch):04d}.wav")
            peak = float(np.max(np.abs(sample_audio_np)))
            scaled = sample_audio_np * (0.99 / peak) if peak > 0.99 else sample_audio_np
            wavfile.write(sample_wav_path, hps.data.sampling_rate, np.clip(np.round(scaled * 32767.0), -32768, 32767).astype(np.int16))
            sample_meta = {
                "sample_wav": sample_wav_path,
                "sample_duration_s": round(float(sample_audio_np.size) / float(hps.data.sampling_rate), 3),
                "sample_rms": round(float(np.sqrt(np.mean(sample_audio_np ** 2))), 4),
            }

        metrics = {
            "val/loss_mel": total_mel / max(1, n_batches),
            "val/loss_kl": total_kl / max(1, n_batches),
            "val/loss_dur": total_dur / max(1, n_batches),
        }
        metrics["val/loss_total"] = metrics["val/loss_mel"] + metrics["val/loss_kl"] + metrics["val/loss_dur"]

        if writer_eval is not None:
            utils.summarize(
                writer=writer_eval,
                global_step=global_step,
                scalars=metrics,
                images=image_dict,
                audios=audio_dict,
                audio_sampling_rate=hps.data.sampling_rate,
            )
        utils.append_jsonl_record(
            os.path.join(hps.model_dir, "val_history.jsonl"),
            {"epoch": epoch, "global_step": global_step, **metrics, **sample_meta},
        )
        if logger is not None:
            logger.info(
                "Validation (epoch=%s, step=%d): mel=%.4f, kl=%.4f, dur=%.4f, total=%.4f",
                epoch, global_step, metrics["val/loss_mel"], metrics["val/loss_kl"],
                metrics["val/loss_dur"], metrics["val/loss_total"],
            )
        return metrics
    finally:
        generator.train()


if __name__ == "__main__":
    main()
