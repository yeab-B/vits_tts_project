"""Unified single-speaker and multi-speaker VITS trainer."""

# glob: find files by a name pattern, such as G_*.pth
import glob
# json: read and write JSON files
import json
# math: math functions
import math
# os: folders, paths and computer settings
import os

# NumPy: math with lists of numbers
import numpy as np
# wavfile: save sound as a .wav file
from scipy.io import wavfile
# PyTorch: the AI library
import torch
# F: ready-made functions, such as the L1 mistake
from torch.nn import functional as F
# DataLoader: gives the data in small groups (batches)
from torch.utils.data import DataLoader
# SummaryWriter: writes graphs for TensorBoard
from torch.utils.tensorboard import SummaryWriter
# Tools to train on more than one GPU
import torch.distributed as dist
# Tool to start one process per GPU
import torch.multiprocessing as mp
# DDP: keeps the models on all GPUs the same
from torch.nn.parallel import DistributedDataParallel as DDP

# Project helpers for cutting, masking and clipping
import commons
# Project code that saves to and loads from Hugging Face
import hf_sync
# Project helpers: settings, saving, loading and logging
import utils
# Project code that reads the data
from data_utils import (
    # Puts clips of similar length together
    DistributedBucketSampler,
    # Pads a batch to the same length (one speaker)
    TextAudioCollate,
    # Reads text and audio (one speaker)
    TextAudioLoader,
    # Pads a batch to the same length (many speakers)
    TextAudioSpeakerCollate,
    # Reads text, audio and speaker number (many speakers)
    TextAudioSpeakerLoader,
)
# The four mistake (loss) functions
from losses import discriminator_loss, feature_loss, generator_loss, kl_loss
# Functions that make mel spectrograms (sound pictures)
from mel_processing import mel_spectrogram_torch, spec_to_mel_torch
# The judges and the VITS model
from models import MultiPeriodDiscriminator, SynthesizerTrn
# The list of all characters the model knows
from text.symbols import symbols


# cuDNN caused "CUDA illegal memory access" in the generator backward pass
# on Kaggle (Tesla T4, torch 2.11.0+cu130), so it is turned off.
# Turn off cuDNN, a GPU speed library that caused crashes on Kaggle
torch.backends.cudnn.enabled = False
# Counts how many batches have been trained
global_step = 0


# The program starts here
def main():
    """Start one process per visible CUDA device."""
    # Training needs a GPU
    if not torch.cuda.is_available():
        # Stop with a clear message if there is none
        raise RuntimeError("VITS training requires CUDA; enable a Kaggle GPU accelerator.")

    # How many GPUs there are
    n_gpus = torch.cuda.device_count()
    # Where the GPU processes meet: this computer
    os.environ.setdefault("MASTER_ADDR", "localhost")
    # The port number they use to talk
    os.environ.setdefault("MASTER_PORT", "29500")
    # Turn off a direct GPU link that can fail on Kaggle
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    # Turn off a network type that Kaggle does not have
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    # Read the settings file and the model name from the command
    hps = utils.get_hparams()
    # With one GPU
    if n_gpus == 1:
        # Train directly
        run(0, 1, hps)
    # With more GPUs
    else:
        # Start one training process for each GPU
        mp.spawn(run, nprocs=n_gpus, args=(n_gpus, hps))


# Decides if this is a many-speaker training
def _uses_speakers(hps):
    # Read the number of speakers
    n_speakers = int(getattr(hps.data, "n_speakers", 0))
    # Exactly 1 is not allowed
    if n_speakers == 1:
        # Use 0 for one speaker, or 2 and more
        raise ValueError("data.n_speakers must be 0 for single-speaker or >= 2 for multi-speaker training.")
    # True when there are many speakers
    return n_speakers > 1


# Builds the data loaders
def _build_loaders(rank, n_gpus, hps, use_speakers):
    # With many speakers
    if use_speakers:
        # Use the reader that also gives the speaker number
        dataset_cls = TextAudioSpeakerLoader
        # And its padding tool
        collate_fn = TextAudioSpeakerCollate()
    # With one speaker
    else:
        # Use the simple reader
        dataset_cls = TextAudioLoader
        # And the simple padding tool
        collate_fn = TextAudioCollate()

    # Open the training list
    train_dataset = dataset_cls(hps.data.training_files, hps.data)
    # Make the tool that groups clips of similar length, to save memory
    train_sampler = DistributedBucketSampler(
        # The training data
        train_dataset,
        # How many clips in one batch
        hps.train.batch_size,
        # The length groups (in spectrogram frames)
        [32, 300, 400, 500, 600, 700, 800, 900, 1000],
        # Number of GPUs sharing the data
        num_replicas=n_gpus,
        # The number of this GPU
        rank=rank,
        # Mix the order every epoch
        shuffle=True,
    )
    # Make the training loader
    train_loader = DataLoader(
        # The data to read
        train_dataset,
        # Number of helpers that load data
        num_workers=getattr(hps.train, "num_workers", 8),
        # No extra mixing: the sampler already does it
        shuffle=False,
        # Makes copying to the GPU faster
        pin_memory=True,
        # Pads the clips of a batch
        collate_fn=collate_fn,
        # Uses the length groups
        batch_sampler=train_sampler,
    )

    # No validation loader yet
    eval_loader = None
    # Only the first GPU does validation
    if rank == 0:
        # Open the validation list
        eval_dataset = dataset_cls(hps.data.validation_files, hps.data)
        # Make the validation loader
        eval_loader = DataLoader(
            # The data to read
            eval_dataset,
            # Number of helpers
            num_workers=getattr(hps.train, "num_workers", 8),
            # Always the same order
            shuffle=False,
            # Clips per batch
            batch_size=hps.train.batch_size,
            # Faster copying to the GPU
            pin_memory=True,
            # Keep the last, smaller batch too
            drop_last=False,
            # Pads the clips
            collate_fn=collate_fn,
        )
    # Give back both loaders
    return train_loader, eval_loader


# The training work of one GPU
def run(rank, n_gpus, hps):
    """Distributed worker shared by single- and multi-speaker configurations."""
    # Use the shared batch counter
    global global_step
    # One speaker or many?
    use_speakers = _uses_speakers(hps)
    # No log writers yet
    logger = writer = writer_eval = None

    # Join the group of GPU processes
    dist.init_process_group(
        # nccl: how NVIDIA GPUs talk to each other
        backend="nccl", init_method="env://", world_size=n_gpus, rank=rank
    )
    # Whatever happens, clean up at the end
    try:
        # Fixed random start, so runs can be repeated
        torch.manual_seed(hps.train.seed)
        # Use this GPU
        torch.cuda.set_device(rank)

        # Only the first GPU writes logs
        if rank == 0:
            # Start the log file
            logger = utils.get_logger(hps.model_dir)
            # Write the training type
            logger.info("Training mode: %s", "multi-speaker" if use_speakers else "single-speaker")
            # Write all settings
            logger.info(hps)
            # Note which code version is used
            utils.check_git_hash(hps.model_dir)
            # Graph writer for training
            writer = SummaryWriter(log_dir=hps.model_dir)
            # Graph writer for validation
            writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

        # Load the data
        train_loader, eval_loader = _build_loaders(rank, n_gpus, hps, use_speakers)
        # Build the VITS model (generator)
        net_g = SynthesizerTrn(
            # Number of characters
            len(symbols),
            # Height of the spectrogram
            hps.data.filter_length // 2 + 1,
            # Length, in frames, of the small audio piece used in training
            hps.train.segment_size // hps.data.hop_length,
            # Number of speakers
            n_speakers=int(getattr(hps.data, "n_speakers", 0)),
            # All other model settings
            **hps.model,
        # Move the model to this GPU
        ).cuda(rank)
        # Build the judges (discriminators) on this GPU
        net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).cuda(rank)

        # Optimizer of the model: changes its numbers to make mistakes smaller
        optim_g = torch.optim.AdamW(
            # The model's numbers and the learning rate (size of each step)
            net_g.parameters(), hps.train.learning_rate,
            # Extra optimizer settings
            betas=hps.train.betas, eps=hps.train.eps,
        )
        # Optimizer of the judges
        optim_d = torch.optim.AdamW(
            # The judges' numbers and the learning rate
            net_d.parameters(), hps.train.learning_rate,
            # Extra optimizer settings
            betas=hps.train.betas, eps=hps.train.eps,
        )
        # Keep the model the same on all GPUs
        net_g = DDP(net_g, device_ids=[rank])
        # Keep the judges the same on all GPUs
        net_d = DDP(net_d, device_ids=[rank])

        # Look for saved model files
        g_checkpoints = glob.glob(os.path.join(hps.model_dir, "G_*.pth"))
        # Look for saved judge files
        d_checkpoints = glob.glob(os.path.join(hps.model_dir, "D_*.pth"))
        # The Hugging Face storage name, if set
        hf_repo_id = getattr(hps.train, "hf_repo_id", None)
        # If nothing is saved here but online storage is set
        if rank == 0 and hf_repo_id and not (g_checkpoints and d_checkpoints):
            # Download the last saved epoch
            if hf_sync.download_latest_from_hf(hf_repo_id, hps.model_dir):
                # Say it was restored
                logger.info("Restored the last saved epoch from %s", hf_repo_id)
            # If nothing was found online
            else:
                # Say we start from epoch 1
                logger.info("No saved checkpoint in %s; starting at epoch 1", hf_repo_id)
        # With many GPUs
        if n_gpus > 1:
            # Wait until the download is finished
            dist.barrier()
        # Look again for model files
        g_checkpoints = glob.glob(os.path.join(hps.model_dir, "G_*.pth"))
        # Look again for judge files
        d_checkpoints = glob.glob(os.path.join(hps.model_dir, "D_*.pth"))
        # If both exist, continue from them
        if g_checkpoints and d_checkpoints:
            # Load the model, its optimizer and the next epoch number
            _, _, _, epoch_start = utils.load_checkpoint(
                # The newest model file
                utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), net_g, optim_g
            )
            # Load the judges too
            utils.load_checkpoint(
                # The newest judge file
                utils.latest_checkpoint_path(hps.model_dir, "D_*.pth"), net_d, optim_d
            )
            # Set the batch counter to where we stopped
            global_step = (epoch_start - 1) * len(train_loader)
        # If there is nothing to load
        else:
            # Start at epoch 1
            epoch_start = 1
            # Start the counter at 0
            global_step = 0
            # If only one of the two files exists
            if rank == 0 and (g_checkpoints or d_checkpoints):
                # Warn that we start again
                logger.warning("Incomplete G/D checkpoint pair; starting a fresh run.")

        # Makes the learning rate a little smaller after each epoch
        scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
            # By this factor, continuing from the right epoch
            optim_g, gamma=hps.train.lr_decay, last_epoch=epoch_start - 2
        )
        # The same for the judges
        scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
            # By the same factor
            optim_d, gamma=hps.train.lr_decay, last_epoch=epoch_start - 2
        )
        # Helps 16 bit training not to lose very small numbers
        scaler = torch.amp.GradScaler("cuda", enabled=hps.train.fp16_run)
        # File that remembers the best result
        best_meta_path = os.path.join(hps.model_dir, "best_metric.json")
        # The best mistake so far; start with infinity
        best_val_mel = float("inf")
        # If that file exists
        if os.path.isfile(best_meta_path):
            # Try to read it
            try:
                # Open it
                with open(best_meta_path, "r", encoding="utf-8") as f:
                    # Take the best value
                    best_val_mel = float(json.load(f).get("best_val_mel", float("inf")))
            # If the file is broken
            except Exception:
                # Ignore it
                pass

        # On the first GPU
        if rank == 0:
            # If all epochs are already done
            if epoch_start > hps.train.epochs:
                # Say so
                logger.info("All %d epochs are already trained.", hps.train.epochs)
            # Otherwise
            else:
                # Say which epochs will be trained
                logger.info("Training epochs %d to %d", epoch_start, hps.train.epochs)

        # THE MAIN LOOP: one round is one epoch (all training data once)
        for epoch in range(epoch_start, hps.train.epochs + 1):
            # Try to train one epoch
            try:
                # Train on all batches
                train_and_evaluate(
                    # GPU number, epoch, settings, speaker type
                    rank, epoch, hps, use_speakers,
                    # The two models and their optimizers
                    [net_g, net_d], [optim_g, optim_d],
                    # The learning rate tools and the 16 bit helper
                    [scheduler_g, scheduler_d], scaler,
                    # The data and the logger
                    [train_loader, eval_loader], logger,
                    # The graph writers (first GPU only)
                    [writer, writer_eval] if rank == 0 else None,
                )
            # If the GPU memory is full
            except torch.cuda.OutOfMemoryError as exc:
                # Stop with advice
                raise RuntimeError(
                    # Say where it happened
                    f"CUDA out of memory at epoch {epoch} (batch_size={hps.train.batch_size}). "
                    # Say what to change
                    "Reduce train.batch_size (e.g. 16 -> 8 or 4) and restart."
                # Keep the original error
                ) from exc
            # Lower the model's learning rate a little
            scheduler_g.step()
            # Lower the judges' learning rate a little
            scheduler_d.step()
            # Only the first GPU checks and saves
            if rank == 0:
                # Test the model on the validation data
                val_metrics = evaluate(
                    # The model, data and writers
                    hps, net_g, eval_loader, writer_eval, use_speakers, rank, epoch=epoch, logger=logger
                )
                # If this is the best result so far (smaller mel mistake)
                if val_metrics["val/loss_mel"] < best_val_mel:
                    # Remember it
                    best_val_mel = val_metrics["val/loss_mel"]
                    # Save the best model
                    utils.save_checkpoint(
                        # With the next epoch number
                        net_g, optim_g, hps.train.learning_rate, epoch + 1,
                        # As G_best.pth
                        os.path.join(hps.model_dir, "G_best.pth"),
                    )
                    # Save the best judges
                    utils.save_checkpoint(
                        # With the next epoch number
                        net_d, optim_d, hps.train.learning_rate, epoch + 1,
                        # As D_best.pth
                        os.path.join(hps.model_dir, "D_best.pth"),
                    )
                    # Open the best-result file
                    with open(best_meta_path, "w", encoding="utf-8") as f:
                        # Write into it
                        json.dump(
                            # The score, epoch and batch counter
                            {"best_val_mel": best_val_mel, "epoch": epoch, "global_step": global_step},
                            f,
                            indent=2,
                        )
                    # Log the new best result
                    logger.info("New best validation mel loss: %.4f (epoch %d)", best_val_mel, epoch)

                # If saving after every epoch is on
                if getattr(hps.train, "save_every_epoch", True):
                    # How many saved files to keep
                    keep_last = int(getattr(hps.train, "keep_last_checkpoints", 1))
                    # File name of this model save
                    g_ckpt_path = os.path.join(hps.model_dir, f"G_{global_step}.pth")
                    # File name of this judge save
                    d_ckpt_path = os.path.join(hps.model_dir, f"D_{global_step}.pth")
                    # Save the model
                    utils.save_checkpoint(
                        # With the next epoch number, so it continues from there
                        net_g, optim_g, hps.train.learning_rate, epoch + 1, g_ckpt_path,
                    )
                    # Save the judges
                    utils.save_checkpoint(
                        # The same way
                        net_d, optim_d, hps.train.learning_rate, epoch + 1, d_ckpt_path,
                    )
                    # Delete older model files
                    utils.prune_checkpoints(hps.model_dir, "G_*.pth", keep_last=keep_last)
                    # Delete older judge files
                    utils.prune_checkpoints(hps.model_dir, "D_*.pth", keep_last=keep_last)
                    # If online storage is set
                    if hf_repo_id:
                        # Try to upload
                        try:
                            # Upload to Hugging Face
                            hf_sync.sync_checkpoint_to_hf(
                                # The storage name
                                hf_repo_id,
                                # The local model folder
                                hps.model_dir,
                                # The model file
                                g_ckpt_path,
                                # The judge file
                                d_ckpt_path,
                                # Extra files, such as the speaker numbers
                                extra_files=getattr(hps.train, "hf_extra_files", []),
                            )
                        # If the upload failed
                        except Exception as exc:
                            # Write clearly that the epoch was NOT saved
                            logger.error("\u274c Epoch %d NOT saved to Hugging Face: %s", epoch, exc)
                            # And stop the training
                            raise
                        # Write that the epoch was saved
                        logger.info("\u2705 Epoch %d saved to Hugging Face (%s)", epoch, hf_repo_id)
    # Always do this at the end
    finally:
        # If there is a training writer
        if writer is not None:
            # Close it
            writer.close()
        # If there is a validation writer
        if writer_eval is not None:
            # Close it
            writer_eval.close()
        # If the GPU group was started
        if dist.is_initialized():
            # Close it
            dist.destroy_process_group()


# Moves one batch to the GPU
def _move_batch_to_device(batch, rank, use_speakers):
    # With many speakers
    if use_speakers:
        # The batch has text, spectrogram, audio, their lengths and speakers
        x, x_lengths, spec, spec_lengths, y, y_lengths, speakers = batch
        # Move the speaker numbers to the GPU
        speakers = speakers.cuda(rank, non_blocking=True)
    # With one speaker
    else:
        # The same without speakers
        x, x_lengths, spec, spec_lengths, y, y_lengths = batch
        # No speaker number
        speakers = None
    # Put the six items in a list
    values = [x, x_lengths, spec, spec_lengths, y, y_lengths]
    # Move each to the GPU
    values = [value.cuda(rank, non_blocking=True) for value in values]
    # Give them back, with the speakers at the end
    return (*values, speakers)


# Trains one epoch
def train_and_evaluate(
    # What it receives
    rank, epoch, hps, use_speakers, nets, optims, schedulers, scaler,
    loaders, logger, writers,
):
    # The model (G) and the judges (D)
    net_g, net_d = nets
    # Their optimizers
    optim_g, optim_d = optims
    # Their learning rate tools
    scheduler_g, scheduler_d = schedulers
    # The data loaders
    train_loader, eval_loader = loaders
    # The graph writers, if any
    writer, writer_eval = writers if writers is not None else (None, None)
    # Mix the data differently in each epoch
    train_loader.batch_sampler.set_epoch(epoch)

    # Use the shared batch counter
    global global_step
    # Put the model in training mode
    net_g.train()
    # Put the judges in training mode
    net_d.train()
    # THE BATCH LOOP: take one batch at a time
    for batch_idx, batch in enumerate(train_loader):
        # Move the batch to the GPU: x is text, spec is spectrogram, y is real audio
        x, x_lengths, spec, spec_lengths, y, y_lengths, speakers = _move_batch_to_device(
            # The batch and the GPU number
            batch, rank, use_speakers
        )
        # Use 16 bit numbers where it is safe
        with torch.amp.autocast("cuda", enabled=hps.train.fp16_run):
            # The inputs of the model
            model_inputs = (x, x_lengths, spec, spec_lengths)
            # With many speakers
            if speakers is not None:
                # Add the speaker numbers
                model_inputs += (speakers,)
            # FORWARD PASS: text encoder, posterior encoder, flow, alignment, duration, decoder
            y_hat, l_length, attn, ids_slice, x_mask, z_mask, latents = net_g(*model_inputs)
            # The hidden codes: z (from real audio), z_p (after flow), m_p and logs_p (text guess), m_q and logs_q (audio)
            z, z_p, m_p, logs_p, m_q, logs_q = latents

            # Turn the real spectrogram into a mel spectrogram
            mel = spec_to_mel_torch(
                # Sizes used for this
                spec, hps.data.filter_length, hps.data.n_mel_channels,
                # More sizes
                hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
            )
            # Cut the same small piece from it as the decoder made
            y_mel = commons.slice_segments(
                # Where the piece starts and how long it is
                mel, ids_slice, hps.train.segment_size // hps.data.hop_length
            )
            # Make a mel spectrogram of the made audio
            y_hat_mel = mel_spectrogram_torch(
                # The made audio and the sizes
                y_hat.squeeze(1).float(), hps.data.filter_length, hps.data.n_mel_channels,
                # More sizes
                hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length,
                # Lowest and highest sound frequency
                hps.data.mel_fmin, hps.data.mel_fmax,
            )
            # Cut the matching piece of the real audio
            y = commons.slice_segments(
                # The start in audio samples and the length
                y, ids_slice * hps.data.hop_length, hps.train.segment_size
            )
            # JUDGES, first time: look at real and made audio (detach: the model does not learn here)
            y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
            # Calculate mistakes in full precision
            with torch.amp.autocast("cuda", enabled=False):
                # Judges' mistake: real should score 1, made should score 0
                loss_disc, losses_disc_r, losses_disc_g = discriminator_loss(
                    # The judges' scores
                    y_d_hat_r, y_d_hat_g
                )
        # If the mistake is not a normal number
        if not torch.isfinite(loss_disc):
            # Stop training
            raise FloatingPointError(f"Non-finite discriminator loss at step {global_step}: {loss_disc.item()}")

        # Clear the judges' old learning directions
        optim_d.zero_grad(set_to_none=True)
        # BACKWARD for judges: work out how each number caused the mistake
        scaler.scale(loss_disc).backward()
        # Return the directions to their normal size
        scaler.unscale_(optim_d)
        # Measure the size of the directions (no cutting here)
        grad_norm_d = commons.clip_grad_value_(net_d.parameters(), None)
        # Update the judges
        scaler.step(optim_d)

        # 16 bit again
        with torch.amp.autocast("cuda", enabled=hps.train.fp16_run):
            # JUDGES, second time: now the model learns from their answer
            y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
            # Mistakes in full precision
            with torch.amp.autocast("cuda", enabled=False):
                # Duration mistake: wrong length for each letter
                loss_dur = l_length.float().sum()
                # Mel mistake: how different the sound pictures are, times 45
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
                # Kullback-Leibler mistake: text guess against the real sound code
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
                # Feature matching mistake: how different the judges' inner views are
                loss_fm = feature_loss(fmap_r, fmap_g)
                # Adversarial mistake: the model did not fool the judges
                loss_gen, losses_gen = generator_loss(y_d_hat_g)
                # Add all five mistakes into one number
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl
        # If it is not a normal number
        if not torch.isfinite(loss_gen_all):
            # Stop training
            raise FloatingPointError(
                # Show the step
                f"Non-finite generator loss at step {global_step}: "
                # Show the mistakes
                f"gen={loss_gen.item()}, fm={loss_fm.item()}, mel={loss_mel.item()}, "
                # Show the rest
                f"dur={loss_dur.item()}, kl={loss_kl.item()}"
            )

        # Clear the model's old learning directions
        optim_g.zero_grad(set_to_none=True)
        # BACKWARD for the model: work out how each number caused the mistake
        scaler.scale(loss_gen_all).backward()
        # Return the directions to their normal size
        scaler.unscale_(optim_g)
        # Measure the size of the directions
        grad_norm_g = commons.clip_grad_value_(net_g.parameters(), None)
        # Update the model (this is the learning)
        scaler.step(optim_g)
        # Adjust the 16 bit helper
        scaler.update()

        # Only the first GPU writes
        if rank == 0:
            # Every few batches
            if global_step % hps.train.log_interval == 0:
                # Read the learning rate
                lr = optim_g.param_groups[0]["lr"]
                # Collect the mistakes
                losses = [loss_disc, loss_gen, loss_fm, loss_mel, loss_dur, loss_kl]
                # Write the epoch and how far we are
                logger.info("Train Epoch: {} [{:.0f}%]".format(
                    # Percent of the epoch done
                    epoch, 100.0 * batch_idx / len(train_loader)
                ))
                # Write the mistakes, batch counter and learning rate
                logger.info([value.item() for value in losses] + [global_step, lr])
                # Numbers for the graphs
                scalar_dict = {
                    # Total model mistake
                    "loss/g/total": loss_gen_all,
                    # Judges' mistake
                    "loss/d/total": loss_disc,
                    # Learning rate
                    "learning_rate": lr,
                    # Size of the judges' directions
                    "grad_norm_d": grad_norm_d,
                    # Size of the model's directions
                    "grad_norm_g": grad_norm_g,
                    # Feature matching
                    "loss/g/fm": loss_fm,
                    # Mel
                    "loss/g/mel": loss_mel,
                    # Duration
                    "loss/g/dur": loss_dur,
                    # Kullback-Leibler
                    "loss/g/kl": loss_kl,
                }
                # Adversarial mistake of each judge
                scalar_dict.update({f"loss/g/{i}": v for i, v in enumerate(losses_gen)})
                # Each judge on real audio
                scalar_dict.update({f"loss/d_r/{i}": v for i, v in enumerate(losses_disc_r)})
                # Each judge on made audio
                scalar_dict.update({f"loss/d_g/{i}": v for i, v in enumerate(losses_disc_g)})
                # Pictures for the graphs
                image_dict = {
                    # Real mel piece
                    "slice/mel_org": utils.plot_spectrogram_to_numpy(y_mel[0].detach().cpu().numpy()),
                    # Made mel piece
                    "slice/mel_gen": utils.plot_spectrogram_to_numpy(y_hat_mel[0].detach().cpu().numpy()),
                    # Whole real mel
                    "all/mel": utils.plot_spectrogram_to_numpy(mel[0].detach().cpu().numpy()),
                    # Alignment: which letter goes to which frame
                    "all/attn": utils.plot_alignment_to_numpy(attn[0, 0].detach().cpu().numpy()),
                }
                # Send them to TensorBoard
                utils.summarize(writer, global_step, images=image_dict, scalars=scalar_dict)
                # Also write one line to the training history file
                utils.append_jsonl_record(
                    # The file path
                    os.path.join(hps.model_dir, "train_history.jsonl"),
                    # What the line holds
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

            # Every eval_interval batches (not at the very start)
            if global_step > 0 and global_step % hps.train.eval_interval == 0:
                # Test the model
                evaluate(hps, net_g, eval_loader, writer_eval, use_speakers, rank, epoch=epoch, logger=logger)
                # How many saved files to keep
                keep_last = int(getattr(hps.train, "keep_last_checkpoints", 1))
                # Save the model in the middle of the epoch
                utils.save_checkpoint(
                    # With the current epoch, so it is repeated after a stop
                    net_g, optim_g, hps.train.learning_rate, epoch,
                    os.path.join(hps.model_dir, f"G_{global_step}.pth"),
                )
                # Save the judges
                utils.save_checkpoint(
                    net_d, optim_d, hps.train.learning_rate, epoch,
                    os.path.join(hps.model_dir, f"D_{global_step}.pth"),
                )
                # Delete older model files
                utils.prune_checkpoints(hps.model_dir, "G_*.pth", keep_last=keep_last)
                # Delete older judge files
                utils.prune_checkpoints(hps.model_dir, "D_*.pth", keep_last=keep_last)
        # Count this batch
        global_step += 1

    # On the first GPU
    if rank == 0:
        # Say the epoch is finished
        logger.info("====> Epoch: %s", epoch)


# Tests the model on the validation data (no learning)
def evaluate(hps, generator, eval_loader, writer_eval, use_speakers, rank, epoch=None, logger=None):
    # If there is no validation data
    if eval_loader is None or len(eval_loader) == 0:
        # Stop
        raise RuntimeError("Validation loader is empty; check data.validation_files.")
    # Put the model in test mode
    generator.eval()
    # Take the model out of its multi-GPU wrapper
    gen_module = generator.module if hasattr(generator, "module") else generator
    # Sum of mel mistakes
    total_mel = 0.0
    # Sum of Kullback-Leibler mistakes
    total_kl = 0.0
    # Sum of duration mistakes
    total_dur = 0.0
    # Number of batches
    n_batches = 0
    # Pictures to show
    image_dict = {}
    # Sounds to play
    audio_dict = {}

    # Try; training mode is restored at the end
    try:
        # Do not learn: saves memory
        with torch.no_grad():
            # Each validation batch
            for batch_idx, batch in enumerate(eval_loader):
                # Move it to the GPU
                x, x_lengths, spec, spec_lengths, y, y_lengths, speakers = _move_batch_to_device(
                    # The batch and the GPU number
                    batch, rank, use_speakers
                )
                # Model inputs
                model_inputs = (x, x_lengths, spec, spec_lengths)
                # With many speakers
                if speakers is not None:
                    # Add the speakers
                    model_inputs += (speakers,)
                # Run the model
                y_hat_seg, l_length, attn, ids_slice, x_mask, z_mask, latents = gen_module(*model_inputs)
                # Keep the hidden codes needed
                _, z_p, m_p, logs_p, _, logs_q = latents

                # Real mel spectrogram
                mel_full = spec_to_mel_torch(
                    # Sizes
                    spec, hps.data.filter_length, hps.data.n_mel_channels,
                    # More sizes
                    hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
                )
                # Cut the matching piece
                y_mel = commons.slice_segments(
                    # Start and length
                    mel_full, ids_slice, hps.train.segment_size // hps.data.hop_length
                )
                # Mel spectrogram of the made piece
                y_hat_mel_seg = mel_spectrogram_torch(
                    y_hat_seg.squeeze(1).float(), hps.data.filter_length,
                    hps.data.n_mel_channels, hps.data.sampling_rate,
                    hps.data.hop_length, hps.data.win_length,
                    hps.data.mel_fmin, hps.data.mel_fmax,
                )
                # Mel mistake of this batch
                b_mel = F.l1_loss(y_mel, y_hat_mel_seg).item() * hps.train.c_mel
                # Kullback-Leibler mistake
                b_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask).item() * hps.train.c_kl
                # Duration mistake
                b_dur = l_length.float().sum().item()
                # If any of them is broken
                if not (math.isfinite(b_mel) and math.isfinite(b_kl) and math.isfinite(b_dur)):
                    # Stop
                    raise FloatingPointError("Non-finite validation metric detected.")
                # Add to the sums
                total_mel += b_mel
                total_kl += b_kl
                total_dur += b_dur
                # Count the batch
                n_batches += 1

                # For the first batch only: also make real speech from text
                if batch_idx == 0:
                    # Take the first clip
                    x1, x_len1, y1, y_len1 = x[:1], x_lengths[:1], y[:1], y_lengths[:1]
                    # And its speaker
                    spk1 = speakers[:1] if speakers is not None else None
                    # With many speakers
                    if spk1 is not None:
                        # INFERENCE: make speech from text only
                        y_hat_inf, _, mask_inf, *_ = gen_module.infer(x1, x_len1, spk1, max_len=1000)
                    # With one speaker
                    else:
                        # The same without a speaker number
                        y_hat_inf, _, mask_inf, *_ = gen_module.infer(x1, x_len1, max_len=1000)
                    # Length of the made audio
                    y_hat_lengths = mask_inf.sum([1, 2]).long() * hps.data.hop_length
                    # Mel spectrogram of the made speech
                    y_hat_mel_inf = mel_spectrogram_torch(
                        y_hat_inf.squeeze(1).float(), hps.data.filter_length,
                        hps.data.n_mel_channels, hps.data.sampling_rate,
                        hps.data.hop_length, hps.data.win_length,
                        hps.data.mel_fmin, hps.data.mel_fmax,
                    )
                    # Picture of it
                    image_dict = {"gen/mel": utils.plot_spectrogram_to_numpy(y_hat_mel_inf[0].cpu().numpy())}
                    # Cut to its real length
                    gen_wav_tensor = y_hat_inf[0, :, :y_hat_lengths[0]]
                    # Keep it to play in TensorBoard
                    audio_dict = {"gen/audio": gen_wav_tensor}
                    # Also keep it as a NumPy list
                    sample_audio_np = gen_wav_tensor.squeeze(0).detach().cpu().float().numpy()
                    # Only at the very first step
                    if global_step == 0:
                        # Picture of the real sound
                        image_dict["gt/mel"] = utils.plot_spectrogram_to_numpy(mel_full[0].cpu().numpy())
                        # The real audio
                        audio_dict["gt/audio"] = y1[0, :, :y_len1[0]]
                        # The real audio as a NumPy list
                        gt_np = y1[0, :, :y_len1[0]].squeeze(0).detach().cpu().float().numpy()
                        # Folder for sound samples
                        val_samples_dir = os.path.join(hps.model_dir, "val_samples")
                        # Create it
                        os.makedirs(val_samples_dir, exist_ok=True)
                        # Name of the real reference file
                        gt_path = os.path.join(val_samples_dir, "gt_reference.wav")
                        # If it is not saved yet
                        if not os.path.exists(gt_path) and gt_np.size > 0:
                            # Save the real audio as 16 bit wav
                            wavfile.write(gt_path, hps.data.sampling_rate, np.clip(np.round(gt_np * 32767.0), -32768, 32767).astype(np.int16))

        # Details of the made sample
        sample_meta = {}
        # If a sample was made
        if epoch is not None and "sample_audio_np" in locals() and sample_audio_np.size > 0:
            # Folder for sound samples
            val_samples_dir = os.path.join(hps.model_dir, "val_samples")
            # Create it
            os.makedirs(val_samples_dir, exist_ok=True)
            # File name with the epoch number
            sample_wav_path = os.path.join(val_samples_dir, f"epoch_{int(epoch):04d}.wav")
            # The loudest point
            peak = float(np.max(np.abs(sample_audio_np)))
            # Make it quieter if it is too loud
            scaled = sample_audio_np * (0.99 / peak) if peak > 0.99 else sample_audio_np
            # Save the made speech as wav
            wavfile.write(sample_wav_path, hps.data.sampling_rate, np.clip(np.round(scaled * 32767.0), -32768, 32767).astype(np.int16))
            # Remember its details
            sample_meta = {
                # The file
                "sample_wav": sample_wav_path,
                # Its length in seconds
                "sample_duration_s": round(float(sample_audio_np.size) / float(hps.data.sampling_rate), 3),
                # Its loudness
                "sample_rms": round(float(np.sqrt(np.mean(sample_audio_np ** 2))), 4),
            }

        # The average mistakes
        metrics = {
            # Average mel
            "val/loss_mel": total_mel / max(1, n_batches),
            # Average Kullback-Leibler
            "val/loss_kl": total_kl / max(1, n_batches),
            # Average duration
            "val/loss_dur": total_dur / max(1, n_batches),
        }
        # The total
        metrics["val/loss_total"] = metrics["val/loss_mel"] + metrics["val/loss_kl"] + metrics["val/loss_dur"]

        # If there is a graph writer
        if writer_eval is not None:
            # Send results to TensorBoard
            utils.summarize(
                writer=writer_eval,
                global_step=global_step,
                scalars=metrics,
                images=image_dict,
                audios=audio_dict,
                audio_sampling_rate=hps.data.sampling_rate,
            )
        # Write one line to the validation history file
        utils.append_jsonl_record(
            # The file path
            os.path.join(hps.model_dir, "val_history.jsonl"),
            # The content
            {"epoch": epoch, "global_step": global_step, **metrics, **sample_meta},
        )
        # If there is a logger
        if logger is not None:
            # Write the result to the log
            logger.info(
                "Validation (epoch=%s, step=%d): mel=%.4f, kl=%.4f, dur=%.4f, total=%.4f",
                epoch, global_step, metrics["val/loss_mel"], metrics["val/loss_kl"],
                metrics["val/loss_dur"], metrics["val/loss_total"],
            )
        # Give back the numbers
        return metrics
    # At the end, whatever happened
    finally:
        # Go back to training mode
        generator.train()


# If this file is run directly
if __name__ == "__main__":
    # Start
    main()
