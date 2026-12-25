# Phase 2: VITS Training, Validation, and Evaluation Research Summary

## 1. VITS Architecture & Training Procedure (Kim et al., 2021)
VITS (*Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech*, ICML 2021) combines:
- **Posterior Encoder** (`PosteriorEncoder`): WaveNet residual blocks mapping linear spectrogram $x_{\text{lin}}$ (`filter_length // 2 + 1 = 513` channels) to latent $z \sim q_\phi(z|x_{\text{lin}})$.
- **Prior Encoder & Normalizing Flow** (`TextEncoder` + `ResidualCouplingBlock`): Relative-position Transformer text encoder + affine coupling flow $f_\theta$ mapping $z \to z_p$ for expressive prior matching.
- **Monotonic Alignment Search (MAS)** (`monotonic_align`): Dynamic programming finding the most probable monotonic alignment $A^*$ between text and latent frames without external aligners.
- **Stochastic Duration Predictor** (`StochasticDurationPredictor`): Flow-based duration model trained via variational dequantization + log-likelihood.
- **HiFi-GAN Generator & Discriminators** (`Generator`, `DiscriminatorP` [MPD], `DiscriminatorS` [MSD]): Multi-period and multi-scale adversarial waveform synthesis trained with least-squares GAN loss + L1 feature-matching loss + L1 mel-spectrogram reconstruction loss (`c_mel = 45`).

## 2. Monitoring Training Stability & Preventing Collapse
- **Generator & Discriminator Losses (`loss_gen`, `loss_disc`)**: Adversarial losses oscillate around an equilibrium (`loss_disc` ~ 1.5–3.0, `loss_gen` ~ 1.5–3.5). **A decreasing generator loss alone does NOT mean better speech**, because the discriminator may simply be overpowered.
- **Mel Reconstruction Loss (`loss_mel`)**: Primary indicator of spectral accuracy and prosodic/phonetic alignment. Should steadily decrease on both train and validation sets.
- **KL Divergence Loss (`loss_kl`)**: Measures alignment between posterior $q_\phi(z|x)$ and flow-transformed prior $p_\theta(z|c, A)$. Collapse to ~0 or explosion (`> 10` or `NaN`) indicates posterior collapse or flow instability.
- **Duration Loss (`loss_dur`)**: Monitors alignment/rhythm learning.
- **Gradient Norms & NaN Guards**: Checking `torch.isfinite` on every loss before `.backward()` prevents silent weight corruption.

## 3. Proper Validation & Best-Checkpoint Selection
- Run `net_g.eval()` with `torch.no_grad()` over the **entire validation loader** (not a single batch), computing:
  - `val/loss_mel`: L1 mel-spectrogram loss on teacher-forced/posterior-decoded validation segments (or full-utterance inference mel DTW/L1). Using posterior-decoded `net_g(...)` with `torch.no_grad()` gives an exact, comparable `val/loss_mel` and `val/loss_kl` across epochs!
  - Fixed-sentence synthesis (`val/audio`) saved at regular intervals to audibly inspect pronunciation, prosody, and artifacts.
- **Best Checkpoint Selection**: Save `G_best.pth` / `D_best.pth` **only when `val/loss_mel` improves** (never overwrite best with a worse checkpoint), while keeping `G_latest.pth` / `D_latest.pth` (or latest `G_<step>.pth`) for interruption recovery.
- **Overfitting vs. Underfitting**: If `train/loss_mel` keeps dropping while `val/loss_mel` plateaus or rises, the model is overfitting; if both remain high after sufficient epochs, check learning rate, text alignment, or data quality.

## 4. Independent Final Testing & Speech Evaluation Metrics
- **Untouched Test Set (`amharic_test.txt`, 5%)**: Never used during training or checkpoint selection.
- **Objective Metrics**:
  - **Test Mel L1 & KL Loss**: Quantitative reconstruction fidelity on unseen speakers/utterances.
  - **Waveform Health**: Duration, RMS energy, zero-crossing/silence ratio, and clipping check.
  - **CER / WER (Character/Word Error Rate)**: Requires an external Amharic ASR model (e.g., Whisper/Wav2Vec2 fine-tuned on Amharic) to transcribe synthesized test audio and compare against ground-truth Ethiopic transcripts. Reported only when an ASR model is actually executed.
- **Subjective Evaluation (MOS)**: Mean Opinion Score (naturalness & intelligibility, 1–5 scale) **requires human native-Amharic listeners** (or a validated neural MOS predictor). We never fabricate MOS numbers without real listener evaluations.

## 5. References
1. Kim, J., Kong, J., & Son, J. (2021). *Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech*. ICML 2021. https://arxiv.org/abs/2106.06103
2. Kong, J., Kim, J., & Bae, J. (2020). *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis*. NeurIPS 2020. https://arxiv.org/abs/2010.05646
3. Official VITS Repository: https://github.com/jaywalnut310/vits
