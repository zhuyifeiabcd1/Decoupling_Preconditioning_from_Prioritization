# Decoupling Preconditioning from Prioritization: Covariance-Aligned Flow Matching for Representation Autoencoders

**AAAI-27 (Main Track)**

Yifei Zhu<sup>1,3\*</sup>, Mingyi Shi<sup>2</sup>, Yangyang Cai<sup>1</sup>, Miao Cheng<sup>1</sup>, Jun Dong<sup>4</sup>, Dafei Qin<sup>3</sup>, Taku Komura<sup>2\*</sup>, Yoshifumi Kitamura<sup>1\*</sup>

<sup>1</sup>Tohoku University, Japan &nbsp;|&nbsp; <sup>2</sup>University of Hong Kong, Hong Kong &nbsp;|&nbsp; <sup>3</sup>Tencent Games Motus &nbsp;|&nbsp; <sup>4</sup>Tsinghua University, China &nbsp; (\*Corresponding authors)

> **Pretrained Checkpoints & Latent Statistics (Hugging Face):** **[`HAJIMIMANBO1/CovAlign-RAE`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE)**

---

## Overview

Linear shaping transforms applied to anisotropic Representation Autoencoder (RAE) latents perform two distinct roles at once: **preconditioning** (the input coordinate system and noise interface seen by the network) and **prioritization** (the error metric determining which feature directions receive finite model capacity).

Every constant positive-definite metric preserves the population-optimal flow velocity field, while finite-capacity models allocate progress according to feature priority $p_i = k_i q_i c_i$ (learnability $\times$ decoder-expressed value $\times$ remaining error). On frozen DINOv2-B RAE latents, decoder-band probes show that decoded image quality concentrates almost entirely in the covariance head (head 25% rFID `7.7` vs. tail 25% `186.9`). Using the latent covariance itself as a zero-parameter spectral loss metric—**Covariance-Aligned Flow Matching (CovAlign)**—leaves the tokenizer, architecture, forward process, and sampler unchanged while halving ImageNet $256{\times}256$ DiT-B FID-50k (**42.53 → 20.22** unguided; **17.15 → 9.73** under per-model CFG tuning) and reaching the 400k equal-MSE quality within the first 100k steps.

---

## Pretrained Checkpoints

All 38 DiT-B checkpoints from the paper and technical appendices are hosted at **[`HAJIMIMANBO1/CovAlign-RAE`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE)**.

- **Checkpoint format**: Every `.pt` file is the full original training checkpoint (~2.10 GB) containing `model`, `ema`, AdamW `opt`, `step`, and `config`. All metrics reported in the paper use `ema` weights with 50-step Euler sampling (`shift_alpha = 3.0`).
- **Multi-milestone runs**: For runs evaluated at multiple intermediate horizons where only the endpoint checkpoint was archived, the table below lists both the **archived checkpoint step & metric** and the **intermediate milestone metrics** reported in the paper.

### 1. Main Convergence (400k, fp32) & Matched-Budget (bf16) Models

| Checkpoint (Hugging Face) | Description | Latent / Prec. / Step | Config | Paper Ref | Logged Metrics (Endpoint & Paper Milestones) | Logs & Eval JSON |
|---|---|---|---|---|---|---|
| [`dit_b_dinov2_equal_fp32_400k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/main_400k_fp32/dit_b_dinov2_equal_fp32_400k.pt) | Equal MSE baseline (400k fp32 cosine, lr `2e-4→2e-5`) | DINOv2 / fp32 / 400k | `configs/c1_diag_conv.yaml` | Table 2, 3; Fig. 3, 4 | **@400k**: FID-10k `45.95` (CFG 1.5 `27.96`); FID-50k TF `42.53` / CFG 1.5 `24.83` / best CFG 3.5 `17.15`; clean FID-50k `42.63 ± 0.31`, KID `32.88×10⁻³`. Milestones (10k): @100k `51.90`, @200k `47.88`, @300k `46.32` | [`metrics.jsonl`](results/runs/c1_diag_conv/metrics.jsonl), [`std_fid.json`](results/analysis/std_fid.json), [`kid_bootstrap.json`](results/analysis/kid_bootstrap.json), [`baseline_cfg_sweep.json`](results/analysis/baseline_cfg_sweep.json), [`eval50k.json`](results/analysis/eval50k.json), [`actual_error_repair_400k.json`](results/extended/actual_error_repair_400k.json) |
| [`dit_b_dinov2_covalign_fp32_400k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/main_400k_fp32/dit_b_dinov2_covalign_fp32_400k.pt) | **CovAlign ($\gamma=1$)** main model (400k fp32 cosine, lr `2e-4→2e-5`) | DINOv2 / fp32 / 400k | `configs/c2_fixg1_conv.yaml` | Table 2, 3; Fig. 3, 4 | **@400k**: FID-10k `23.31` (CFG 1.5 `13.72`); FID-50k TF `20.22` (raw `20.215`) / CFG 1.5 `10.64` / best CFG 2.0 `9.73`; clean FID-50k `20.47 ± 0.22`, KID `13.11×10⁻³` (CFG 2.0 `9.86 ± 0.13`, KID `2.74×10⁻³`). Milestones (10k): @100k `26.67`, @200k `23.81`, @300k `23.34` | [`metrics.jsonl`](results/runs/c2_fixg1_conv/metrics.jsonl), [`std_fid.json`](results/analysis/std_fid.json), [`kid_bootstrap.json`](results/analysis/kid_bootstrap.json), [`eval50k.json`](results/analysis/eval50k.json), [`actual_error_repair_400k.json`](results/extended/actual_error_repair_400k.json) |
| [`dit_b_dinov2_equal_bf16_60k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/main_bf16/dit_b_dinov2_equal_bf16_60k.pt) | Equal MSE baseline (bf16 const lr `1e-4`, 60k endpoint) | DINOv2 / bf16 / 60k | `configs/r004_diag_ext60k.yaml` | Table 2, 4; Fig. 2, 5 | **@60k**: FID-10k `71.13` (CFG 1.5 `52.46`), IS `21.9`, Prec `0.511`, Rec `0.09`. Milestones (10k): @25k `208.5`, @30k `147.7`, @50k `76.8` | [`metrics.jsonl`](results/runs/r004_shift3_diag/metrics.jsonl), [`full_suite.json`](results/analysis/full_suite.json), [`logit_growth.json`](results/analysis/logit_growth.json), [`attn_entropy.json`](results/analysis/attn_entropy.json) |
| [`dit_b_dinov2_covalign_bf16_110k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/main_bf16/dit_b_dinov2_covalign_bf16_110k.pt) | **CovAlign ($\gamma=1$)** (bf16 const lr `1e-4`, 110k endpoint) | DINOv2 / bf16 / 110k | `configs/g5_ext110k.yaml` | Table 2, 4; Fig. 5 | **@110k**: FID-10k `29.92`. Milestones (10k): @25k `116.9`, @50k `46.7`, @60k `40.98` (CFG 1.5 `28.79`; IS `37.5`, Prec `0.637`, Rec `0.20`), @75k `35.90`, @100k `31.1` | [`metrics.jsonl`](results/runs/g5_fixedgamma/metrics.jsonl), [`full_suite.json`](results/analysis/full_suite.json), [`std_fid.json`](results/analysis/std_fid.json), [`eval50k.json`](results/analysis/eval50k.json), [`attn_entropy.json`](results/analysis/attn_entropy.json) |
| [`dit_b_dinov2_covalign_bf16_60k_seed1.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/main_bf16/dit_b_dinov2_covalign_bf16_60k_seed1.pt) | CovAlign ($\gamma=1$) independent seed 1 replicate | DINOv2 / bf16 / 60k | `configs/s1_fixg1.yaml` | Table 2 caption | **@60k**: FID-10k `39.77` | [`metrics.jsonl`](results/runs/s1_fixg1/metrics.jsonl) |

### 2. Coordinate–Metric $2{\times}2$ Factorial (Fig. 2)

| Checkpoint (Hugging Face) | Description | Latent / Prec. / Step | Config | Paper Ref | Logged Metrics (FID-10k, no CFG) | Logs & Eval JSON |
|---|---|---|---|---|---|---|
| [`dit_b_dinov2_coord_std_metric_zca_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_std_metric_zca_bf16_30k.pt) | `(Std coords, ZCA metric)` reverse-swap arm | DINOv2 / bf16 / 30k | `configs/p2_revswap.yaml` | Fig. 2 (left) | **@30k**: `248.5` (`248.47`); paired with `dit_b_dinov2_equal_bf16_60k.pt` @30k (`147.7`) | [`metrics.jsonl`](results/runs/p2_revswap/metrics.jsonl) |
| [`dit_b_dinov2_coord_zca_metric_std_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_zca_metric_std_bf16_30k.pt) | `(ZCA coords, Std metric)` metric-restored swap (recovers 93% of gap) | DINOv2 / bf16 / 30k | `configs/g2_unify.yaml` | Fig. 2 (left) | **@30k**: `150.8` (`150.82`) | [`metrics.jsonl`](results/runs/g2_unify/metrics.jsonl), [`g2_band_profile.json`](results/analysis/g2_band_profile.json), [`logit_growth.json`](results/analysis/logit_growth.json), [`attn_entropy.json`](results/analysis/attn_entropy.json) |
| [`dit_b_dinov2_coord_zca_metric_zca_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_zca_metric_zca_bf16_30k.pt) | `(ZCA coords, ZCA metric)` full ZCA whitening | DINOv2 / bf16 / 30k | `configs/r004_shift3_zca.yaml` | Fig. 2 (left) | **@30k**: `195.6` (`195.57`) | [`metrics.jsonl`](results/runs/r004_shift3_zca/metrics.jsonl), [`g2_band_profile.json`](results/analysis/g2_band_profile.json), [`logit_growth.json`](results/analysis/logit_growth.json), [`attn_entropy.json`](results/analysis/attn_entropy.json) |
| [`dit_b_dinov2_coord_std_metric_std_fp32_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_std_metric_std_fp32_100k.pt) | `(Std coords, Std metric)` 100k fp32 cosine cell | DINOv2 / fp32 / 100k | `configs/d1_dd.yaml` | Fig. 2 (right) | **@100k**: `52.7` (`52.69`) | [`metrics.jsonl`](results/runs/d1_dd/metrics.jsonl) |
| [`dit_b_dinov2_coord_std_metric_zca_fp32_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_std_metric_zca_fp32_100k.pt) | `(Std coords, ZCA metric)` 100k fp32 cosine cell | DINOv2 / fp32 / 100k | `configs/d1_dz.yaml` | Fig. 2 (right) | **@100k**: `165.4` (`165.39`) | [`metrics.jsonl`](results/runs/d1_dz/metrics.jsonl) |
| [`dit_b_dinov2_coord_zca_metric_std_fp32_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_zca_metric_std_fp32_100k.pt) | `(ZCA coords, Std metric)` 100k fp32 cosine cell | DINOv2 / fp32 / 100k | `configs/d1_zd.yaml` | Fig. 2 (right) | **@100k**: `41.6` (`41.59`) | [`metrics.jsonl`](results/runs/d1_zd/metrics.jsonl) |
| [`dit_b_dinov2_coord_zca_metric_zca_fp32_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/factorial_2x2/dit_b_dinov2_coord_zca_metric_zca_fp32_100k.pt) | `(ZCA coords, ZCA metric)` 100k fp32 cosine cell | DINOv2 / fp32 / 100k | `configs/d1_zz.yaml` | Fig. 2 (right) | **@100k**: `65.8` (`65.78`) | [`metrics.jsonl`](results/runs/d1_zz/metrics.jsonl) |

### 3. Mechanism Tests, Annealed Control & Dose Sweep (Sec. 4, Sec. 5.2, Fig. 5)

| Checkpoint (Hugging Face) | Description | Latent / Prec. / Step | Config | Paper Ref | Logged Metrics (FID-10k, no CFG) | Logs & Eval JSON |
|---|---|---|---|---|---|---|
| [`dit_b_dinov2_sharpen_coord_pow25_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/mechanism_and_ablations/dit_b_dinov2_sharpen_coord_pow25_bf16_30k.pt) | Converse swap: $\Sigma^{1/4}$ applied via coordinates | DINOv2 / bf16 / 30k | `configs/g3_sharpen.yaml` | Sec. 4 | **@30k**: `183.8` (`183.82`) | [`metrics.jsonl`](results/runs/g3_sharpen/metrics.jsonl), [`logit_growth.json`](results/analysis/logit_growth.json) |
| [`dit_b_dinov2_sharpen_loss_pow25_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/mechanism_and_ablations/dit_b_dinov2_sharpen_loss_pow25_bf16_30k.pt) | Converse swap: identical raw-space $\Sigma^{1/4}$ objective applied via loss metric | DINOv2 / bf16 / 30k | `configs/x4_pow50_equiv.yaml` | Sec. 4 | **@30k**: `118.9` (`118.94`) | [`metrics.jsonl`](results/runs/x4_pow50_equiv/metrics.jsonl) |
| [`dit_b_dinov2_anneal_bf16_100k_best.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/mechanism_and_ablations/dit_b_dinov2_anneal_bf16_100k_best.pt) | Annealed control ($\gamma: 1 \to 0$, best checkpoint at 100k) | DINOv2 / bf16 / 100k | `configs/g4_anneal_ext110k.yaml` | Sec. 5.2 | **@100k**: `50.47` (milestones: @25k `115.1`, @75k `52.18`) | [`metrics.jsonl`](results/runs/g4_anneal/metrics.jsonl), [`logit_growth.json`](results/analysis/logit_growth.json) |
| [`dit_b_dinov2_anneal_bf16_110k_last.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/mechanism_and_ablations/dit_b_dinov2_anneal_bf16_110k_last.pt) | Annealed control ($\gamma: 1 \to 0$, endpoint checkpoint at 110k) | DINOv2 / bf16 / 110k | `configs/g4_anneal_ext110k.yaml` | Sec. 5.2 | **@110k**: `50.96` (plateaus near `50.5` over 75–110k) | [`metrics.jsonl`](results/runs/g4_anneal/metrics.jsonl), [`logit_growth.json`](results/analysis/logit_growth.json) |
| [`dit_b_dinov2_randbasis_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/mechanism_and_ablations/dit_b_dinov2_randbasis_bf16_30k.pt) | Random-basis control (same $\gamma=1$ spectrum rotated into random orthogonal basis) | DINOv2 / bf16 / 30k | `configs/x5_randbasis.yaml` | Fig. 5b | **@30k**: `144.2` (`144.20`); milestone @25k `215.7` | [`metrics.jsonl`](results/runs/x5_randbasis/metrics.jsonl) |
| [`dit_b_dinov2_gamma_neg1.00_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/dose_sweep/dit_b_dinov2_gamma_neg1.00_bf16_30k.pt) | Dose sweep: $\gamma = -1.00$ | DINOv2 / bf16 / 30k | `configs/p2_gn1.yaml` | Fig. 5a | **@30k**: `252.0` (`252.04`) | [`metrics.jsonl`](results/runs/p2_gn1/metrics.jsonl) |
| [`dit_b_dinov2_gamma_neg0.75_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/dose_sweep/dit_b_dinov2_gamma_neg0.75_bf16_30k.pt) | Dose sweep: $\gamma = -0.75$ | DINOv2 / bf16 / 30k | `configs/p2_gn075.yaml` | Fig. 5a | **@30k**: `222.6` (`222.55`) | [`metrics.jsonl`](results/runs/p2_gn075/metrics.jsonl) |
| [`dit_b_dinov2_gamma_neg0.50_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/dose_sweep/dit_b_dinov2_gamma_neg0.50_bf16_30k.pt) | Dose sweep: $\gamma = -0.50$ | DINOv2 / bf16 / 30k | `configs/p2_gn05.yaml` | Fig. 5a | **@30k**: `214.8` (`214.75`) | [`metrics.jsonl`](results/runs/p2_gn05/metrics.jsonl) |
| [`dit_b_dinov2_gamma_neg0.25_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/dose_sweep/dit_b_dinov2_gamma_neg0.25_bf16_30k.pt) | Dose sweep: $\gamma = -0.25$ | DINOv2 / bf16 / 30k | `configs/p2_gn025.yaml` | Fig. 5a | **@30k**: `201.8` (`201.75`) | [`metrics.jsonl`](results/runs/p2_gn025/metrics.jsonl) |
| [`dit_b_dinov2_gamma_pos0.50_bf16_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/dose_sweep/dit_b_dinov2_gamma_pos0.50_bf16_100k.pt) | Dose sweep: $\gamma = +0.50$ (100k endpoint) | DINOv2 / bf16 / 100k | `configs/x1_ext100k.yaml` | Fig. 5a | **@100k**: `33.6` (`33.56`); milestones: @25k `146.1`, @30k `103.1` | [`metrics.jsonl`](results/runs/x1_gamma05/metrics.jsonl) |
| [`dit_b_dinov2_gamma_pos1.50_bf16_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/dose_sweep/dit_b_dinov2_gamma_pos1.50_bf16_100k.pt) | Dose sweep: $\gamma = +1.50$ (100k endpoint) | DINOv2 / bf16 / 100k | `configs/x2_ext100k.yaml` | Fig. 5a | **@100k**: `30.6` (`30.58`); milestones: @25k `117.3`, @30k `77.8` | [`metrics.jsonl`](results/runs/x2_gamma15/metrics.jsonl) |

### 4. Robustness & Cross-Encoder Controls: LR Grid, Time Weighting, SD-VAE, MAE-B (Table 4 & Sec. 5.3)

| Checkpoint (Hugging Face) | Description | Latent / Prec. / Step | Config | Paper Ref | Logged Metrics | Logs & Eval JSON |
|---|---|---|---|---|---|---|
| [`dit_b_dinov2_equal_lr5e5_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_equal_lr5e5_bf16_30k.pt) | Learning-rate grid: Equal MSE, lr `5e-5` | DINOv2 / bf16 / 30k | `configs/l1_lr5e5_diag.yaml` | Table 4 | **@30k**: FID-10k `160.9` (`160.91`) | [`metrics.jsonl`](results/runs/l1_diag_lr5e5/metrics.jsonl) |
| [`dit_b_dinov2_equal_lr2e4_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_equal_lr2e4_bf16_30k.pt) | Learning-rate grid: Equal MSE, lr `2e-4` | DINOv2 / bf16 / 30k | `configs/l2_lr2e4_diag.yaml` | Table 4 | **@30k**: FID-10k `137.1` (`137.12`) | [`metrics.jsonl`](results/runs/l2_diag_lr2e4/metrics.jsonl) |
| [`dit_b_dinov2_covalign_lr5e5_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_covalign_lr5e5_bf16_30k.pt) | Learning-rate grid: CovAlign, lr `5e-5` | DINOv2 / bf16 / 30k | `configs/l3_lr5e5_g1.yaml` | Table 4 | **@30k**: FID-10k `123.0` (`122.98`) | [`metrics.jsonl`](results/runs/l3_g1_lr5e5/metrics.jsonl) |
| [`dit_b_dinov2_covalign_lr2e4_bf16_30k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_covalign_lr2e4_bf16_30k.pt) | Learning-rate grid: CovAlign, lr `2e-4` | DINOv2 / bf16 / 30k | `configs/l4_lr2e4_g1.yaml` | Table 4 | **@30k**: FID-10k `70.0` (`70.02`) | [`metrics.jsonl`](results/runs/l4_g1_lr2e4/metrics.jsonl) |
| [`dit_b_dinov2_equal_lognorm_bf16_50k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_equal_lognorm_bf16_50k.pt) | Lognormal $t$ sampling: Equal MSE | DINOv2 / bf16 / 50k | `configs/g6_lognorm.yaml` | Table 4 | **@50k**: FID-10k `98.4` (`98.41`) | [`metrics.jsonl`](results/runs/g6_lognorm/metrics.jsonl), [`logit_growth.json`](results/analysis/logit_growth.json) |
| [`dit_b_dinov2_covalign_lognorm_bf16_60k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_covalign_lognorm_bf16_60k.pt) | Lognormal $t$ sampling: CovAlign (60k endpoint) | DINOv2 / bf16 / 60k | `configs/g7_lognorm_fixg1.yaml` | Table 4 | **@60k**: FID-10k `71.41`; milestone **@50k**: `78.6` (`78.61`) | [`metrics.jsonl`](results/runs/g7_lognorm_fixg1/metrics.jsonl) |
| [`dit_b_sdvae_equal_bf16_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_sdvae_equal_bf16_100k.pt) | SD-VAE crossover control: Equal MSE (100k endpoint) | SD-VAE / bf16 / 100k | `configs/r010_vae.yaml` | Table 4 | **@100k**: FID-10k `69.54`; milestone **@50k**: `103.6` (`103.65`, CFG 1.5 `80.7`) | [`metrics.jsonl`](results/runs/r010_vae/metrics.jsonl), [`probe_sdvae.json`](results/extended/probe_sdvae.json) |
| [`dit_b_sdvae_covalign_bf16_50k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_sdvae_covalign_bf16_50k.pt) | SD-VAE crossover control: CovAlign (predicted reversal) | SD-VAE / bf16 / 50k | `configs/p2_vae_g1.yaml` | Table 4 | **@50k**: FID-10k `122.7` (`122.71`, CFG 1.5 `101.2`) | [`metrics.jsonl`](results/runs/p2_vae_g1/metrics.jsonl), [`probe_sdvae.json`](results/extended/probe_sdvae.json) |
| [`dit_b_dinov2_equal_minsnr5_fp32_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_equal_minsnr5_fp32_100k.pt) | Min-SNR-5 time weighting + Equal MSE (fp32 cosine, 100k) | DINOv2 / fp32 / 100k | `configs/rebuttal_b_eq_minsnr5_fp32.yaml` | Sec. 5.3 | **@100k**: clean FID-50k `93.25` (raw `93.245 ± 0.21`), TF FID `92.70`, KID `88.83×10⁻³` | [`fid50k_minsnr5_equal_100k.json`](results/extended/fid50k_minsnr5_equal_100k.json) |
| [`dit_b_dinov2_covalign_minsnr5_fp32_100k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_dinov2_covalign_minsnr5_fp32_100k.pt) | Min-SNR-5 time weighting + **CovAlign** (fp32 cosine, 100k) | DINOv2 / fp32 / 100k | `configs/rebuttal_b_cov_minsnr5_fp32.yaml` | Sec. 5.3 | **@100k**: clean FID-50k `64.70 ± 0.18`, TF FID `64.12`, KID `62.14×10⁻³` | [`fid50k_minsnr5_covalign_100k.json`](results/extended/fid50k_minsnr5_covalign_100k.json) |
| [`dit_b_maeb_equal_fp32_50k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_maeb_equal_fp32_50k.pt) | Second frozen RAE (MAE-B): Equal MSE (fp32, 50k) | MAE-B / fp32 / 50k | `configs/rebuttal_e5_mae_b_equal_fp32.yaml` | Sec. 5.3 | **@50k**: clean FID-50k `82.63 ± 0.20`, TF FID `81.22`, KID `74.92×10⁻³` | [`fid50k_maeb_equal_50k.json`](results/extended/fid50k_maeb_equal_50k.json), [`probe_mae_b.json`](results/extended/probe_mae_b.json) |
| [`dit_b_maeb_covalign_fp32_50k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/controls_lr_time_vae_mae/dit_b_maeb_covalign_fp32_50k.pt) | Second frozen RAE (MAE-B): **CovAlign** (fp32, 50k) | MAE-B / fp32 / 50k | `configs/rebuttal_e5_mae_b_covalign_fp32.yaml` | Sec. 5.3 | **@50k**: clean FID-50k `59.31 ± 0.18`, TF FID `58.13`, KID `51.67×10⁻³` | [`fid50k_maeb_covalign_50k.json`](results/extended/fid50k_maeb_covalign_50k.json), [`probe_mae_b.json`](results/extended/probe_mae_b.json) |

### 5. Technical Appendix: Additional Seed & Stability Intervention Checkpoints (Table A1 & Appendix E)

| Checkpoint (Hugging Face) | Description | Latent / Prec. / Step | Config | Paper Ref | Logged Metrics | Logs & Eval JSON |
|---|---|---|---|---|---|---|
| [`dit_b_dinov2_equal_bf16_60k_seed1.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/appendix_stability_and_seeds/dit_b_dinov2_equal_bf16_60k_seed1.pt) | Equal MSE independent seed 1 replicate (bf16 const lr `1e-4`; diverges at `57.0k` under bf16) | DINOv2 / bf16 / 60k | `configs/s1_diag.yaml` | Table A1; App. E | **@60k**: FID-10k `75.31` (CFG 1.5 `56.72`) | [`metrics.jsonl`](results/runs/s1_diag/metrics.jsonl) |
| [`dit_b_dinov2_loss_switch_from50k_bf16_60k_probe.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/appendix_stability_and_seeds/dit_b_dinov2_loss_switch_from50k_bf16_60k_probe.pt) | Same-state loss switch from 50k Equal MSE → CovAlign (60k logit-probe checkpoint) | DINOv2 / bf16 / 60k | `configs/x3_rescue_g1.yaml` | Table A1; App. E | **@60k**: max attention logit damped to `86.5` (vs. `229.0` under Equal MSE) | [`rescue_logits.json`](results/analysis/rescue_logits.json) |
| [`dit_b_dinov2_loss_switch_from50k_bf16_66k.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/checkpoints/appendix_stability_and_seeds/dit_b_dinov2_loss_switch_from50k_bf16_66k.pt) | Same-state loss switch from 50k Equal MSE → CovAlign (survives 63.4–63.7k failure window) | DINOv2 / bf16 / 66k | `configs/x3_rescue_g1.yaml` | Table A1; App. E | **@66k**: FID-10k `58.6` (`58.64`, CFG 1.5 `41.13`) | [`metrics.jsonl`](results/runs/x3_rescue_g1/metrics.jsonl), [`rescue_logits.json`](results/analysis/rescue_logits.json) |

### 6. Latent Statistics, Whiteners & Frozen Decoders

| File (Hugging Face) | Description |
|---|---|
| [`stats/dinov2/moments.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/dinov2/moments.pt) | DINOv2-B RAE latent mean $\mu$ and covariance $\Sigma$ ($768{\times}768$) |
| [`stats/dinov2/whitener_diag.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/dinov2/whitener_diag.pt) | Diagonal standardization transform (used by Equal MSE & CovAlign runs) |
| [`stats/dinov2/whitener_zca.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/dinov2/whitener_zca.pt) | Full ZCA whitening transform $\Sigma^{-1/2}$ |
| [`stats/dinov2/whitener_zca_pow-50.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/dinov2/whitener_zca_pow-50.pt) | Spectrum-sharpening transform $\Sigma^{1/4}$ (converse-swap experiments) |
| [`stats/dinov2/decoder_config.json`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/dinov2/decoder_config.json) | Archived diffusers `AutoencoderRAE` config used with `RAE-dinov2-wReg-base-ViTXL-n08` |
| [`stats/sdvae/moments_sdvae.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/sdvae/moments_sdvae.pt) | SD-VAE $2{\times}2$-patchified latent mean and covariance ($16{\times}16$) |
| [`stats/sdvae/whitener_sdvae_diag.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/sdvae/whitener_sdvae_diag.pt) | SD-VAE diagonal standardization transform |
| [`stats/mae/moments.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/mae/moments.pt) | MAE-B RAE latent mean and covariance ($768{\times}768$) |
| [`stats/mae/whitener_diag.pt`](https://huggingface.co/HAJIMIMANBO1/CovAlign-RAE/blob/main/stats/mae/whitener_diag.pt) | MAE-B RAE diagonal standardization transform |

Third-party frozen autoencoders are downloaded directly from upstream Hugging Face repositories (not redistributed here):
- DINOv2-B RAE: `nyu-visionx/RAE-dinov2-wReg-base-ViTXL-n08`
- MAE-B RAE: `nyu-visionx/RAE-mae-base-p16-ViTXL-n08`
- SD-VAE: `stabilityai/sd-vae-ft-ema`

---

## Quick Start

### 1. Environment

```bash
pip install -r requirements.txt
export ZCA_RAE_DATA=/path/to/data   # defaults to ./data
```

### 2. Download Checkpoints & Latent Statistics

Download individual checkpoints or the entire repository from Hugging Face:

```bash
# Download stats and the two main 400k checkpoints
hf download HAJIMIMANBO1/CovAlign-RAE \
  --include "stats/*" \
  --include "checkpoints/main_400k_fp32/*" \
  --local-dir "$ZCA_RAE_DATA/hf_covalign"
```

Place `stats/dinov2/*` and `stats/sdvae/*` into `$ZCA_RAE_DATA/stats/` (and `stats/mae/*` into `$ZCA_RAE_DATA/stats_mae/` for MAE-B runs).

### 3. Prepare Data & Frozen Decoders (for Training / Full Probes)

```bash
python scripts/s00_setup_decoder.py
python scripts/s01_prepare_data.py        # prepares ImageNet-256 center-cropped splits
python scripts/s02_compute_stats.py       # optional if using released stats/*.pt
```

### 4. Sample & Evaluate a Pretrained Checkpoint

```bash
# Generate 50k class-balanced samples (Euler 50 steps, shift 3.0, EMA weights)
python scripts/s04_sample.py \
  --config configs/c2_fixg1_conv.yaml \
  --ckpt "$ZCA_RAE_DATA/hf_covalign/checkpoints/main_400k_fp32/dit_b_dinov2_covalign_fp32_400k.pt" \
  --out "$ZCA_RAE_DATA/samples/covalign_400k_cfg2.0" \
  --n 50000 --cfg 2.0 --seed 0 --batch-size 128

# Compute FID-50k (legacy_tensorflow & clean) and bootstrap KID
python scripts/s12_std_fid.py
python scripts/s14_kid_bootstrap.py
```

### 5. Training

```bash
# Main 400k fp32 CovAlign (or configs/c1_diag_conv.yaml for Equal MSE)
python scripts/s03_train.py --config configs/c2_fixg1_conv.yaml

# Extended fp32/SDPA runs (Min-SNR-5 or MAE-B)
python scripts/train_rebuttal.py \
  --config configs/rebuttal_b_cov_minsnr5_fp32.yaml \
  --data-root "$ZCA_RAE_DATA" \
  --output-root "$ZCA_RAE_DATA/runs"

python scripts/train_rebuttal.py \
  --config configs/rebuttal_e5_mae_b_covalign_fp32.yaml \
  --data-root "$ZCA_RAE_DATA" \
  --output-root "$ZCA_RAE_DATA/runs"
```

### 6. Mechanism & Diagnostic Probes

- **Table 1 (Decoder-band & linear probe)**: `scripts/s15_band_fine.py`
- **Actual-error repair (Sec. 4)**: `scripts/e2_residual_damage.py`
- **AdamW controlled branch intervention (Sec. 4)**: `scripts/e3_continuation.py` & `scripts/e3_response.py`
- **Cross-encoder pre-training probe (Sec. 5.3)**: `scripts/e5_probe.py`
- **CPU unit tests**: `CUDA_VISIBLE_DEVICES='' pytest -q tests/test_whitening.py tests/test_flow.py tests/test_ema.py tests/test_loss_weight.py tests/test_rebuttal_fp32.py`

---

## Released Evaluation & Training Logs (`results/`)

All raw numerical outputs backing every table, figure, and diagnostic claim in the paper and technical appendices are included under [`results/`](results/):

- **`results/runs/<run_id>/metrics.jsonl`** (32 runs): Per-milestone FID-10k trajectories (`no-CFG` and `CFG 1.5`, per-seed and averaged) for every main, factorial, dose-sweep, LR-grid, lognormal-$t$, SD-VAE, and appendix stability/seed run.
- **`results/analysis/`** (11 files):
  - `std_fid.json`: Full-ImageNet-train (1.28M) FID-50k (`legacy_tensorflow` and `clean`) for 400k fp32 & 110k bf16 endpoints (Table 2, App. C.3).
  - `eval50k.json`: Fixed 50k-subset FID-50k and CovAlign 400k CFG sweep (App. C.3).
  - `kid_bootstrap.json`: Clean FID-50k, 200-resample bootstrap spread, and KID (Table 3, App. C.4).
  - `baseline_cfg_sweep.json`: Equal MSE 400k CFG sweep across scales 1.0–3.5 (Sec. 5.2, App. C.3).
  - `full_suite.json`: 60k Inception Score, precision, recall, and `torch-fidelity` FID (Sec. 5.2, App. C.1).
  - `band_fine.json`: 10-band decoder reconstruction rFID / ResNet-50 top-1 & linear probe accuracy (Table 1, Fig. 5c, App. F.2).
  - `g2_band_profile.json`: Per-eigenband velocity-error ratios at 25k (Sec. 4, App. D.3, Fig. A1).
  - `decoder_gain.json`: Local directional gain sanity check across 20 eigen-indices (App. F.1).
  - `attn_entropy.json`, `logit_growth.json`, `rescue_logits.json`: Attention-logit and entropy stability diagnostics (App. E).
- **`results/extended/`** (7 files):
  - `fid50k_minsnr5_equal_100k.json`, `fid50k_minsnr5_covalign_100k.json`: Min-SNR-5 100k fp32 FID-50k & KID (Sec. 5.3).
  - `fid50k_maeb_equal_50k.json`, `fid50k_maeb_covalign_50k.json`: MAE-B RAE 50k fp32 FID-50k & KID (Sec. 5.3).
  - `probe_mae_b.json`, `probe_sdvae.json`: Pre-training decoder-band probes for MAE-B and SD-VAE (Sec. 5.3).
  - `actual_error_repair_400k.json`: One-step $x_0$ band-repair LPIPS measurements on 2k validation images (Sec. 4).

---

## Citation

If you find this code or our checkpoints useful, please cite:

```bibtex
@inproceedings{zhu2027covalign,
  title     = {Decoupling Preconditioning from Prioritization: Covariance-Aligned Flow Matching for Representation Autoencoders},
  author    = {Zhu, Yifei and Shi, Mingyi and Cai, Yangyang and Cheng, Miao and Dong, Jun and Qin, Dafei and Komura, Taku and Kitamura, Yoshifumi},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

This repository is released under the [MIT License](LICENSE).
