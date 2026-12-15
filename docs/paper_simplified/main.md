# Text-Region Cross-Noise Consistency LoRA for Seed-Robust Real-World Super-Resolution

**Authors:** Nguyen-Anh Hoang<sup>1,2</sup>, Gia-Han Huynh-Tran<sup>1,2</sup>, Quang-Minh Ho<sup>1,2</sup>, Phan-Minh-Nhat Nguyen<sup>1,2</sup>, Trong-Thuan Nguyen<sup>1,2</sup>

<sup>1</sup> Faculty of Information Technology, University of Science, Ho Chi Minh City, Vietnam  
<sup>2</sup> Vietnam National University, Ho Chi Minh City, Vietnam  
**Contact:** `{hnanh2540,htghan2524,hqminh2512,npmnhat2523}@apcs.fitus.edu.vn`, `ntthuan@ailab.hcmus.edu.vn`

---

## Abstract

Pretrained diffusion super-resolution (SR) models like DoSSR produce sharp images in five steps, yet small scene text often changes when we vary the random seed. In this report, we ask whether adding a cross-noise consistency loss strictly inside annotated text boxes during Low-Rank Adaptation (LoRA) makes reconstructed text both more accurate and more stable across seeds, without changing the five-step mask-free inference pipeline.

Before training, we audited DoSSR's domain-shift noise schedule and found that half of all uniform training timesteps ($t \ge 500$) carry zero high-resolution signal and are never visited at inference. Restricting LoRA fine-tuning to the active timesteps ($t \le 499$) reduces validation box error by $6.98$ percentage points. Next, we combine full-image reconstruction loss with a strictly text-masked consistency penalty over two noise draws per training sample. By computing the backward pass in two sequential passes, this consistency loss adds $0.00\text{ GiB}$ of peak GPU memory ($8.04\text{ GiB}$ allocated) and requires text masks only during training.

Across ten evaluation seeds and two independent training seeds (`s231` and `s777`), our proposed adapter (`LoRA 3`) consistently beats unweighted and text-weighted LoRA baselines on held-out Real-CE ($300$ pairs). With post-training inference residual scaling set to $\gamma=0.75$ (chosen strictly on the leak-free internal `Bal-60` split), `LoRA 3` removes constant learning-rate drift on Real-CE: it reaches $66.94\%$ solvable box error versus $67.60\%$ for Base DoSSR, matches Base LPIPS ($0.3425$ vs. $0.3408$), achieves the lowest disagreement ($43.88\%$), and keeps statistically significant gains over `LoRA 2` on both training seeds. On cross-dataset RealSRVal ($100$ pairs), scaling at $\gamma=0.75$ closes the accuracy gap with Base DoSSR ($69.51\%$ vs. $69.02\%$) while cutting seed disagreement by $9.36$ percentage points ($17.22\%$ at $\gamma=1.00$ vs. $33.01\%$ for Base DoSSR). An honest failure-mode breakdown shows that while in-domain gains raise exact 10-seed accuracy, part of the out-of-domain disagreement drop comes from hard blurred text collapsing to consistent wrong or empty OCR outputs. Finally, compared against the external 6-step ControlNet baseline `CCSR-v2`, low whole-image pixel variance (`pair_px` $5.30\text{--}5.96$) still leaves $40.92\%$ and $34.14\%$ text disagreement, confirming that stabilizing the whole image does not automatically stabilize scene text.

**Keywords:** Real-world super-resolution · Scene text restoration · Diffusion seed stability · Low-Rank Adaptation · Cross-noise consistency

---

## 1. Introduction

### 1.1 Problem Statement

**Definition.** Real-world $4\times$ scene-text super-resolution (SR) aims to recover a sharp $512\times 512\times 3$ high-resolution (HR) image $\hat{I}_{\text{SR}}$ from a degraded $128\times 128\times 3$ low-resolution (LR) image $I_{\text{LR}}$ containing real camera blur, noise, and compression. Given ground-truth text boxes $\{B_i\}_{i=1}^{N}$ and transcripts $y_i$, a diffusion generator $G_\theta(I_{\text{LR}}, \epsilon)$ should minimize recognition errors inside each text box and stay consistent across random noise draws $\epsilon_1, \dots, \epsilon_K \sim \mathcal{N}(0, I)$ (Fig. 1).

| (a) LR ($4\times$ bicubic) | (b) Base seed 46 | (c) Base seed 48 | (d) HR ground truth |
| :---: | :---: | :---: | :---: |
| ![LR eduroam](Figures/fig1_lr_eduroam.png) | ![Seed 46 eduroam](Figures/fig1_seed46_eduroam.png) | ![Seed 48 eduroam](Figures/fig1_seed48_eduroam.png) | ![HR eduroam](Figures/fig1_hr_eduroam.png) |
| Input ($128^2 \to 512^2$) | `"adaromd"` (CER $0.57$) | `"odoroem"` (CER $0.43$) | Target: `"eduroam"` |

*Figure 1: Cross-seed divergence in frozen 5-step Base DoSSR on a real crop from `RealSRVal_crop128` (`Canon_001_LR4`, target `"eduroam"`). From the exact same LR input (a), seeds 46 and 48 produce equally sharp strokes (b, c) that RapidOCR reads as two different wrong words.*

**Applications.** Accurate text restoration matters for document and signboard digitization, assistive reading apps, street-sign and license-plate enhancement, retail cataloging, and historical archives. In these tasks, flipping even a single letter or digit (such as a date, price, or house number) makes the output unreliable.

**Challenges.** Scene-text diffusion SR has three practical hurdles beyond general image restoration. First, random initialization noise causes character-level hallucinations: two runs on the exact same crop can look equally crisp while spelling different words. Second, standard full-image metrics like PSNR, SSIM, and LPIPS miss text errors because text covers only $18.6\%$ of Real-CE training crops on average. Third, polygon text boxes exist in training datasets, but real deployment receives plain LR images without bounding boxes or OCR detectors.

### 1.2 Research Scope

We focus on one controlled research question: *Does enforcing cross-noise consistency strictly inside training text masks during LoRA fine-tuning reduce text errors and seed disagreement while preserving overall visual quality?* To keep comparisons fair, our experiments follow four rules: (1) keep DoSSR's [2] frozen 5-step `SpacedSampler` and empty-prompt interface unchanged; (2) use HR images and text masks only in training losses, leaving inference mask-free; (3) train FP16 rank-8 LoRA ($1.66\text{M}$ trainable parameters, constant $\text{lr}=10^{-4}$) on one NVIDIA L4 GPU ($22.5\text{ GiB}$ VRAM) over a scene-disjoint $516$-pair Real-CE [9] split; and (4) leave VAE decoder edits, prompt conditioning, full retraining, and human user studies to future work.

### 1.3 Contributions

Our main contributions are as follows:

1. **Schedule Audit and Active Gating ($t \le 499$):** From DoSSR's `trunc_12` source schedule, we show that $1-\eta_t \equiv 0$ for all $t \ge 500$, removing all HR signal from half of uniform training steps. Gating training to $t \le 499$ cuts validation solvable box error by $6.98$ percentage points ($77.46\% \to 70.48\%$).
2. **Memory-Neutral Masked Consistency:** We formulate $\mathcal{L}_{\text{cons}}^{\text{mask}}$ strictly over training text masks ($M_{\text{lat}}=1$) and split the two-noise backward pass via the chain rule. Verified in FP32 ($1.93\times 10^{-7}$ max gradient difference), it adds $+0.00\text{ GiB}$ of peak GPU memory.
3. **Leak-Free Evaluation and Honest Trade-Off Analysis:** On untouched `RealCE/val` ($300$ pairs) across two training seeds, `LoRA 3` outperforms unweighted and text-weighted LoRAs under $2{,}000$-resample scene-clustered bootstrap CIs, removes constant-LR drift at $\gamma=0.75$ ($66.94\%$ vs. $67.60\%$ Base DoSSR), and halves cross-seed text disagreement on `RealSRVal_crop128` vs. Base DoSSR and external `CCSR-v2`. We also expose where out-of-domain stability gains come from consistent errors rather than higher exact accuracy.

---

## 2. Literature Review

### 2.1 Real-World Image Super-Resolution with Diffusion Priors

Earlier blind SR methods such as Real-ESRGAN [17] train CNN or GAN networks on synthetic degradations. They run in a single pass with strong PSNR and SSIM, but often oversmooth or introduce ringing around degraded text. Latent Diffusion Models (LDMs) [12] and ControlNet [20] brought stronger generative priors to real-world SR. For example, StableSR [15] modulates Stable Diffusion features by timestep, DiffBIR [7] separates degradation removal from synthesis, and SeeSR [19] guides generation with semantic prompts. Because those pipelines typically need 50 to 200 sampling steps, DoSSR [2] uses domain-shift SDEs and a `trunc_12` schedule to finish $4\times$ restoration in $5$ steps, though without any text-specific or seed-consistency loss.

### 2.2 Output Stability and Seed Sensitivity in Diffusion SR

Sampling from random Gaussian noise means different seeds often change fine details like letter strokes. CCSR [14] addresses content stability by combining a non-uniform diffusion schedule with a GAN-tuned VAE decoder across $1\text{--}6$ steps. PNFS [5] adds an auxiliary network at test time to score and fuse multiple candidate noise maps before sampling. Both methods reduce global pixel variance by modifying the decoder or test-time sampling [14, 5], rather than training a lightweight adapter strictly on text regions inside 5-step DoSSR.

### 2.3 Scene-Text Super-Resolution and Parameter-Efficient Adaptation

On text benchmarks, TextZoom [16] focused on cropped English text pairs, while Real-CE [9] provided real Chinese--English smartphone street scenes with polygon labels, showing high OCR failure rates on dense signs. TATT [10] recovers distorted word crops using a global text prior and attention-based spatial alignment. More recently, TADiSR [4] paired LoRA [3] attention adaptation with interacting SR and text-segmentation decoders trained on synthetic FTSR and filtered Real-CE pairs.

**Research Gap.** As summarized in Table 1, prior stabilization methods either change the decoder or inference pipeline [14, 5], assume pre-cropped text [10], or add extra segmentation decoders and synthetic training data [4]. It remains open whether a small LoRA adapter trained solely with text-masked cross-noise consistency can improve OCR accuracy and seed stability while keeping DoSSR's 5-step mask-free inference intact.

*Table 1: Comparison of related diffusion stability and text-SR approaches against our controlled LoRA study.*

| Method | Core Mechanism | Inference Change | Difference from Ours |
| :--- | :--- | :--- | :--- |
| CCSR [14] | Non-uniform $t$ + GAN-tuned VAE decoder | 1--6 steps, modified decoder | Targets whole-image stability; no text loss |
| PNFS [5] | Inference noise discrepancy predictor | Candidate noise fusion | Extra test-time module; image-wide scope |
| TADiSR [4] | LoRA + joint SR/text-seg decoder | Modified decoder, outputs mask | Architectural change + extra synthetic data |
| **Ours (LoRA 3)** | Rank-8 LoRA + $t\le 499$ + $\mathcal{L}_{\text{cons}}^{\text{mask}}$ | **None** (5-step LR-only) | Isolates masked training consistency on DoSSR |

---

## 3. Approach

### 3.1 Overview

We start from frozen pretrained DoSSR [2] (Stable Diffusion 2.1 [12, 13], ControlNet [20], and Real-ESRNet [17]; $\sim 1{,}330\text{M}$ parameters) and insert three training-only additions: rank-$8$ LoRA attention adapters, active-timestep gating ($t \le 499$), and a text-masked consistency loss $\mathcal{L}_{\text{cons}}^{\text{mask}}$. Fig. 2 and Table 2 show how HR targets and masks are confined strictly to training, so test-time inference remains a standard 5-step LR-only forward pass.

```mermaid
flowchart LR
    subgraph Train["(a) Training (Frozen DoSSR + LoRA, Gating, Masked Consistency)"]
        A1["LR (128^2) + HR (512^2)"] --> A2["Gate t <= 499, noise draws e_a, e_b"]
        A2 --> A3["DoSSR + LoRA (r=8): x0_hat(a), x0_hat(b)"]
        A3 --> A4["Full-image L_rec(w_rec, x0)"]
        A4 --> A5["AdamW (+0.00 GiB)"]
        A3 --> A6["Text-only L_cons^mask(M_lat), lambda_cons"]
        A7["HR Boxes -> M_lat (64^2, Train Only)"] --> A6
        A7 -->|"w_rec"| A4
        A6 --> A5
    end
    subgraph Infer["(b) Held-Out Inference (Unchanged 5-Step Interface, Mask-Free)"]
        B1["Test LR (128^2), Prompt ''"] --> B2["Real-ESRNet + E_cond"]
        B2 --> B3["5-Step SpacedSampler t in {499,399,299,200,100} (Base DoSSR + LoRA)"]
        B3 --> B4["SR (512^2), Zero Masks"]
    end
```

*Figure 2: System overview separating frozen DoSSR [2] modules from our training-only LoRA adapters, active-$t$ gating, and text-masked consistency loss.*

*Table 2: Input and supervision contract separating training from mask-free deployment.*

| Phase | Inputs Received | HR / Text Box Usage | Sampling / Objective |
| :--- | :--- | :--- | :--- |
| Training (`LoRA 1/2/3`) | LR ($128^2$), HR ($512^2$), HR boxes $\to M_{\text{lat}}$, prompt `""` | **Yes** (loss weighting / masking only) | Two noise draws ($\epsilon_a,\epsilon_b$), two-pass backward |
| Inference (Val & Held-Out) | LR image only ($128^2$), prompt `""` | **No** (zero HR or box info at test time) | Single-pass 5-step `SpacedSampler` ($499\to 100$) |

### 3.2 Methodological Details

**Adopted DoSSR Forward Model and `trunc_12` Schedule Audit.** At each training step, DoSSR encodes the HR target ($[-1,1]$) as $x_0 = 0.18215\,E(\text{HR})$ and the pre-upsampled LR image ($[0,1]$) as $\hat{x}_{\text{LR}} = 0.18215\,E_{\text{cond}}(\text{RealESRNet}(\text{LR}))$, both in $\mathbb{R}^{B\times 4\times 64\times 64}$. Given an empty CLIP prompt $c$, timestep $t$, and Gaussian noise $\epsilon \sim \mathcal{N}(0,I)$, DoSSR's `predict_x0_out_mix` computes the clean latent estimate $\hat{x}_0(\epsilon)$ via:

$$x_{\text{rect}}(t) = \eta_t\,\hat{x}_{\text{LR}} + (1 - \eta_t)\,x_0 \qquad (1)$$

$$x_t(\epsilon) = \sqrt{\bar{\alpha}_t}\,x_{\text{rect}}(t) + \sqrt{1 - \bar{\alpha}_t}\,\epsilon \qquad (2)$$

$$\hat{x}_0(\epsilon) = \frac{1}{\sqrt{\bar{\alpha}_t}}\,x_t(\epsilon) - \sqrt{\frac{1}{\bar{\alpha}_t} - 1}\;\hat{\epsilon}_\theta\!\left(x_t(\epsilon), t, c\right) \qquad (3)$$

Auditing DoSSR's `trunc_12` schedule ($T=1000$, $t_1=500$) explains why uniform timestep sampling hurts fine-tuning. For $t \in [0, 499]$, $\eta_t = \frac{1}{2}(1-\cos(\pi s_t))$ shifts smoothly over $s_t \in [0.001, 0.999]$. For every $t \in [500, 999]$, however, $\eta_t \equiv 1.0$, so $1-\eta_t \equiv 0$ (Table 3). On those steps, $x_{\text{rect}}(t)$ equals $\hat{x}_{\text{LR}}$ alone and contains zero HR signal, yet standard training still updates LoRA weights on them without crashing because $\sqrt{\bar{\alpha}_t} \ge 0.0683$. Meanwhile, the 5-step `SpacedSampler` at test time visits only $t \in \{499, 399, 299, 200, 100\}$. Sampling $t \sim \mathcal{U}\{0,\dots,499\}$ therefore restricts optimization to active, HR-supervised steps.

*Table 3: Exact `trunc_12` shift and noise schedule values recomputed in float64 from DoSSR source. For $t \ge 500$, $1-\eta_t \equiv 0$ so HR signal vanishes and the 5-step sampler never visits those steps.*

| $t$ | $0$ | $100$ | $200$ | $299$ | $399$ | $499$ | $500$ | $999$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $1-\eta_t$ | $1.0000$ | $0.9036$ | $0.6530$ | $0.3470$ | $0.0964$ | $0.0000^\dagger$ | $0.0000$ | $0.0000$ |
| $\sqrt{\bar{\alpha}_t}$ | $0.9996$ | $0.9456$ | $0.8682$ | $0.7695$ | $0.6528$ | $0.5269$ | $0.5257$ | $0.0683$ |

*$^\dagger$Exact float64 value: $2.47\times 10^{-6}$ ($s_{499}=0.999$).*

**LoRA Adapter Injection (Our Modification).** For any frozen linear layer $W_0$ with input $h$, `LoRALinear` [3] computes $h' = W_0 h + \frac{\alpha}{r} B A h$, with rank $r=8$, scaling $\alpha=16$, zero dropout, Kaiming initialization on $A$, and $B=\mathbf{0}$. Because DoSSR runs the UNet input and middle blocks inside `torch.no_grad`, gradients flow only through `control_model` and UNet `output_blocks`. We attach LoRA solely to the `.to_q`, `.to_k`, `.to_v`, and `.to_out.0` attention layers in those blocks. This adds $1{,}659{,}904$ trainable parameters ($256$ tensors, or $0.12\%$ of DoSSR's $1{,}330\text{M}$ total parameters), and $B=\mathbf{0}$ ensures step $0$ matches Base DoSSR exactly.

**Training-Only HR Text Mask Construction.** For each $512^2$ training crop, we rasterize its ground-truth polygon boxes $\{(x_i,y_i,w_i,h_i)\}$ into a binary pixel mask $M_{\text{HR}} \in \{0,1\}^{B\times 1\times 512\times 512}$ and downsample it with $8\times 8$ `adaptive_max_pool2d` to $M_{\text{lat}} \in \{0,1\}^{B\times 1\times 64\times 64}$. Using max pooling instead of average pooling preserves thin character strokes inside every $8\times 8$ latent patch.

### 3.3 Learning Objectives and Optimization

**Reconstruction and Consistency Losses.** At each step, we sample one active timestep $t \sim \mathcal{U}\{0,\dots,499\}$ and draw two independent noises $\epsilon_a, \epsilon_b \sim \mathcal{N}(0,I)$ to obtain two clean latent predictions $\hat{x}_0^{(a)}$ and $\hat{x}_0^{(b)}$. With spatial weights $w_{\text{rec}} = 1 + (\alpha_{\text{text}}-1)M_{\text{lat}}$ ($\alpha_{\text{text}}=1$ for unweighted `LoRA 1`; $\alpha_{\text{text}}=5$ for `LoRA 2/3`), the full-image reconstruction loss is:

$$\mathcal{L}_{\text{rec}} = \frac{1}{2}\Big(\big\|w_{\text{rec}} \odot (\hat{x}_0^{(a)} - x_0)\big\|_1 + \big\|w_{\text{rec}} \odot (\hat{x}_0^{(b)} - x_0)\big\|_1\Big) \qquad (4)$$

Inside $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}$, we compare two consistency losses:

$$\mathcal{L}_{\text{cons}}^{\text{wt}} = \big\|w_{\text{cons}} \odot (\hat{x}_0^{(a)} - \hat{x}_0^{(b)})\big\|_1, \qquad w_{\text{cons}} = 1 + 4\,M_{\text{lat}} \qquad (5)$$

$$\mathcal{L}_{\text{cons}}^{\text{mask}} = \frac{\sum_{n,c,h,w} M_{\text{lat}}^{(n,1,h,w)}\,\big|\hat{x}_0^{(a)} - \hat{x}_0^{(b)}\big|_{(n,c,h,w)}}{C \sum_{n,h,w} M_{\text{lat}}^{(n,1,h,w)} + \varepsilon} \qquad (6)$$

where $M_{\text{lat}}$ broadcasts across all $C=4$ latent channels (returning $0$ when no text box is present). We favor $\mathcal{L}_{\text{cons}}^{\text{mask}}$ over the weighted variant $\mathcal{L}_{\text{cons}}^{\text{wt}}$ for two reasons. First, penalizing non-text pixels pushes background textures toward a blurry cross-seed average, hurting LPIPS. Second, dividing only by active text elements ($18.56\%$ of Real-CE training pixels) keeps $\lambda_{\text{cons}}$ well scaled against $\mathcal{L}_{\text{rec}}$.

**Memory-Neutral Two-Pass Chain-Rule Backward.** Keeping both forward graphs in memory at once would double activation VRAM on a $22.5\text{ GiB}$ L4 GPU. Algorithm 1 avoids this by splitting backpropagation into two sequential passes using detached references $\tilde{x}_0^{(a)}, \tilde{x}_0^{(b)}$ in deterministic `eval` mode (no dropout). In FP32 checks against joint backpropagation, gradients matched to $1.49\times 10^{-8}$ max difference on CPU toy tests and $1.93\times 10^{-7}$ max difference ($2.08\times 10^{-5}$ relative $L_2$) across all $1.66\text{M}$ `ControlLDM` LoRA parameters. In FP16 training, peak allocated VRAM stays flat at $8.04\text{ GiB}$ ($+0.00\text{ GiB}$ overhead).

**Algorithm 1: Memory-neutral two-pass consistency step (`run_two_noise_step`).**  
*Input:* Preprocessed HR latent $x_0$, LR condition latent $\hat{x}_{\text{LR}}$, training mask $M_{\text{lat}}$, LoRA parameters $\theta$, loss weight $\lambda_{\text{cons}}$, accumulation factor $G=4$.  
*Output:* Accumulated gradients $\nabla_\theta \mathcal{L}_{\text{total}}$ and updated $\theta$.

1. Sample $t \sim \mathcal{U}\{0,\dots,499\}$ and independent noises $\epsilon_a, \epsilon_b \sim \mathcal{N}(0,I)$.
2. Compute noisy latents $x_t^{(a)}, x_t^{(b)}$ via Eqs. (1)--(2) under `trunc_12`.
3. **if** $\lambda_{\text{cons}} > 0$ **then** run detached pass $\tilde{x}_0^{(b)} \leftarrow \hat{x}_0(x_t^{(b)}, t, \hat{x}_{\text{LR}}; \theta)$ under `torch.no_grad`.
4. **Pass 1:** Forward $\hat{x}_0^{(a)} \leftarrow \hat{x}_0(x_t^{(a)}, t, \hat{x}_{\text{LR}}; \theta)$; cache detached $\tilde{x}_0^{(a)} \leftarrow \text{detach}(\hat{x}_0^{(a)})$.
5. Backpropagate $\big(\tfrac{1}{2}\mathcal{L}_{\text{rec}}(\hat{x}_0^{(a)}, x_0) + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}}(\hat{x}_0^{(a)}, \tilde{x}_0^{(b)}, M_{\text{lat}})\big)/G$; free Pass 1 graph.
6. **Pass 2:** Forward $\hat{x}_0^{(b)} \leftarrow \hat{x}_0(x_t^{(b)}, t, \hat{x}_{\text{LR}}; \theta)$.
7. Backpropagate $\big(\tfrac{1}{2}\mathcal{L}_{\text{rec}}(\hat{x}_0^{(b)}, x_0) + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}}(\hat{x}_0^{(b)}, \tilde{x}_0^{(a)}, M_{\text{lat}})\big)/G$; free Pass 2 graph.
8. Every $G=4$ minibatches: clip $\|\nabla_\theta \mathcal{L}_{\text{total}}\|_2 \le 1.0$, run AdamW step, zero gradients.

---

## 4. Experiments

### 4.1 Datasets

We evaluate on two real-world paired $128^2\to 512^2$ benchmarks summarized in Table 4:

- **Real-CE** [9] contains street scenes with polygon text labels. Every pair in the $645$-image `RealCE/train` set belongs to a unique scene ID. We split those $645$ scenes $80/20$ into $516$ training pairs and $129$ internal validation pairs, with zero scene overlap. From the $129$ validation scenes, we draw a $30$-scene text-rich cohort (`Val-30`: $154$ total boxes, $63$ HR-solvable) for tuning and checkpoint selection, and a script-balanced $60$-scene cohort (`Bal-60`: $30$ Latin + $30$ CJK scenes, $87$ HR-solvable) for post-training diagnostics. Notice a domain shift in scripts: `Val-30` has dense Chinese signage ($35/63$ solvable CJK boxes), whereas the untouched held-out `RealCE/val` set ($300$ pairs, $258$ solvable boxes) is mostly Latin text ($215/258$ Latin, $0$ solvable CJK).
- **RealSRVal_crop128** (packaged in StableSR [15] from RealSR [1]) contains $100$ real Canon and Nikon camera pairs. We manually annotated $25$ text-positive scenes containing $193$ readable boxes ($143$ HR-solvable across $20$ scenes, $0$ CJK) for cross-dataset testing.

*Table 4: Summary of datasets and strict leak-free split roles ($128^2\to 512^2$ resolution across all splits; `Solv` denotes HR-solvable boxes).*

| Dataset / Split | Pairs | Boxes (All / Solv) | Solv (CJK / Lat.) | Scenes (All / Solv) | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Real-CE Int. Train | 516 | Masks | Mixed | 516 / --- | LoRA training |
| Real-CE Int. Val | 30 | 154 / 63 | 35 / 16 | 30 (of 129) | Gate A/B, sel. |
| Real-CE Bal-60 | 60 | 220 / 87 | Mixed$^\ddagger$ | 60 (of 129) | Scale / Cos. |
| Real-CE Held-Out | 300 | 754 / 258 | 0 / 215 | 237 / 100 | 1-shot test |
| RealSRVal_crop128 | 100 | 193 / 143 | 0 / 121 | 25 / 20 | Cross-dataset |

*Note: Remaining `Solv` boxes ($12$, $43$, and $22$) are digits-only (no CJK/Latin letters); `numeric_or_date` ($73$, $44$) includes $30$ and $22$ alphanumeric boxes overlapping `latin_only`. All $645$ `RealCE/train` pairs correspond to $645$ distinct scene IDs ($516$ train $+ 129$ val). $^\ddagger$ `Bal-60`: $30$ Latin + $30$ CJK scenes ($115$ CJK / $105$ Lat./num boxes; $0$ overlap).*

### 4.2 Evaluation Protocol

**Metrics.** We run RapidOCR [11] (`--rec-only --rotate-vertical --upscale 2`) across $K=10$ fixed seeds ($42\text{--}51$) on both `All` boxes and the `HR-solvable` subset (boxes read with zero error on ground-truth HR images):

1. **Box Error Rate ($\text{BoxErr} \downarrow$, primary):** Fraction of normalized box transcripts that differ from ground truth, $\frac{1}{NK}\sum_{b,k}\mathbf{1}(\hat{T}_k(b) \ne y_b)$.
2. **Mean Character Error Rate ($\text{CER} \downarrow$):** Box-weighted edit distance $\frac{1}{NK}\sum_{b,k} \text{edit}(\hat{T}_k(b), y_b) / |y_b|$.
3. **Cross-Seed Disagreement ($\text{Disag} \downarrow$) and Stability Modes:** Pairwise transcript disagreement over all $\binom{10}{2}=45$ seed pairs per box. Because a model can also reduce disagreement by failing identically across seeds, we track *all-$10$-seed exact-correct rate* (`All10 OK` $\uparrow$), *all-$10$-seed unanimous-wrong rate* (`All10 SameW`), and *empty-OCR rate* (`Empty OCR` $\downarrow$).
4. **Whole-Patch Fidelity and Spread:** AlexNet LPIPS ($\downarrow$ [6, 21]), $\text{PSNR}_Y$ ($\uparrow$, BT.601), $\text{SSIM}_Y$ ($\uparrow$ [18]), cross-seed pixel L1 spread `pair_px` ($\downarrow$, $0\text{--}255$), and `pair_lpips` ($\downarrow$).

**Baselines and Statistical Testing.** We compare `Base DoSSR` (step 0), unweighted `LoRA 1` ($\alpha_{\text{text}}=1, \lambda=0$), text-weighted `LoRA 2` ($\alpha_{\text{text}}=5, \lambda=0$), and `LoRA 3 Proposed` ($\alpha_{\text{text}}=5$, mask-only $\lambda=0.2$) at both full residual strength ($\gamma=1.00$) and matched inference scaling ($\gamma=0.75$). We also include `Bicubic` $\times 4$, `HR Ceiling`, and the external $6$-step ControlNet baseline `CCSR-v2` [14], evaluated in an isolated Python $3.10$ / PyTorch $2.2.2$ / `diffusers` $0.21.4$ environment under the exact same $10$ seeds and evaluation scripts. Every LoRA baseline is tested with `seed=231`, and we replicate `LoRA 2` and `LoRA 3` on a second independent training seed (`seed=777`). For statistical testing, we compute $2{,}000$-resample scene-clustered paired $95\%$ bootstrap confidence intervals (CIs). All design choices and $\gamma=0.75$ were locked strictly on internal splits (`Val-30` and `Bal-60`) before running the held-out sets once.

### 4.3 Experimental Settings

Table 5 lists all hardware, preprocessing, and training settings on NVIDIA L4 GPUs ($22.5\text{ GiB}$ VRAM). Training uses deterministic $512^2$ HR crops in $[-1,1]$ and aligned $128^2$ LR crops bicubically resized to $512^2$ in $[0,1]$, with zero geometric or color augmentations so text masks stay aligned. We train with AdamW [8] ($\text{lr}=10^{-4}$, `weight_decay=0.0`) in FP16 mixed precision with gradient clipping at $1.0$ and gradient accumulation $G=4$.

All LoRA variants run the exact same two-pass forward loop ($K=2$ noise draws; $\lambda_{\text{cons}}=0$ for `LoRA 1/2`) and batch order. Checkpoints were saved every $400$ optimizer steps: `LoRA 1` was evaluated at step $1{,}600$, while `Val-30` selected step $1{,}600$ for `s231` (`LoRA 2/3`) and step $1{,}200$ for `s777` (`LoRA 2`: $75.40\%$ vs. `LoRA 3`: $73.17\%$ Solv-63 BoxErr). Tuning proceeded in two $30$-patch gates: **Gate A** ($t \le 499$ vs. $t \in [0,999]$) and **Gate B** ($400$-step sweep over $\lambda_{\text{cons}} \in \{0.1, 0.2, 0.5\}$).

*Table 5: Primary Phase-3 locked training, preprocessing, and environment settings (Phase-4 residual scaling and Cosine-LR diagnostic overrides are detailed in Section 4.4).*

| Setting | Value | Setting | Value |
| :--- | :--- | :--- | :--- |
| Base ckpt | `dossr_default` | Optimizer | AdamW [8], $\text{lr}=10^{-4}$ |
| LoRA target | `control`+`out_blk` | AdamW specs | $\beta=(0.9,0.999)$, $\text{WD}=0$ |
| LoRA rank | $r=8$, $\alpha=16$ | Grad clip / Prec. | $\le 1.0$, FP16, $\text{bs}=1$, $\text{ga}=4$ |
| Crop / Aug. | $512^2$, zero aug. | Updates / Noise | $1{,}600\text{--}2{,}000$, $K=2$ |
| Preprocess | HR $[-1,1]$, LR $[0,1]$ | Training seeds | `231` (main); `777` |
| Cons. $\lambda_{\text{cons}}$ | $0.2$ (locked Gate B) | Inference | 5-step, seeds `42..51` |
| Rec. $\alpha_{\text{text}}$ | $1.0$ (L1), $5.0$ (L2/L3) | HW / Env | L4, Py3.13, PT2.11 |

### 4.4 Results and Discussion

#### Comparative Experiments

Tables 6--8 present the held-out evaluation on `RealCE/val` ($300$ pairs) and `RealSRVal_crop128` ($100$ pairs). Alongside our controlled 5-step DoSSR LoRA runs, we report `CCSR-v2` [14] ($6$ DDPM steps, $t_{\max}=0.6667 \to t_{\min}=0.5$) as an external architectural reference. We do not re-implement PNFS [5] or TADiSR [4] because test-time noise fusion or extra segmentation decoders trained on synthetic data would confound our controlled test of training-only consistency on unmodified DoSSR.

*Table 6: Locked one-shot evaluation on held-out `RealCE/val` ($300$ pairs, $754$ all / $258$ Solv boxes, $10$ seeds; $\gamma=0.75$ selected strictly on internal `Bal-60` with zero held-out overlap). Within the controlled $5$-step DoSSR block, best result is **bold** and second-best is <u>underlined</u>; `CCSR-v2` ($6$-step ControlNet; $3.87\text{ GiB}$ VRAM, $0.62\text{ s/img}$) is shown separately as an external reference. Percentage $\Delta$ values denote percentage points (pp); asterisk (`*`) marks paired differences whose 95% scene-clustered bootstrap CI excludes zero ($\text{SSIM}_Y$ and `pair_px` appear in Table 8).*

| Method ($\gamma$) | All BoxErr $\downarrow$ | Solv BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | $\text{PSNR}_Y$ $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HR Ceiling | 65.78% | 0.00% | 0.0000 | 0.00% | --- | --- |
| Bicubic $\times 4$ | 87.00% | 62.02% | 0.4308 | 0.00% | 0.5381 | 20.2079 |
| CCSR-v2 (ext.) | 86.79% | 61.67% | 0.3975 | 40.92% | 0.3189 | 19.4968 |
| Base DoSSR ($0.00$) | <u>88.87%</u> | <u>67.60%</u> | **0.4434** | 44.80% | **0.3408** | 19.0786 |
| LoRA 1 (`s231`, $1.00$) | 90.15% | 71.40% | 0.5009 | 46.89% | 0.3566 | 19.1517 |
| LoRA 2 (`s231`, $1.00$) | 89.99% | 70.93% | 0.4969 | 47.60% | 0.3529 | 19.1364 |
| LoRA 3 (`s231`, $1.00$) | 89.51% | 69.65% | 0.4850 | <u>43.91%</u> | 0.3599 | 19.3088 |
| LoRA 3 (`s777`, $1.00$) | 91.26% | 74.50% | 0.5409 | 45.49% | 0.3835 | **19.4648** |
| LoRA 1 (`s231`, $0.75$) | 89.10% | 68.37% | 0.4705 | 46.55% | <u>0.3420</u> | 19.1168 |
| LoRA 2 (`s231`, $0.75$) | 89.19% | 68.60% | 0.4681 | 47.13% | 0.3433 | 19.0822 |
| LoRA 3 (`s231`, $0.75$) | **88.59%** | **66.94%** | <u>0.4555</u> | **43.88%** | 0.3425 | 19.2292 |
| LoRA 2 (`s777`, $0.75$) | 89.88% | 70.66% | 0.4942 | 47.98% | 0.3511 | 19.1853 |
| LoRA 3 (`s777`, $0.75$) | 89.32% | 69.03% | 0.4830 | 46.74% | 0.3507 | <u>19.3974</u> |
| $\Delta$ `L3-L2`(`s231`, $0.75$) | $-0.60\text{ pp*}$ [-0.92, -0.32] | $-1.67\text{ pp*}$ [-2.44, -0.95] | $-0.0125\text{*}$ [-0.0185, -0.0074] | $-3.26\text{ pp*}$ [-4.42, -2.03] | $-0.0008$ [-0.0024, +0.0008] | $+0.1470\text{*}$ [+0.1257, +0.1680] |
| $\Delta$ `L3-L1`(`s231`, $0.75$) | $-0.50\text{ pp*}$ [-0.74, -0.28] | $-1.43\text{ pp*}$ [-2.11, -0.80] | $-0.0150\text{*}$ [-0.0206, -0.0104] | $-2.68\text{ pp*}$ [-4.01, -1.59] | $+0.0005$ [-0.0014, +0.0021] | $+0.1124\text{*}$ [+0.0923, +0.1321] |
| $\Delta$ `L3-L2`(`s777`, $0.75$) | $-0.56\text{ pp*}$ [-0.89, -0.25] | $-1.63\text{ pp*}$ [-2.52, -0.86] | $-0.0112\text{*}$ [-0.0191, -0.0036] | $-1.23\text{ pp*}$ [-2.44, -0.02] | $-0.0003$ [-0.0021, +0.0016] | $+0.2121\text{*}$ [+0.1857, +0.2392] |
| $\Delta$ `L3-Base`(`s231`, $0.75$) | $-0.28\text{ pp}$ [-0.73, +0.16] | $-0.66\text{ pp}$ [-1.95, +0.67] | $+0.0121\text{*}$ [+0.0005, +0.0231] | $-0.92\text{ pp}$ [-2.79, +0.79] | $+0.0017$ [-0.0032, +0.0067] | $+0.1506\text{*}$ [+0.0890, +0.2121] |
| $\Delta$ `L3-CCSR`(`s231`, $0.75$) | $+1.80\text{ pp*}$ [+0.64, +3.07] | $+5.27\text{ pp*}$ [+2.15, +8.33] | $+0.0581\text{*}$ [+0.0177, +0.0993] | $+2.95\text{ pp}$ [-4.44, +9.02] | $+0.0236\text{*}$ [+0.0173, +0.0305] | $-0.2676\text{*}$ [-0.3679, -0.1678] |

*Table 7: Locked cross-dataset evaluation on `RealSRVal_crop128` ($100$ images, $193$ all / $143$ Solv boxes, $10$ seeds; $\gamma=0.75$ selected strictly on internal `Bal-60` with zero held-out overlap). Within the controlled $5$-step DoSSR block, best result is **bold** and second-best is <u>underlined</u>; `CCSR-v2` ($6$-step ControlNet; $3.87\text{ GiB}$ VRAM, $0.71\text{ s/img}$) is shown separately as an external reference. Percentage $\Delta$ values denote percentage points (pp); asterisk (`*`) marks paired differences whose 95% scene-clustered bootstrap CI excludes zero ($\text{SSIM}_Y$ and `pair_px` appear in Table 8).*

| Method ($\gamma$) | All BoxErr $\downarrow$ | Solv BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | $\text{PSNR}_Y$ $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HR Ceiling | 25.91% | 0.00% | 0.0000 | 0.00% | --- | --- |
| Bicubic $\times 4$ | 76.17% | 68.53% | 0.6611 | 0.00% | 0.4563 | 27.1128 |
| CCSR-v2 (ext.) | 76.01% | 67.62% | 0.6379 | 34.14% | 0.2935 | 25.8222 |
| Base DoSSR ($0.00$) | **77.05%** | **69.02%** | **0.6373** | 33.01% | **0.3341** | **24.2489** |
| LoRA 1 (`s231`, $1.00$) | 78.65% | 71.19% | 0.6737 | 22.98% | 0.4452 | 22.8546 |
| LoRA 2 (`s231`, $1.00$) | 78.91% | 71.54% | 0.6793 | 24.10% | 0.4540 | 22.7127 |
| LoRA 3 (`s231`, $1.00$) | 78.39% | 70.84% | 0.6706 | **17.22%** | 0.4710 | 23.3218 |
| LoRA 3 (`s777`, $1.00$) | 80.05% | 73.15% | 0.7060 | <u>18.24%</u> | 0.4926 | 22.7753 |
| LoRA 1 (`s231`, $0.75$) | <u>77.41%</u> | <u>69.51%</u> | 0.6536 | 26.22% | <u>0.3967</u> | 23.4555 |
| LoRA 2 (`s231`, $0.75$) | 77.56% | 69.72% | 0.6543 | 29.11% | 0.4081 | 23.2701 |
| LoRA 3 (`s231`, $0.75$) | <u>77.41%</u> | <u>69.51%</u> | <u>0.6509</u> | 23.65% | 0.4097 | <u>23.8715</u> |
| LoRA 2 (`s777`, $0.75$) | 78.76% | 71.33% | 0.6739 | 29.60% | 0.4157 | 22.9623 |
| LoRA 3 (`s777`, $0.75$) | 78.13% | 70.49% | 0.6728 | 25.10% | 0.4206 | 23.6248 |
| $\Delta$ `L3-L2`(`s231`, $0.75$) | $-0.16\text{ pp}$ [-0.61, +0.10] | $-0.21\text{ pp}$ [-0.81, +0.14] | $-0.0034$ [-0.0078, +0.0008] | $-5.45\text{ pp*}$ [-8.81, -1.39] | $+0.0016$ [-0.0028, +0.0064] | $+0.6014\text{*}$ [+0.5306, +0.6741] |
| $\Delta$ `L3-L1`(`s231`, $0.75$) | $0.00\text{ pp}$ [-0.34, +0.32] | $0.00\text{ pp}$ [-0.49, +0.42] | $-0.0027$ [-0.0083, +0.0024] | $-2.56\text{ pp*}$ [-4.89, -0.19] | $+0.0130\text{*}$ [+0.0087, +0.0175] | $+0.4159\text{*}$ [+0.3408, +0.4854] |
| $\Delta$ `L3-L2`(`s777`, $0.75$) | $-0.62\text{ pp*}$ [-1.53, -0.12] | $-0.84\text{ pp*}$ [-2.02, -0.17] | $-0.0011$ [-0.0129, +0.0053] | $-4.51\text{ pp*}$ [-7.19, -1.72] | $+0.0049$ [+0.0000, +0.0103] | $+0.6625\text{*}$ [+0.5925, +0.7389] |
| $\Delta$ `L3-Base`(`s231`, $0.75$) | $+0.36\text{ pp}$ [-0.26, +0.95] | $+0.49\text{ pp}$ [-0.33, +1.32] | $+0.0136\text{*}$ [+0.0022, +0.0261] | $-9.36\text{ pp*}$ [-17.03, -2.18] | $+0.0756\text{*}$ [+0.0638, +0.0884] | $-0.3774\text{*}$ [-0.6020, -0.1623] |
| $\Delta$ `L3-CCSR`(`s231`, $1.00$) | $+2.38\text{ pp}$ [-0.05, +6.57] | $+3.22\text{ pp*}$ [+0.08, +8.54] | $+0.0327\text{*}$ [+0.0040, +0.0760] | $-16.92\text{ pp*}$ [-32.65, -2.61] | $+0.1775\text{*}$ [+0.1514, +0.2040] | $-2.5004\text{*}$ [-2.8190, -2.2020] |
| $\Delta$ `L3-CCSR`(`s231`, $0.75$) | $+1.40\text{ pp}$ [-0.51, +4.73] | $+1.89\text{ pp}$ [-0.59, +6.40] | $+0.0130$ [-0.0099, +0.0493] | $-10.49\text{ pp}$ [-23.72, +2.20] | $+0.1162\text{*}$ [+0.0987, +0.1334] | $-1.9507\text{*}$ [-2.1903, -1.7228] |

*Table 8: Whole-image structural similarity ($\text{SSIM}_Y \uparrow$) and cross-seed pixel spread (`pair_px` $\downarrow$, $0\text{--}255$ scale) with 95% scene-clustered bootstrap CIs on `RealCE/val` and `RealSRVal_crop128`. Within the controlled DoSSR block, best score is **bold** and second-best is <u>underlined</u>; `CCSR-v2` is shown separately as an external reference.*

| Method ($\gamma$) | `RealCE/val` $\text{SSIM}_Y$ $\uparrow$ | `RealCE/val` `pair_px` $\downarrow$ | `RealSRVal` $\text{SSIM}_Y$ $\uparrow$ | `RealSRVal` `pair_px` $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| Bicubic $\times 4$ | 0.6755 | 0.000 | 0.7560 | 0.000 |
| CCSR-v2 (ext.) | 0.6705 | 5.301 | 0.7326 | 5.956 |
| Base DoSSR ($0.00$) | 0.6571 | 8.057 | **0.6852** | 10.271 |
| LoRA 1 (`s231`, $1.00$) | 0.6796 | 8.410 | 0.6257 | 11.654 |
| LoRA 2 (`s231`, $1.00$) | 0.6772 | 8.563 | 0.6154 | 11.763 |
| LoRA 3 (`s231`, $1.00$) | **0.6855** | **7.170** | 0.6410 | **8.752** |
| LoRA 3 (`s777`, $1.00$) | <u>0.6829</u> | 7.400 | 0.6182 | <u>8.954</u> |
| LoRA 1 (`s231`, $0.75$) | 0.6743 | 8.337 | 0.6456 | 11.593 |
| LoRA 2 (`s231`, $0.75$) | 0.6713 | 8.498 | 0.6333 | 11.948 |
| LoRA 3 (`s231`, $0.75$) | 0.6797 | <u>7.392</u> | <u>0.6557</u> | 9.873 |
| LoRA 2 (`s777`, $0.75$) | 0.6682 | 9.072 | 0.6171 | 12.709 |
| LoRA 3 (`s777`, $0.75$) | 0.6787 | 7.702 | 0.6415 | 10.213 |
| $\Delta$ `L3(s231,0.75) - L2(0.75)` | $+0.0083\text{*}$ [+0.0074, +0.0093] | $-1.106\text{*}$ [-1.185, -1.031] | $+0.0225\text{*}$ [+0.0197, +0.0253] | $-2.075\text{*}$ [-2.355, -1.816] |
| $\Delta$ `L3(s777,0.75) - L2(0.75)` | $+0.0105\text{*}$ [+0.0093, +0.0117] | $-1.370\text{*}$ [-1.477, -1.269] | $+0.0244\text{*}$ [+0.0215, +0.0272] | $-2.496\text{*}$ [-2.852, -2.151] |
| $\Delta$ `L3(s231,0.75) - Base` | $+0.0226\text{*}$ [+0.0198, +0.0254] | $-0.665\text{*}$ [-0.790, -0.539] | $-0.0295\text{*}$ [-0.0401, -0.0202] | $-0.398\text{*}$ [-0.787, -0.031] |
| $\Delta$ `L3(s231,0.75) - CCSR` | $+0.0092\text{*}$ [+0.0056, +0.0129] | $+2.091\text{*}$ [+1.879, +2.292] | $-0.0769\text{*}$ [-0.0917, -0.0625] | $+3.917\text{*}$ [+3.343, +4.517] |

Two clear patterns stand out when comparing all LoRA runs at the same residual scale ($\gamma=0.75$, Tables 6--8). First, on `RealCE/val`, `LoRA 3` outperforms both `LoRA 1` and `LoRA 2` on BoxErr, CER, cross-seed disagreement, $\text{PSNR}_Y$, $\text{SSIM}_Y$, and `pair_px`, while keeping LPIPS statistically tied. Importantly, the second training seed (`s777`) repeats the exact same advantage over `LoRA 2` ($-1.63\text{ pp*}$ Solv BoxErr and $-1.23\text{ pp*}$ disagreement). Compared with unmodified `Base DoSSR`, scaling at $\gamma=0.75$ removes the constant-LR drift we observed at $\gamma=1.00$: `LoRA 3` reaches $66.94\%$ Solv BoxErr (vs. $67.60\%$ for Base), lowers disagreement to $43.88\%$, and matches Base LPIPS ($0.3425$ vs. $0.3408$). It also cuts all-box `latin_only` disagreement on `RealCE/val` by $-1.60\text{ pp*}$ ($[-3.24, -0.08]$).

Second, on the cross-dataset `RealSRVal_crop128` benchmark (Table 7), $\gamma=0.75$ closes the BoxErr gap against `Base DoSSR` ($+0.49\text{ pp}$, CI containing zero) while preserving a $-9.36\text{ pp*}$ drop in seed disagreement. Across both training seeds, `LoRA 3` (`0.75`) beats matched-scale `LoRA 2` on disagreement ($-5.45\text{ pp*}$ on `s231`; $-4.51\text{ pp*}$ on `s777`) and improves `s777` Solv BoxErr by $-0.84\text{ pp*}$.

*Table 9: Cross-seed OCR stability failure-mode breakdown on `HR-solvable` boxes: all-$10$-seed exact-correct rate (`All10 OK` $\uparrow$), all-$10$-seed unanimous-wrong rate (`All10 SameW`), and empty-OCR rate (`Empty OCR` $\downarrow$). Best value within controlled DoSSR for `All10 OK` / `Empty OCR` is **bold** (second-best <u>underlined</u>). Asterisk (`*`) marks paired differences whose 95% scene-clustered bootstrap CI excludes zero.*

| Method ($\gamma$) | `RealCE/val` All10 OK $\uparrow$ | `RealCE/val` All10 SameW | `RealCE/val` Empty OCR $\downarrow$ | `RealSRVal` All10 OK $\uparrow$ | `RealSRVal` All10 SameW | `RealSRVal` Empty OCR $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CCSR-v2 (ext.) | 26.36% | 12.02% | 24.07% | 28.67% | 10.49% | 45.03% |
| Base DoSSR ($0.00$) | **19.38%** | 18.60% | **28.84%** | **27.27%** | 16.08% | **46.22%** |
| LoRA 1 (`s231`, $0.75$) | 16.67% | 17.83% | 30.35% | **27.27%** | 27.97% | 51.75% |
| LoRA 2 (`s231`, $0.75$) | 16.28% | 16.28% | <u>29.84%</u> | 25.87% | 23.78% | <u>50.42%</u> |
| LoRA 3 (`s231`, $0.75$) | 17.05% | 19.38% | 30.85% | **27.27%** | 32.17% | 52.87% |
| LoRA 2 (`s777`, $0.75$) | 14.73% | 16.28% | 31.32% | 24.48% | 22.38% | 51.19% |
| LoRA 3 (`s777`, $0.75$) | <u>17.44%</u> | 17.83% | 30.78% | <u>26.57%</u> | 29.37% | 53.50% |
| LoRA 3 (`s231`, $1.00$) | 16.28% | 18.99% | 33.80% | 25.87% | 45.45% | 58.39% |
| $\Delta$ `L3-L2`(`s231`, $0.75$) | $+0.78\text{ pp}$ [0.00, +1.98] | $+3.10\text{ pp}$ [0.00, +6.84] | $+1.01\text{ pp}$ [-0.19, +2.08] | $+1.40\text{ pp}$ [0.00, +3.57] | $+8.39\text{ pp*}$ [+1.57, +18.5] | $+2.45\text{ pp}$ [-0.18, +4.63] |
| $\Delta$ `L3-L2`(`s777`, $0.75$) | $+2.71\text{ pp*}$ [+0.76, +5.42] | $+1.55\text{ pp}$ [-1.41, +4.94] | $-0.54\text{ pp}$ [-1.26, +0.24] | $+2.10\text{ pp}$ [0.00, +6.06] | $+6.99\text{ pp}$ [0.00, +14.3] | $+2.31\text{ pp}$ [-0.09, +4.13] |
| $\Delta$ `L3-Base`(`s231`, $0.75$) | $-2.33\text{ pp}$ [-5.67, +0.65] | $+0.78\text{ pp}$ [-1.23, +3.23] | $+2.02\text{ pp*}$ [+1.01, +3.08] | $0.00\text{ pp}$ [-2.11, +2.16] | $+16.08\text{ pp*}$ [+5.95, +28.1] | $+6.64\text{ pp*}$ [+2.07, +11.6] |

Table 9 looks inside the disagreement metric to check whether seeds agree on right answers or wrong ones. On in-domain `RealCE/val`, `LoRA 3` ($\gamma=0.75$) lifts unanimous 10-seed exact hits (`All10 OK`) above `LoRA 2` on both seeds without increasing `Empty OCR`. Out of domain on `RealSRVal_crop128`, `LoRA 3` ($\gamma=0.75$) keeps Base DoSSR's exact `All10 OK` rate ($27.27\%$), but part of its disagreement reduction comes from heavily blurred boxes collapsing onto the same wrong string or an empty prediction (`All10 SameW` rises by $+16.08\text{ pp*}$ vs. Base). Scaling down from $\gamma=1.00$ to $\gamma=0.75$ strongly limits that collapse ($45.45\% \to 32.17\%$ `All10 SameW`).

Comparing against external `CCSR-v2` [14] highlights the difference between global and text-level stability. `CCSR-v2` runs faster at $0.62\text{--}0.71\text{ s}$ per image using $3.87\text{ GiB}$ allocated VRAM, gets strong `RealCE/val` OCR ($61.67\%$ Solv BoxErr), and keeps pixel spread low (`pair_px` $5.30\text{--}5.96$). Yet its text disagreement stays high at $40.92\%$ on `RealCE/val` and $34.14\%$ on `RealSRVal`, whereas `LoRA 3` cuts `RealSRVal` disagreement down to $17.22\%$ at $\gamma=1.00$ ($-16.92\text{ pp*}$) and matches `CCSR-v2` on `RealSRVal` BoxErr and CER at $\gamma=0.75$.

*Table 10: Held-out Solvable category breakdown (`BoxErr / Mean CER` $\downarrow$) for the locked Phase-3 checkpoints ($\gamma=1.00$) on `RealCE/val` and `RealSRVal_crop128`. Categories are non-exclusive: $30$ (`RealCE/val`) and $22$ (`RealSRVal`) alphanumeric boxes belong to both `latin_only` and `numeric_or_date`. Best diffusion score in each column is **bold**; second-best is <u>underlined</u>.*

| Method | `numeric_or_date` | `latin_only` | `border_touching` |
| :--- | :---: | :---: | :---: |
| **(a) `RealCE/val` (Solv-258):** $n=73$, $215$, $73$ boxes | | | |
| Bicubic $\times 4$ | 68.49% / 0.5746 | 62.79% / 0.4286 | 54.79% / 0.3633 |
| Base DoSSR | **68.36% / 0.5758** | **69.53% / 0.4438** | **60.82% / 0.3520** |
| LoRA 1 (`s231`) | 74.11% / 0.6242 | 72.23% / 0.4985 | 61.92% / 0.3898 |
| LoRA 2 (`s231`) | 73.97% / 0.6208 | 71.67% / 0.4946 | 61.64% / 0.3908 |
| LoRA 3 (`s231`) | <u>72.88% / 0.6107</u> | <u>70.47% / 0.4835</u> | <u>61.23% / 0.3793</u> |
| LoRA 3 (`s777`) | 77.26% / 0.6532 | 75.02% / 0.5373 | 66.30% / 0.4202 |
| **(b) `RealSRVal_crop128` (Solv-143):** $n=44$, $121$, $41$ boxes | | | |
| Bicubic $\times 4$ | 79.55% / 0.7955 | 70.25% / 0.6738 | 46.34% / 0.4339 |
| Base DoSSR | **77.95% / 0.7472** | **71.40% / 0.6635** | **45.37% / 0.4088** |
| LoRA 1 (`s231`) | <u>81.14%</u> / 0.7941 | 72.81% / 0.6921 | <u>49.76% / 0.4559</u> |
| LoRA 2 (`s231`) | 81.36% / 0.7994 | 73.14% / 0.6965 | 50.73% / 0.4647 |
| LoRA 3 (`s231`) | <u>81.14% / 0.7875</u> | <u>72.40% / 0.6891</u> | 50.00% / 0.4681 |
| LoRA 3 (`s777`) | 83.86% / 0.8195 | 74.13% / 0.7202 | 52.68% / 0.4833 |

Table 10 breaks down Phase-3 checkpoints ($\gamma=1.00$) by box category, where `LoRA 3` leads all LoRA runs on `numeric_or_date` and `latin_only`. Unmodified `Base DoSSR` still wins at $\gamma=1.00$ because constant-LR updates on $516$ CJK-heavy patches cause mild prior drift and script mismatch on Latin-only held-out sets. Visual crops at $\gamma=1.00$ (Fig. 3) show this clearly: `LoRA 3` fixes vowel errors and date separators where `LoRA 1/2` fail, though thin symbols like `"%"` or faint storefronts still occasionally drift relative to Base DoSSR.

![Qualitative crop (a) sugar](Figures/01_heldout_win_sugar.png)  
*(a) Latin word (`sugar`, `renew_68` box 4): `LoRA 3` recovers `"sugar"` ($\text{CER}=0.00$) vs. `LoRA 1/2` (`"sugen"`/`"sugan"`)*

![Qualitative crop (b) Tools](Figures/02_heldout_win_tools.png)  
*(b) Double-vowel (`Tools`, `renew_96` box 3): `LoRA 3` restores `"Tools"` ($\text{CER}=0.00$) vs. `LoRA 1/2` (`"Teals"`/`"Teols"`)*

![Qualitative crop (c) 2021-12-9](Figures/03_heldout_win_date_2021129.png)  
*(c) Numeric date (`2021-12-9`, `renew_59` box 3): `LoRA 3` preserves delimiters (`"2021-17-9"`, $\text{CER}=0.11$ vs. `LoRA 2` $0.33$)*

![Qualitative crop (d) 22%](Figures/04_heldout_fail_percent_22.png)  
*(d) Symbol failure (`22%`, `renew_3` box 8): `Base DoSSR` keeps `"22%"` ($\text{CER}=0.00$), whereas LoRA distorts `%` to digits*

![Qualitative crop (e) PAFC MALL](Figures/05_heldout_fail_pafc_mall.png)  
*(e) Fine-tuning drift (`PAFC MALL`, `renew_7` box 4): `Base DoSSR` reads `"PAPE MALL"`, while LoRA drifts to `"SU'E MRV."`*

*Figure 3: Same-image, same-seed (`seed=42`) qualitative crops on held-out `RealCE/val` across `HR`, `Bicubic` $\times 4$, `Base DoSSR`, `LoRA 1`, `LoRA 2`, and `LoRA 3 Proposed` (`seed=231`).*

Compute costs on a single NVIDIA L4 GPU appear in Table 11. Two-pass consistency requires no extra allocated VRAM ($8.04\text{ GiB}$ across all LoRA runs) and adds about $0.70\text{ s/step}$ ($3.00\text{ hr}$ vs. $2.60\text{ hr}$ for $2{,}000$ steps), while $\gamma=0.75$ scaling adds zero extra training cost and keeps inference at $5$ steps.

*Table 11: Training and inference compute cost on a single NVIDIA L4 GPU ($22.5\text{ GiB}$ VRAM, FP16, `bs=1`, `ga=4`, $K=2$ noise draws). All LoRA runs adapt $1{,}659{,}904$ parameters ($0.12\%$ of $1.33\text{B}$) with $+0.00\text{ GiB}$ peak allocated VRAM overhead from two-pass backpropagation; post-training $\gamma=0.75$ scaling incurs zero additional training cost.*

| Run / Stage | Steps | Cons. Act. | Peak VRAM (GiB) | Mean / p95 (s/step) | Wall / Inf. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| P2 LoRA 2 ($t\in[0,999]$, `s231`) | 2,000 | 0.0% | 8.04 / 8.52 | 4.74 / 4.79 | 2.63 hr |
| P2 LoRA 3 (wt., $[0,999]$, `s231`) | 2,000 | 49.4% | 8.04 / 8.52 | 5.10 / 5.43 | 2.84 hr |
| LoRA 1 ($t\le 499$, `s231`) | 1,600 | 0.0% | 8.04 / 8.52 | 4.72 / 4.76 | 2.10 hr |
| LoRA 2 ($t\le 499$, `s231`) | 2,000 | 0.0% | 8.04 / 8.52 | 4.68 / 4.72 | 2.60 hr |
| LoRA 2 ($t\le 499$, `s777`) | 2,000 | 0.0% | 8.04 / 8.52 | 4.71 / 4.74 | 2.62 hr |
| LoRA 3 (wt., $t\le 499$, `s231`) | 2,000 | 100.0% | 8.04 / 8.54 | 5.38 / 5.43 | 2.99 hr |
| LoRA 3 Mask ($t\le 499$, `s231`) | 2,000 | 100.0% | 8.04 / 8.54 | 5.41 / 5.47 | 3.00 hr |
| LoRA 3 Mask ($t\le 499$, `s777`) | 1,600 | 100.0% | 8.04 / 8.54 | 5.38 / 5.41 | 2.39 hr |
| 5-Step Inf. (`Base`/`LoRA`) | --- | Mask-free | 7.32 / 8.28 | 1.92 s/img | 1.42 s$^\dagger$ |
| 6-Step Inf. (`CCSR-v2`) | --- | `xformers` | 3.87 / 4.25 | 0.62--0.71$^\ddagger$ | 6 DDPM |

*VRAM: alloc / reserved GiB; $^\dagger$ sampler time (SDPA off); $^\ddagger$ s/img across RealCE/RealSRVal.*

#### Ablation Study

Table 12 separates the effect of each design choice on the $30$-patch internal validation split. First (Q1), gating $\mathcal{L}_{\text{rec}}$ to active steps $t \le 499$ cuts `LoRA 2` Solv-63 BoxErr by $6.98$ percentage points and improves LPIPS. Second (Q2), adding weighted consistency lowers BoxErr and disagreement further, but hurts LPIPS ($0.4188$). Third (Q3), switching to mask-only consistency (`LoRA 3 Mask-Only`, $\lambda=0.2$) gives the best validation BoxErr ($68.25\%$) and CER ($0.4873$) while recovering LPIPS ($0.4072$) and beating all other LoRAs on $\text{PSNR}_Y$ ($17.6738\text{ dB}$), $\text{SSIM}_Y$ ($0.6613$), and `pair_px` ($7.0389$).

*Table 12: Three-question validation ablation ($30$ Real-CE internal val patches, $10$ seeds `42..51`, step $1{,}600$ for `s231`; `wt.` denotes weighted consistency, P2 denotes Phase 2, and $\text{PSNR}_Y$/`pair_px` appear in prose). Best diffusion result is **bold**; second-best is <u>underlined</u>.*

| Configuration | $t$ / $\mathcal{L}_{\text{cons}}$ | Solv-63 BoxErr $\downarrow$ | All-154 BoxErr $\downarrow$ | Solv-63 CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Bicubic $\times 4$ | --- | 55.56% | 80.52% | 0.4184 | --- | 0.5888 |
| Base DoSSR | --- | 69.21% | <u>86.36%</u> | <u>0.4887</u> | **36.90%** | **0.3928** |
| P2 LoRA 2 | $[0,999]$, None | 77.46% | 90.06% | 0.5759 | 50.26% | 0.4091 |
| P2 LoRA 3 (wt.) | $[0,999]$, wt. | 74.13% | 88.64% | 0.5488 | 46.98% | 0.4252 |
| LoRA 1 (unwt.) | $[0,499]$, None | 70.95% | 87.27% | 0.5088 | 44.44% | 0.4010 |
| LoRA 2 (Q1) | $[0,499]$, None | 70.48% | 87.14% | 0.5056 | 44.34% | <u>0.3995</u> |
| LoRA 3 (Q2: wt.) | $[0,499]$, wt. | <u>68.57%</u> | 86.43% | 0.4928 | <u>42.82%</u> | 0.4188 |
| LoRA 3 (Q3: mask) | $[0,499]$, Mask | **68.25%** | **86.30%** | **0.4873** | 43.35% | 0.4072 |

During Gate B calibration ($400$ steps), we tested $\lambda \in \{0.1, 0.2, 0.5\}$ and locked $\lambda=0.2$ (contributing $4.2\%$ of the total loss ratio), because $\lambda=0.5$ degraded LPIPS ($0.4502$) and hurt numeric dates. On `Val-30` categories, `LoRA 3 Mask-Only` led `numeric_or_date` ($70.0\%$ Solv BoxErr vs. Base $72.1\%$), `border_touching` ($75.2\%$ vs. $79.3\%$), and `cjk_signage` ($72.6\%$ vs. $75.4\%$). Validation curves in Fig. 4 also show late-step overshoot under constant LR, arriving at step $1{,}600$ on `seed=231` and step $1{,}200$ on `seed=777`.

- [Validation curves: OCR BoxErr & CER](Figures/phase3_curve1_ocr_boxerr_cer.pdf)
- [Validation curves: Seed Disagreement & LPIPS](Figures/phase3_curve2_disag_lpips.pdf)

*Figure 4: Phase-3 internal validation trajectories ($t \le 499$, $30$ patches, $10$ seeds). `LoRA 3 Mask-Only` (`s231`) peaks at step $1{,}600$ with lower BoxErr and CER than all baselines, while `Base DoSSR` keeps lower LPIPS; dashed `s777` shows earlier overshoot.*

#### Post-Training Residual Scaling and Cosine-LR Diagnostics

We used the script-balanced `Bal-60` internal cohort ($60$ scenes, zero train or held-out overlap) to study two ways of fixing constant-LR drift and seed variance (Table 13). First, scaling the trained `LoRA 3` (`s231 st1600`) residual weights at test time across $\gamma \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ produces a smooth U-shaped curve. Setting $\gamma=0.75$ gives the lowest BoxErr ($68.28\%$ Solv-87) and beats Base DoSSR ($70.69\%$) while improving LPIPS, $\text{PSNR}_Y$, $\text{SSIM}_Y$, and `pair_px` with zero retraining.

Second, training with cosine LR decay ($100$-step warmup, weight decay $0.01$, $\text{lr}=5\times 10^{-5}\to 10^{-6}$) removes both late-stage overshoot and variance between training seeds: the gap between `s231` and `s777` shrinks from $4.85\text{ pp}$ to $0.11\text{ pp}$ ($76.67\%$ vs. $76.78\%$ at `st1200`) while keeping `LoRA 3` ahead of `LoRA 2` by roughly $3\text{ pp}$. Because starting at $5\times 10^{-5}$ decays too early to match the peak OCR accuracy of constant $10^{-4}$, we kept constant $10^{-4}$ plus $\gamma=0.75$ for our main runs and flag higher-peak cosine schedules as an immediate next step.

*Table 13: Post-training residual scaling ($\gamma$) and Cosine-LR seed-stability diagnostics on the balanced `Bal-60` internal cohort ($60$ scenes, $220$ all / $87$ Solv boxes, $10$ seeds). Best value in each sub-block is **bold**; second-best is <u>underlined</u>.*

| Variant / Scale | All-220 BoxErr $\downarrow$ | Solv-87 BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | `pair_px` $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a) Zero-training inference residual scaling (`LoRA 3 s231 st1600`)** | | | | | | |
| $\gamma = 0.00$ (`Base DoSSR`) | 88.00% | 70.69% | 0.5418 | **32.80%** | 0.4226 | 7.503 |
| $\gamma = 0.25$ | 87.73% | 70.00% | <u>0.5347</u> | 34.66% | 0.4201 | 7.366 |
| $\gamma = 0.50$ | <u>87.45%</u> | <u>69.08%</u> | **0.5317** | 34.18% | **0.4193** | 7.318 |
| $\gamma = 0.75$ (selected) | **87.18%** | **68.28%** | 0.5337 | <u>34.05%</u> | <u>0.4199</u> | <u>7.215</u> |
| $\gamma = 1.00$ (full Phase-3) | 87.50% | 69.20% | 0.5495 | 34.15% | 0.4309 | **6.984** |
| **(b) Cosine-LR + warmup + WD ($5\times 10^{-5}\to 10^{-6}$, $2{,}000$ steps)** | | | | | | |
| `LoRA 2 cos` (`s231 st1200`) | 91.55% | 79.66% | 0.6257 | 42.58% | **0.4346** | 9.233 |
| `LoRA 3 cos` (`s231 st1200`) | **90.41%** | **76.67%** | **0.6118** | 40.77% | <u>0.4383</u> | 7.361 |
| `LoRA 3 cos` (`s777 st1200`) | **90.41%** | <u>76.78%</u> | <u>0.6151</u> | **36.91%** | 0.4477 | **7.099** |
| `LoRA 3 cos` (`s231 st2000`) | <u>90.59%</u> | 77.13% | 0.6190 | <u>38.62%</u> | 0.4483 | <u>7.136</u> |
| `LoRA 3 cos` (`s777 st2000`) | <u>90.59%</u> | 77.24% | 0.6194 | 38.72% | 0.4502 | 7.220 |

---

## 5. Conclusion

Our schedule audit shows that DoSSR's `trunc_12` shift curve drops HR target signal to zero for all $t \ge 500$. Restricting LoRA training to $t \le 499$ and adding a strictly text-masked cross-noise consistency loss consistently improves character accuracy and seed stability over unweighted and text-weighted LoRA baselines. Through two-pass chain-rule backpropagation, this requires $+0.00\text{ GiB}$ of extra GPU memory during training and preserves DoSSR's fast 5-step mask-free inference.

Under matched post-training residual scaling ($\gamma=0.75$, selected on the internal `Bal-60` split), `LoRA 3` outperforms `LoRA 1` and `LoRA 2` across both training seeds (`s231` and `s777`) on held-out `RealCE/val`, while matching Base DoSSR's perceptual quality ($0.3425$ vs. $0.3408$ LPIPS) and reaching the best DoSSR BoxErr ($66.94\%$) and disagreement ($43.88\%$). On cross-dataset `RealSRVal_crop128`, $\gamma=0.75$ removes the BoxErr gap against Base DoSSR while reducing seed disagreement by $9.36$ percentage points.

At the same time, our stability-mode breakdown points out a clear boundary: while in-domain gains increase exact 10-seed accuracy, out-of-domain disagreement drops partly because heavily blurred text collapses onto identical wrong or empty predictions. Finally, benchmarking `CCSR-v2` ($3.87\text{ GiB}$ allocated VRAM, $0.62\text{--}0.71\text{ s/img}$) confirms that low whole-image pixel variance alone leaves substantial text disagreement ($40.92\%$ / $34.14\%$), whereas $0.12\%$ `LoRA 3` halves `RealSRVal` disagreement relative to `CCSR-v2`. Future work should combine a higher-peak cosine learning-rate schedule to remove seed variance, balanced bilingual training data, and direct comparisons with dual-decoder methods such as TADiSR.

---

## References

1. Cai, J., Zeng, H., Yong, H., Cao, Z., Zhang, L.: Toward real-world single image super-resolution: A new benchmark and a new model. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 3086--3095 (2019).
2. Cui, Q., Liu, Y., Zhang, X., Bao, Q., Liao, Q., Tian, L., Liu, Z., Wang, Z., Barsoum, E.: Taming diffusion prior for image super-resolution with domain shift SDEs. In: Advances in Neural Information Processing Systems (NeurIPS) (2024), arXiv:2409.17778.
3. Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W.: LoRA: Low-rank adaptation of large language models. In: International Conference on Learning Representations (ICLR) (2022).
4. Hu, Q., Fan, L., Luo, Y., Yu, Y., Guo, X., Fan, Q.: Text-aware real-world image super-resolution via diffusion model with joint segmentation decoders. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 38, pp. 61522--61543 (2025).
5. Jiang, L., Guo, Y., Xu, B., Pan, H., Cao, J., Li, W., Chen, J.: Restabilizing diffusion models with predictive noise fusion strategy for image super-resolution. In: Proceedings of the AAAI Conference on Artificial Intelligence, vol. 39, pp. 4021--4029 (2025).
6. Krizhevsky, A., Sutskever, I., Hinton, G.E.: ImageNet classification with deep convolutional neural networks. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 25, pp. 1097--1105. Curran Associates, Inc. (2012).
7. Lin, X., He, J., Chen, Z., Lyu, Z., Dai, B., Yu, F., Ouyang, W., Qiao, Y., Dong, C.: DiffBIR: Toward blind image restoration with generative diffusion prior. In: Computer Vision -- ECCV 2024, pp. 430--448. LNCS, Springer (2024).
8. Loshchilov, I., Hutter, F.: Decoupled weight decay regularization. In: International Conference on Learning Representations (ICLR) (2019), https://openreview.net/forum?id=Bkg6RiCqY7.
9. Ma, J., Liang, Z., Xiang, W., Yang, X., Zhang, L.: A benchmark for Chinese-English scene text image super-resolution. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 19452--19461 (2023).
10. Ma, J., Liang, Z., Zhang, L.: A text attention network for spatial deformation robust scene text image super-resolution. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 5911--5920 (2022).
11. RapidAI Team: RapidOCR: OCR toolbox. https://github.com/RapidAI/RapidOCR (2021).
12. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., Ommer, B.: High-resolution image synthesis with latent diffusion models. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10684--10695 (2022).
13. Stability AI: Stable Diffusion v2.1. https://github.com/Stability-AI/stablediffusion (2022).
14. Sun, L., Wu, R., Liang, J., Zhang, Z., Yong, H., Zhang, L.: Improving the stability and efficiency of diffusion models for content consistent super-resolution. arXiv preprint arXiv:2401.00877 (2024).
15. Wang, J., Yue, Z., Zhou, S., Chan, K.C.K., Loy, C.C.: Exploiting diffusion prior for real-world image super-resolution. International Journal of Computer Vision **132**(12), 5929--5949 (2024).
16. Wang, W., Xie, E., Liu, X., Wang, W., Liang, D., Shen, C., Bai, X.: Scene text image super-resolution in the wild. In: Computer Vision -- ECCV 2020, LNCS, vol. 12355, pp. 650--666. Springer (2020).
17. Wang, X., Xie, L., Dong, C., Shan, Y.: Real-ESRGAN: Training real-world blind super-resolution with pure synthetic data. In: Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops (ICCVW), pp. 1905--1914 (2021).
18. Wang, Z., Bovik, A.C., Sheikh, H.R., Simoncelli, E.P.: Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing **13**(4), 600--612 (2004).
19. Wu, R., Yang, T., Sun, L., Zhang, Z., Li, S., Zhang, L.: SeeSR: Towards semantics-aware real-world image super-resolution. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 25456--25467 (2024).
20. Zhang, L., Rao, A., Agrawala, M.: Adding conditional control to text-to-image diffusion models. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 3836--3847 (2023).
21. Zhang, R., Isola, P., Efros, A.A., Shechtman, E., Wang, O.: The unreasonable effectiveness of deep features as a perceptual metric. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 586--595 (2018).
