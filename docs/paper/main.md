# Text-Region Cross-Noise Consistency LoRA for Seed-Robust Real-World Super-Resolution

**Authors:** Nguyen-Anh Hoang<sup>1,2</sup>, Gia-Han Huynh-Tran<sup>1,2</sup>, Quang-Minh Ho<sup>1,2</sup>, Phan-Minh-Nhat Nguyen<sup>1,2</sup>, Trong-Thuan Nguyen<sup>1,2</sup>

<sup>1</sup> Faculty of Information Technology, University of Science, Ho Chi Minh City, Vietnam  
<sup>2</sup> Vietnam National University, Ho Chi Minh City, Vietnam  
**Contact:** `{hnanh2540,htghan2524,hqminh2512,npmnhat2523}@apcs.fitus.edu.vn`, `ntthuan@ailab.hcmus.edu.vn`

---

## Abstract

Pretrained diffusion super-resolution models such as DoSSR (Domain-Shift Super-Resolution, a five-step restoration framework) generate sharp textures, yet scene text remains sensitive to random initialization seeds. We test whether enforcing cross-noise prediction consistency strictly inside annotated text regions during Low-Rank Adaptation (LoRA) reduces character errors and cross-seed instability while keeping five-step mask-free inference unchanged. Auditing DoSSR's domain-shift schedule shows half of uniform training timesteps carry zero high-resolution signal and are never sampled at inference; gating fine-tuning to active timesteps cuts validation solvable box error by $6.98$ percentage points. Combining full-image supervision with a strictly text-masked consistency loss over two sequential noise draws adds zero peak GPU memory ($8.04\text{ GiB}$) while accessing masks only during training.

Under $10$-seed evaluation with scene-clustered $95\%$ bootstrap confidence intervals across two independent training seeds (`s231` and `s777`), our adapter significantly outperforms unweighted and text-weighted LoRA baselines on held-out Real-CE ($300$ pairs) across box error, character error rate, cross-seed Optical Character Recognition (OCR) disagreement, and pixel stability, and halves solvable disagreement vs. unmodified DoSSR on cross-dataset RealSRVal ($100$ pairs: $17.22\%$ vs. $33.01\%$). Crucially, under matched post-training inference residual scaling ($\gamma=0.75$, selected strictly on internal validation cohort `Bal-60` with zero held-out overlap), `LoRA 3` eliminates fine-tuning drift on Real-CE ($66.94\%$ vs. $67.60\%$ DoSSR solvable box error, matched perceptual distance, lowest disagreement $43.88\%$) while retaining significant matched-scale wins over `LoRA 2` across both seeds (`s231`: $-1.67\text{ pp*}$ solvable box error, $-3.26\text{ pp*}$ disagreement; `s777`: $-1.63\text{ pp*}$, $-1.23\text{ pp*}$, $+2.71\text{ pp*}$ all-$10$-seed exact hits) and cutting RealSRVal disagreement by $-9.36\text{ pp*}$ vs. Base DoSSR (though stability-mode decomposition shows part of the out-of-domain disagreement drop reflects consistent-wrong collapse). Against the external $6$-step ControlNet baseline `CCSR-v2` ($3.87\text{ GiB}$ peak VRAM, $0.62\text{--}0.71\text{ s/img}$), low whole-image variance (`pair_px` $5.30\text{--}5.96$) still leaves $40.92\%$ (Real-CE) and $34.14\%$ (RealSRVal) solvable disagreement, whereas our lightweight $0.12\%$ `LoRA 3` cuts RealSRVal disagreement to $17.22\%$ ($-16.92\text{ pp*}$).

**Keywords:** Real-world super-resolution · Scene text restoration · Diffusion seed stability · Low-Rank Adaptation · Cross-noise consistency

---

## 1. Introduction

### 1.1 Problem Statement

**Definition.** Real-world $4\times$ scene-text super-resolution (SR) reconstructs a sharp $512\times 512\times 3$ high-resolution (HR) image $\hat{I}_{\text{SR}}$ from a naturally degraded $128\times 128\times 3$ low-resolution (LR) input $I_{\text{LR}}$ under unknown camera blur, noise, and compression. Inside ground-truth text boxes $\{B_i\}_{i=1}^{N}$, a stochastic diffusion generator $G_\theta(I_{\text{LR}}, \epsilon)$ must minimize character recognition errors against transcripts $y_i$ and output disagreement across random noise draws $\epsilon_1, \dots, \epsilon_K \sim \mathcal{N}(0, I)$ (Fig. 1).

| (a) LR ($4\times$ bicubic) | (b) Base seed 46 | (c) Base seed 48 | (d) HR ground truth |
| :---: | :---: | :---: | :---: |
| ![LR eduroam](Figures/fig1_lr_eduroam.png) | ![Seed 46 eduroam](Figures/fig1_seed46_eduroam.png) | ![Seed 48 eduroam](Figures/fig1_seed48_eduroam.png) | ![HR eduroam](Figures/fig1_hr_eduroam.png) |
| Input ($128^2 \to 512^2$) | `"adaromd"` (CER $0.57$) | `"odoroem"` (CER $0.43$) | Target: `"eduroam"` |

*Figure 1: Problem formulation on a real sample from `RealSRVal_crop128` (`Canon_001_LR4`, cropped around target `"eduroam"`): from the exact same LR input (a), frozen 5-step Base DoSSR under seeds 46 and 48---two of the $10$ fixed evaluation seeds ($42\text{--}51$), chosen as an illustrative example of cross-seed character divergence---reconstructs equally sharp strokes (b, c) that RapidOCR reads as conflicting strings, motivating text-region cross-seed consistency training.*

**Applications.** Reliable real-world scene-text SR is vital for document and signboard digitization, assistive reading interfaces, mobile street-sign and license-plate enhancement, automated retail indexing, and historical archive preservation, where altering even one character or digit (such as dates, prices, or house numbers) invalidates downstream utility.

**Challenges.** Scene-text diffusion SR poses three domain-specific challenges beyond generic image restoration. First, stochastic noise initialization triggers character-level hallucinations: two runs of the same $128^2$ crop under different random seeds can generate equally crisp edges that read as contradictory letters. Second, whole-image distortion and perceptual metrics (Peak Signal-to-Noise Ratio, PSNR; Structural Similarity Index, SSIM; Learned Perceptual Image Patch Similarity, LPIPS) poorly reflect character legibility because text covers only $18.6\%$ of Real-CE latent patches, so single-glyph stroke distortions barely affect global averages. Third, polygon masks are available during offline paired training, whereas deployment receives unannotated LR inputs and cannot assume test-time detection.

### 1.2 Research Scope

We study a single controlled scientific question: *Does strictly text-masked cross-noise consistency during parameter-efficient LoRA fine-tuning reduce character error and cross-seed Optical Character Recognition (OCR) disagreement without degrading perceptual quality?* Experiments enforce four explicit constraints: (1) preserving frozen DoSSR's [2] 5-step `SpacedSampler` and empty-prompt inference interface; (2) accessing HR targets and text boxes strictly in training losses, leaving inference mask-free; (3) running FP16 rank-8 LoRA ($1.66\text{M}$ trainable params, constant $\text{lr}=10^{-4}$) on one NVIDIA L4 GPU ($22.5\text{ GiB}$ video RAM, VRAM) over a scene-disjoint $516$-pair Real-CE [9] split; and (4) deferring decoder edits, prompt conditioning, from-scratch training, and user studies to future work.

### 1.3 Contributions

Our contributions are:

1. **Schedule Audit and Active Gating ($t \le 499$):** We derive from DoSSR's `trunc_12` schedule that $1-\eta_t \equiv 0$ for all $t \ge 500$, stripping HR signal from half of uniform steps; gating $\mathcal{L}_{\text{rec}}$ to $t \le 499$ cuts internal validation solvable BoxErr by $6.98\text{ pp}$ ($77.46\% \to 70.48\%$).
2. **Memory-Neutral Text-Mask Consistency:** $\mathcal{L}_{\text{cons}}^{\text{mask}}$ normalizes strictly over training-only text masks ($M_{\text{lat}}=1$) via sequential two-pass backward verified in FP32 ($1.93\times 10^{-7}$ max diff across $1.66\text{M}$ params) with $+0.00\text{ GiB}$ VRAM overhead.
3. **Leak-Free Multi-Baseline Evaluation:** On untouched `RealCE/val` ($300$ pairs), our LoRA beats unweighted and text-weighted LoRAs ($2{,}000$-resample scene-clustered CIs), eliminates prior drift via inference residual scaling ($\gamma=0.75$: $66.94\%$ vs. $67.60\%$ `Base DoSSR` solvable BoxErr), and halves solvable disagreement vs. both `Base DoSSR` and external `CCSR-v2` on `RealSRVal_crop128` ($100$ pairs: $17.22\%$ vs. $33.01\%$ and $34.14\%$).

---

## 2. Literature Review

### 2.1 Real-World Image Super-Resolution with Diffusion Priors

Classical blind SR models such as Real-ESRGAN [17] train CNN or GAN backbones on synthetic high-order degradations, achieving fast single-pass inference and high PSNR/SSIM, yet often over-smoothing or producing ringing artifacts on degraded text strokes. To leverage richer generative priors, Latent Diffusion Models (LDMs) [12] paired with ControlNet spatial conditioning [20] enabled diffusion-based real-world SR: StableSR [15] injects time-aware feature wrapping inside frozen Stable Diffusion, DiffBIR [7] decouples blind degradation removal from generative synthesis, and SeeSR [19] integrates semantic degradation-aware prompts. However, multi-step diffusion SR typically requires 50--200 sampling steps, incurring high latency. DoSSR [2] bridges pre-restored LR latents and HR latents via domain-shift stochastic differential equations and a `trunc_12` interpolation schedule, achieving $4\times$ restoration in $5$ steps without character-level or cross-seed objectives.

### 2.2 Output Stability and Seed Sensitivity in Diffusion SR

Because diffusion SR starts from random Gaussian noise, different seeds produce distinct high-frequency stroke realizations---undesirable when preserving exact character identities. CCSR [14] improves content stability by pairing non-uniform timestep diffusion schedules with deterministic adversarial GAN-tuned VAE decoder fine-tuning across $1\text{--}6$ sampling steps. PNFS [5] trains an auxiliary discrepancy predictor from LR images and initial noise to probabilistically score and fuse favorable candidate noises before sampling. Both reduce whole-image structural variance via VAE decoder/schedule changes [14] or multi-noise test-time candidate selection [5], rather than isolating scene-text consistency inside single-pass 5-step DoSSR LoRA adaptation.

### 2.3 Scene-Text Super-Resolution and Parameter-Efficient Adaptation

TextZoom [16] established cropped English scene-text SR benchmarking across focal lengths, and Real-CE [9] introduced paired Chinese--English smartphone street scenes with polygon boxes, exposing severe OCR degradation on dense, small-scale multi-line signage. On cropped benchmarks, TATT [10] integrates a global text prior with transformer-based attention and spatial deformation refinement to recover distorted character strokes. Recently, TADiSR [4] combined LoRA [3] cross-attention with interacting SR and text-segmentation decoders trained jointly on synthetic FTSR and filtered Real-CE pairs, altering the diffusion decoder architecture.

**Research Gap.** Taken together (Table 1), CCSR [14] and PNFS [5] stabilize whole-image structure via decoder edits or test-time noise fusion, while TATT [10] assumes isolated word crops and TADiSR [4] adds joint segmentation branches trained on external synthetic data. Whether lightweight LoRA paired solely with training-only text-masked cross-noise consistency improves OCR accuracy and seed stability on an unmodified 5-step mask-free DoSSR backbone remains an open empirical question.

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

We adopt frozen pretrained DoSSR [2] (Stable Diffusion 2.1 [12, 13], ControlNet [20], and Real-ESRNet [17]; $\sim 1{,}330\text{M}$ parameters) and add three training-only components: rank-$8$ LoRA attention adapters, active-timestep gating ($t \le 499$), and a text-masked cross-noise consistency loss $\mathcal{L}_{\text{cons}}^{\text{mask}}$. As summarized in Fig. 2 and Table 2, HR targets and bounding masks supervise training losses solely. Validation and held-out inference stay identical to Base DoSSR, consuming only an unannotated $128^2$ LR image in $5$ steps.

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

*Figure 2: Overall system framework separating adopted frozen DoSSR [2] modules from our training-time LoRA, active-$t$ gating, and strictly masked consistency modules.*

*Table 2: Input and supervision contract strictly separating training from mask-free deployment.*

| Phase | Inputs Received | HR / Text Box Usage | Sampling / Objective |
| :--- | :--- | :--- | :--- |
| Training (`LoRA 1/2/3`) | LR ($128^2$), HR ($512^2$), HR boxes $\to M_{\text{lat}}$, prompt `""` | **Yes** (loss weighting / masking only) | Two noise draws ($\epsilon_a,\epsilon_b$), two-pass backward |
| Inference (Val & Held-Out) | LR image only ($128^2$), prompt `""` | **No** (zero HR or box info at test time) | Single-pass 5-step `SpacedSampler` ($499\to 100$) |

### 3.2 Methodological Details

**Adopted DoSSR Forward Model and `trunc_12` Schedule Audit.** The backbone takes as *input* an HR target normalized to $[-1,1]$ ($x_0 = 0.18215\,E(\text{HR}) \in \mathbb{R}^{B\times 4\times 64\times 64}$), a bicubically upsampled $512\times 512$ LR image normalized to $[0,1]$ ($\hat{x}_{\text{LR}} = 0.18215\,E_{\text{cond}}(\text{RealESRNet}(\text{LR})) \in \mathbb{R}^{B\times 4\times 64\times 64}$), an empty CLIP embedding $c$, discrete timestep $t$, and noise $\epsilon \sim \mathcal{N}(0,I)$, outputting the one-step clean latent estimate $\hat{x}_0(\epsilon)$ via DoSSR's [2] `predict_x0_out_mix`:

$$x_{\text{rect}}(t) = \eta_t\,\hat{x}_{\text{LR}} + (1 - \eta_t)\,x_0 \qquad (1)$$

$$x_t(\epsilon) = \sqrt{\bar{\alpha}_t}\,x_{\text{rect}}(t) + \sqrt{1 - \bar{\alpha}_t}\,\epsilon \qquad (2)$$

$$\hat{x}_0(\epsilon) = \frac{1}{\sqrt{\bar{\alpha}_t}}\,x_t(\epsilon) - \sqrt{\frac{1}{\bar{\alpha}_t} - 1}\;\hat{\epsilon}_\theta\!\left(x_t(\epsilon), t, c\right) \qquad (3)$$

The *rationale* for active-$t$ gating follows directly from DoSSR's `trunc_12` shift schedule ($T=1000$, $t_1=500$). For $t \in [0, 499]$, $\eta_t = \frac{1}{2}(1-\cos(\pi s_t))$ over the 500-point grid $s_t \in [0.001, 0.999]$, whereas for all $t \in [500, 999]$, $\eta_t \equiv 1.0$ ($1-\eta_t \equiv 0$, Table 3). On $t \ge 500$, the forward state collapses to $x_{\text{rect}}(t) = \hat{x}_{\text{LR}}$, stripping $x_t$ of all HR target signal while training divides only by $\sqrt{\bar{\alpha}_t} \ge 0.0683$ without crashing. Conversely, DoSSR's 5-step `SpacedSampler` visits strictly $t \in \{499, 399, 299, 200, 100\}$. Sampling $t \sim \mathcal{U}\{0,\dots,499\}$ therefore aligns gradients exclusively with HR-supervised inference steps.

*Table 3: Exact `trunc_12` shift and noise schedule values recomputed in float64 from DoSSR source. For $t \ge 500$, $1-\eta_t \equiv 0$ so HR signal vanishes and the 5-step sampler never visits those steps.*

| $t$ | $0$ | $100$ | $200$ | $299$ | $399$ | $499$ | $500$ | $999$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $1-\eta_t$ | $1.0000$ | $0.9036$ | $0.6530$ | $0.3470$ | $0.0964$ | $0.0000^\dagger$ | $0.0000$ | $0.0000$ |
| $\sqrt{\bar{\alpha}_t}$ | $0.9996$ | $0.9456$ | $0.8682$ | $0.7695$ | $0.6528$ | $0.5269$ | $0.5257$ | $0.0683$ |

*$^\dagger$Exact float64 value: $2.47\times 10^{-6}$ ($s_{499}=0.999$).*

**LoRA Adapter Injection (Our Modification).** For any frozen linear projection $W_0 \in \mathbb{R}^{d_{\text{out}}\times d_{\text{in}}}$ with hidden *input* $h \in \mathbb{R}^{B\times L\times d_{\text{in}}}$, `LoRALinear` [3] yields *output* $h' = W_0 h + \frac{\alpha}{r} B A h$ ($r=8$, $\alpha=16$, zero dropout, $A$ Kaiming-initialized, $B=\mathbf{0}$). Adapters attach specifically to `.to_q`, `.to_k`, `.to_v`, and `.to_out.0` attention projections inside `control_model` and UNet `output_blocks`, adding $1{,}659{,}904$ trainable parameters ($256$ tensors; $0.12\%$ of $1{,}330\text{M}$ total parameters) while leaving convolutional residual blocks and MLPs untouched. The *rationale* is two-fold: DoSSR executes UNet input and middle blocks under `torch.no_grad` (restricting backpropagation solely to `control_model` and `output_blocks`), while $B=\mathbf{0}$ guarantees bit-exact functional equivalence to frozen Base DoSSR at optimization step $0$.

**Training-Only HR Text Mask Construction.** To isolate text strokes during optimization without test-time detection, HR polygon boxes $\{(x_i,y_i,w_i,h_i)\}$ (*input*) on each $512^2$ crop are rasterized into $M_{\text{HR}} \in \{0,1\}^{B\times 1\times 512\times 512}$ and downsampled via $8\times 8$ `adaptive_max_pool2d` into latent mask $M_{\text{lat}} \in \{0,1\}^{B\times 1\times 64\times 64}$ (*output*). Unlike average pooling, max-pooling retains $M_{\text{lat}}=1$ wherever any thin character stroke falls inside an $8\times 8$ stride.

### 3.3 Learning Objectives and Optimization

**Reconstruction and Consistency Losses.** Given a minibatch $(x_0, \hat{x}_{\text{LR}}, M_{\text{lat}})$, one shared active timestep $t \sim \mathcal{U}\{0,\dots,499\}$ (versus full-range $t \in [0,999]$ in Phase 2), and two independent Gaussian noises $\epsilon_a, \epsilon_b \sim \mathcal{N}(0,I)$, the backbone predicts two denoised clean latents $\hat{x}_0^{(a)}, \hat{x}_0^{(b)} \in \mathbb{R}^{B\times 4\times 64\times 64}$ (*inputs*) for scalar training losses (*outputs*). Using spatial weight map $w_{\text{rec}} = 1 + (\alpha_{\text{text}}-1)M_{\text{lat}}$ ($\alpha_{\text{text}}=1$ for unweighted `LoRA 1`; $\alpha_{\text{text}}=5$ for `LoRA 2/3`), full-image HR supervision is:

$$\mathcal{L}_{\text{rec}} = \frac{1}{2}\Big(\big\|w_{\text{rec}} \odot (\hat{x}_0^{(a)} - x_0)\big\|_1 + \big\|w_{\text{rec}} \odot (\hat{x}_0^{(b)} - x_0)\big\|_1\Big) \qquad (4)$$

To suppress cross-noise stroke drift inside text boxes without blurring background details, we compare two penalties inside $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}$:

$$\mathcal{L}_{\text{cons}}^{\text{wt}} = \big\|w_{\text{cons}} \odot (\hat{x}_0^{(a)} - \hat{x}_0^{(b)})\big\|_1, \qquad w_{\text{cons}} = 1 + 4\,M_{\text{lat}} \qquad (5)$$

$$\mathcal{L}_{\text{cons}}^{\text{mask}} = \frac{\sum_{n,c,h,w} M_{\text{lat}}^{(n,1,h,w)}\,\big|\hat{x}_0^{(a)} - \hat{x}_0^{(b)}\big|_{(n,c,h,w)}}{C \sum_{n,h,w} M_{\text{lat}}^{(n,1,h,w)} + \varepsilon} \qquad (6)$$

where $\mathcal{L}_{\text{cons}}^{\text{wt}}$ defines `LoRA 3 (weighted cons.)` and $M_{\text{lat}}$ broadcasts across $C=4$ channels in $\mathcal{L}_{\text{cons}}^{\text{mask}}$ (returning $0$ if no text is active). The *rationale* for $\mathcal{L}_{\text{cons}}^{\text{mask}}$ over $\mathcal{L}_{\text{cons}}^{\text{wt}}$ is two-fold: (1) background consistency in $\mathcal{L}_{\text{cons}}^{\text{wt}}$ pulls non-text textures toward the cross-seed conditional mean, worsening LPIPS; and (2) normalizing strictly by active text elements ($18.56\%$ of Real-CE train crops) stabilizes $\lambda_{\text{cons}}$ scaling against $\mathcal{L}_{\text{rec}}$.

**Memory-Neutral Two-Pass Chain-Rule Backward.** Retaining both computation graphs simultaneously would double activation memory on a $22.5\text{ GiB}$ L4 GPU. Algorithm 1 (`run_two_noise_step`) decouples the gradient $\nabla_\theta \mathcal{L}_{\text{total}}$ (*output*) over $(x_0, \hat{x}_{\text{LR}}, M_{\text{lat}})$ and $\theta$ (*input*) via exact chain-rule decomposition using detached references $\tilde{x}_0^{(a)}, \tilde{x}_0^{(b)}$ under deterministic forward passes (`eval` mode, zero dropout). In FP32 verification against joint backpropagation, two-pass gradients match to $0.00$ and $1.49\times 10^{-8}$ max abs. diff on CPU toy checks (`ga=1, 4`; $\lambda=0.2$) and $1.93\times 10^{-7}$ max abs. diff ($2.08\times 10^{-5}$ rel. $L_2$) across all $1{,}659{,}904$ `ControlLDM` LoRA parameters ($\lambda=0.1$), while all training executes under FP16 autocast with `GradScaler` at $8.04\text{ GiB}$ peak allocated VRAM ($+0.00\text{ GiB}$ overhead).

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

We use two real-world paired SR benchmarks (Table 4):

- **Real-CE** [9] provides bilingual street-scene pairs with polygon annotations. Each of the $645$ `RealCE/train` pairs corresponds to a distinct scene ID ($1$ pair per scene), split scene-disjointly ($80/20$) into $516$ training scenes/pairs and $129$ internal validation scenes/pairs, from which we select a $30$-scene text-rich validation cohort ($154$ all / $63$ HR-solvable boxes, `Solv` hereafter). Whereas internal validation contains dense Chinese--Japanese--Korean text (`cjk_signage`, $35/63$ `Solv`), untouched held-out `RealCE/val` ($300$ pairs; $754$ all / $258$ `Solv` across $237$ / $100$ scenes) is Latin-dominated ($215/258$ `latin_only`, $83.3\%$; $0$ solvable `cjk_signage`).
- **RealSRVal_crop128** (from StableSR [15], derived from RealSR [1]) contains $100$ real $128^2\to 512^2$ camera pairs ($50$ Canon, $50$ Nikon), manually annotated with $25$ text-positive scenes ($193$ readable / $143$ `Solv` boxes across $20$ scenes; $0$ `cjk_signage`) for cross-dataset evaluation.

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

**Metrics.** Using RapidOCR [11] (`--rec-only --rotate-vertical --upscale 2`) over $K=10$ fixed seeds ($42\text{--}51$), we evaluate `All` boxes and the `HR-solvable` subset (clean HR boxes read with zero error):

1. **Box Error Rate ($\text{BoxErr} \downarrow$, primary):** $\frac{1}{NK}\sum_{b,k}\mathbf{1}(\hat{T}_k(b) \ne y_b)$ on normalized transcripts.
2. **Mean Character Error Rate ($\text{CER} \downarrow$):** Box-weighted edit distance $\frac{1}{NK}\sum_{b,k} \text{edit}(\hat{T}_k(b), y_b) / |y_b|$.
3. **Cross-Seed OCR Disagreement ($\text{Disag} \downarrow$) and Stability Modes:** Pairwise disagreement across $\binom{10}{2}=45$ seed pairs, $\frac{1}{N}\sum_{b}\frac{1}{45}\sum_{i<j}\mathbf{1}(\hat{T}_i(b)\ne \hat{T}_j(b))$. To distinguish genuine stabilization from collapsing onto identical misreadings, we also report the *all-$10$-seed exact-correct rate* (`All10 OK` $\uparrow$), *all-$10$-seed unanimous-wrong rate* (`All10 SameW`), and *empty-OCR rate* (`Empty OCR` $\downarrow$).
4. **Whole-Patch Fidelity and Spread:** LPIPS ($\downarrow$, AlexNet [6, 21]), $\text{PSNR}_Y$ ($\uparrow$, BT.601), $\text{SSIM}_Y$ ($\uparrow$ [18]), cross-seed pixel L1 spread `pair_px` ($\downarrow$, $0\text{--}255$), and `pair_lpips` ($\downarrow$).

**Baselines and Statistical Testing.** We compare `Base DoSSR` (step 0), unweighted `LoRA 1` ($\alpha_{\text{text}}=1, \lambda=0$), text-weighted `LoRA 2` ($\alpha_{\text{text}}=5, \lambda=0$), and `LoRA 3 Proposed` ($\alpha_{\text{text}}=5$, mask-only $\lambda=0.2$) both at full residual scale ($\gamma=1.00$) and under matched post-training inference scaling ($\gamma=0.75$), alongside `Bicubic` $\times 4$, `HR Ceiling`, and the external $6$-step ControlNet baseline `CCSR-v2` [14] (run inside an isolated Python $3.10$ / PyTorch $2.2.2$ / `diffusers` $0.21.4$ environment under identical $10$ seeds and evaluation scripts). All LoRA runs are evaluated across both training seeds (`seed=231` and independent `seed=777` for `LoRA 2` and `LoRA 3`) under identical batch order, $t \le 499$, and 5-step mask-free inference over seeds $42\text{--}51$. Significance uses $2{,}000$-resample scene-clustered paired $95\%$ bootstrap CIs; all hyperparameter choices and inference residual scaling ($\gamma=0.75$) were locked strictly on internal validation splits (`Real-CE Int. Val` and `Bal-60`, zero scene overlap with `RealCE/val` or `RealSRVal_crop128`) prior to one-shot held-out evaluation.

### 4.3 Experimental Settings

Table 5 summarizes hardware, preprocessing, and training settings on NVIDIA L4 GPUs ($22.5\text{ GiB}$ VRAM). Each training pair uses deterministic $512^2$ HR crops (fixed seed-indexed cropping when larger, normalized via $\text{HR}/127.5 - 1 \in [-1,1]$) and aligned $128^2$ LR patches bicubically resized to $512^2$ in $[0,1]$, with zero random flips, rotations, or color augmentations to preserve box alignment. We optimize with AdamW [8] ($\text{lr}=10^{-4}$, `weight_decay=0.0`, $\beta=(0.9,0.999)$, $\epsilon=10^{-8}$) under FP16 `GradScaler` mixed precision and gradient clipping at $1.0$.

All LoRAs (`LoRA 1/2/3`) use identical $K=2$ noise draws and two-pass backpropagation ($\lambda_{\text{cons}}=0$ for `LoRA 1/2`), isolating consistency under matched compute. Checkpoints were saved every $400$ optimizer steps (`ga=4`): `LoRA 1` trained/evaluated at step $1{,}600$ ($6{,}400$ minibatches), while `LoRA 2` (`s231` and `s777`) and `LoRA 3` (`s231` and `s777`) trained for $1{,}600\text{--}2{,}000$ steps with internal `Val-30` selecting step $1{,}600$ for `s231` and step $1{,}200$ for `s777` (`LoRA 2 s777`: $75.40\%$ vs. `LoRA 3 s777`: $73.17\%$ Solv-63 BoxErr). Tuning used two $30$-patch stages: **Gate A** ($t \le 499$ vs. Phase-2 $t \in [0,999]$) and **Gate B** ($400$-step sweep over $\lambda_{\text{cons}} \in \{0.1, 0.2, 0.5\}$).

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

Tables 6--8 report locked one-shot evaluation on untouched `RealCE/val` ($300$ pairs) and cross-dataset `RealSRVal_crop128` ($100$ pairs), with deterministic `HR Ceiling` and `Bicubic` $\times 4$ shown as reference bounds. Alongside our controlled $5$-step DoSSR LoRA block, we benchmark the external $6$-step ControlNet baseline `CCSR-v2` [14] ($t_{\max}=0.6667 \to t_{\min}=0.5$, SD 2.1 + ControlNet + VAE-encoded LR conditioning) under identical $10$ seeds (`42..51`) and evaluation scripts as an external full-model architectural reference. PNFS [5] and TADiSR [4] remain excluded because they add test-time candidate-noise fusion or train dual SR/text-segmentation decoders on external synthetic FTSR pairs, which would confound controlled isolation of training-only masked consistency on unmodified DoSSR.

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

Within the controlled matched-scale comparison ($\gamma=0.75$, Tables 6--8), `LoRA 3 Proposed` isolates pure training-time mask-only consistency benefits across both independent training seeds. On `RealCE/val`, `LoRA 3` (`s231`, $\gamma=0.75$) significantly outperforms both `LoRA 1` ($\gamma=0.75$) and `LoRA 2` ($\gamma=0.75$) on All BoxErr ($-0.50\text{ pp*}$ / $-0.60\text{ pp*}$), Solv BoxErr ($-1.43\text{ pp*}$ / $-1.67\text{ pp*}$), Solv CER ($-0.0150\text{*}$ / $-0.0125\text{*}$), Solv Disag ($-2.68\text{ pp*}$ / $-3.26\text{ pp*}$), $\text{PSNR}_Y$, $\text{SSIM}_Y$, and `pair_px` at statistically tied whole-patch LPIPS ($0.3425$ vs. $0.3420$/$0.3433$, CIs spanning zero). Crucially, the independent `seed=777` replication reproduces the exact same pattern: `LoRA 3` (`s777`, $\gamma=0.75$) beats `LoRA 2` (`s777`, $\gamma=0.75$) by $-1.63\text{ pp*}$ Solv BoxErr, $-0.0112\text{*}$ CER, $-1.23\text{ pp*}$ Solv Disag, $+0.2121\text{ dB*}$ $\text{PSNR}_Y$, $+0.0105\text{*}$ $\text{SSIM}_Y$, and $-1.370\text{*}$ `pair_px` with tied LPIPS. Relative to unmodified `Base DoSSR`, $\gamma=0.75$ eliminates constant-LR drift on `RealCE/val` ($66.94\%$ vs. $67.60\%$ Solv BoxErr, lowest All BoxErr $88.59\%$ and Solv Disag $43.88\%$, matched LPIPS $0.3425$ vs. $0.3408$, and significant all-box `latin_only` Disag reduction of $-1.60\text{ pp*}$, $[-3.24,-0.08]$). On cross-dataset `RealSRVal_crop128`, `LoRA 3` ($\gamma=0.75$) erases the BoxErr gap vs. `Base DoSSR` ($+0.49\text{ pp}$, CI $[-0.33,+1.32]$) while retaining a $-9.36\text{ pp*}$ Disag drop (and $-5.45\text{ pp*}$ / $-4.51\text{ pp*}$ vs. matched-scale `LoRA 2` on `s231` / `s777`, where `s777` also beats `LoRA 2` by $-0.84\text{ pp*}$ Solv BoxErr).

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

Table 9 decomposes cross-seed stability into unanimous-correct, unanimous-wrong, and empty predictions, revealing an important trade-off between stability, accuracy, and perceptual fidelity. On in-domain `RealCE/val`, `LoRA 3` ($\gamma=0.75$) raises `All10 OK` over matched `LoRA 2` across both seeds ($+0.78\text{ pp}$ on `s231`; significant $+2.71\text{ pp*}$ on `s777`) without elevating `Empty OCR` ($30.78\text{--}30.85\%$ vs. $29.84\text{--}31.32\%$). Out of domain on `RealSRVal_crop128`, `LoRA 3` ($\gamma=0.75$) preserves `Base DoSSR`'s exact `All10 OK` ($27.27\%$ vs. $27.27\%$, CI $[-2.11,+2.16]$), whereas part of its $-9.36\text{ pp*}$ Solv Disag reduction stems from hard degraded boxes collapsing onto consistent wrong or empty transcriptions (`All10 SameW`: $32.17\%$ vs. $16.08\%$, $+16.08\text{ pp*}$; `Empty OCR`: $52.87\%$ vs. $46.22\%$, $+6.64\text{ pp*}$), which $\gamma=0.75$ strongly mitigates relative to $\gamma=1.00$ ($45.45\%$ SameW, $58.39\%$ Empty). Against the external full-ControlNet baseline `CCSR-v2` [14], `CCSR-v2` achieves faster 6-step `xformers` inference ($0.62\text{--}0.71\text{ s/img}$, $3.87\text{ GiB}$ allocated VRAM), lowest `pair_px` ($5.301$ / $5.956$), and best `RealCE/val` OCR ($61.67\%$ Solv BoxErr), while `LoRA 3` retains higher `RealCE/val` $\text{SSIM}_Y$ ($+0.0092\text{*}$ at $\gamma=0.75$) and halves `RealSRVal` disagreement vs. `CCSR-v2` ($17.22\%$ at $\gamma=1.00$ vs. $34.14\%$, $-16.92\text{ pp*}$) while $\gamma=0.75$ matches `CCSR-v2` on `RealSRVal` BoxErr and CER (CIs spanning zero).

Across non-exclusive sub-cohorts (Table 10), `LoRA 3` leads all other LoRA runs on `numeric_or_date` and `latin_only`, while reducing all-box `latin_only` ($n=358$) and `border_touching` ($n=316$) disagreement on `RealCE/val` by $-2.56\text{ pp}$ ($[-4.87, -0.13]$) and $-2.07\text{ pp}$ ($[-3.82, -0.29]$) relative to `Base DoSSR`.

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

Conversely, at full residual strength ($\gamma=1.00$), unmodified `Base DoSSR` retains lower held-out BoxErr and sharper LPIPS across both benchmarks because constant-LR updates on only $516$ patches induce mild prior drift---a drift confirmed reversible by $\gamma=0.75$ inference scaling above. Moreover, script composition shifted markedly from dense Chinese signage in internal validation ($35/63$ solvable CJK boxes, where LoRA 3 excelled) to Latin-dominant held-out `RealCE/val` ($0$ solvable CJK boxes) and out-of-domain Nikon/Canon scenes in `RealSRVal_crop128`, limiting in-domain script transfer. Qualitative crops (Fig. 3) reflect this trade-off cleanly: `LoRA 3` suppresses LoRA-induced vowel substitutions and delimiter distortions on everyday signs, while full-scale drift still occasionally bends thin symbols or low-contrast storefronts where frozen `Base DoSSR` stays closer to the target.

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

Table 11 summarizes training and inference compute costs on an NVIDIA L4 GPU ($22.5\text{ GiB}$ VRAM, `bs=1, ga=4`). Across all $K=2$ LoRA variants, two-pass consistency adds $+0.00\text{ GiB}$ peak allocated VRAM ($8.04\text{ GiB}$ allocated; $8.52\text{--}8.54\text{ GiB}$ reserved) and only $+0.70\text{--}0.73\text{ s/step}$ ($2.99\text{--}3.00\text{ hr}$ vs. $2.60\text{ hr}$ for $2{,}000$ Phase-3 steps), while post-training $\gamma=0.75$ scaling adds zero training cost and preserves the $5$-step mask-free inference budget.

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

Table 12 isolates our three choices on the $30$-patch internal validation split: (Q1) gating $\mathcal{L}_{\text{rec}}$ to $t \le 499$ improves OCR accuracy and LPIPS by eliminating dead $t \ge 500$ steps; (Q2) weighted consistency lowers BoxErr and disagreement at a LPIPS cost; and (Q3) `LoRA 3 Mask-Only` ($\lambda=0.2$) achieves the best validation BoxErr and CER while recovering LPIPS and improving $\text{PSNR}_Y$ ($17.6738\text{ dB}$), $\text{SSIM}_Y$ ($0.6613$), and `pair_px` ($7.0389$) over `LoRA 2` ($17.5187\text{ dB}$ / $0.6505$ / $8.5881$), `LoRA 1` ($17.6015\text{ dB}$ / $0.6568$), and `Base DoSSR` ($17.6307\text{ dB}$ / $0.6345$ / $7.4863$; `Bicubic` $18.4606\text{ dB}$ / $0.6381$).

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

During Gate B calibration ($400$ steps, $18.56\%$ active $M_{\text{lat}}$), mask-only $\lambda \in \{0.1, 0.2, 0.5\}$ yielded $\lambda\mathcal{L}_{\text{cons}}/\mathcal{L}_{\text{rec}}$ ratios of $\{2.2\%, 4.2\%, 8.9\%\}$ (vs. $7.2\%$ for weighted consistency at $\lambda=0.2$), and we locked $\lambda=0.2$ because $\lambda=0.5$ worsened LPIPS ($0.4502$) and regressed `numeric_or_date` CER ($0.5911$ vs. $0.5806$). Across validation categories, `LoRA 3 Mask-Only` led `numeric_or_date` ($70.0\%$ Solv BoxErr vs. `Base` $72.1\%$ and `Bicubic` $70.8\%$), `border_touching` ($75.2\%$ vs. $79.3\%$), and `cjk_signage` ($72.6\%$ vs. $75.4\%$). As shown in Fig. 4, trajectories also reveal constant-LR late-step overshoot, occurring later on `seed=231` than on `seed=777`.

- [Validation curves: OCR BoxErr & CER](Figures/phase3_curve1_ocr_boxerr_cer.pdf)
- [Validation curves: Seed Disagreement & LPIPS](Figures/phase3_curve2_disag_lpips.pdf)

*Figure 4: Phase-3 internal validation trajectories ($t \le 499$, $30$ patches, $10$ seeds). `LoRA 3 Mask-Only` (`s231`) peaks at step $1{,}600$ with lower BoxErr and CER than all baselines, while `Base DoSSR` keeps lower LPIPS; dashed `s777` shows earlier overshoot.*

#### Post-Training Residual Scaling and Cosine-LR Diagnostics

To diagnose constant-LR fine-tuning drift and training-seed sensitivity on a script-balanced cohort prior to our final $\gamma=0.75$ held-out run, we constructed `Bal-60` ($60$ unique scenes from the $129$ internal validation scenes: $30$ Latin + $30$ CJK, $220$ readable / $87$ HR-solvable boxes, $0$ train overlap, NVIDIA L4). First, scaling locked `LoRA 3` (`s231 st1600`) residual updates by $\gamma \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ at inference (Table 13a) reveals a clean U-shaped trade-off with zero retraining: $\gamma=0.75$ achieves the lowest All-220 ($87.18\%$) and Solv-87 ($68.28\%$) BoxErr, beating `Base DoSSR` ($\gamma=0.00$: $88.00\%$ / $70.69\%$) while improving LPIPS ($0.4199$ vs. $0.4226$), $\text{PSNR}_Y$, $\text{SSIM}_Y$, and `pair_px`. Second, testing cosine LR decay with $100$-step warmup and weight decay $0.01$ at lower peak $\text{lr}=5\times 10^{-5}$ ($\text{min\_lr}=10^{-6}$, $2{,}000$ steps, Table 13b) eliminates both late-training overshoot and training-seed variance---collapsing the `s231` vs. `s777` gap from $4.85\text{ pp}$ to $0.11\text{ pp}$ ($76.67\%$ vs. $76.78\%$ at `st1200`; $77.13\%$ vs. $77.24\%$ at `st2000`) while maintaining a $\sim 3.0\text{ pp}$ edge for `LoRA 3` over `LoRA 2`---yet $\text{lr}=5\times 10^{-5}$ decays too early to match constant-$10^{-4}$ peak OCR accuracy.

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

Guided by our audit showing that DoSSR's `trunc_12` schedule zeros HR targets for $t \ge 500$, active-timestep gating and text-masked cross-noise consistency isolate clear OCR and stability gains over unweighted and text-weighted LoRA baselines at $+0.00\text{ GiB}$ peak VRAM and mask-free 5-step inference. Under matched post-training residual scaling ($\gamma=0.75$, selected strictly on internal `Bal-60`), `LoRA 3` significantly beats `LoRA 1/2` on held-out `RealCE/val` across both training seeds (`s231`: $-1.67\text{ pp*}$ Solv BoxErr, $-3.26\text{ pp*}$ Disag vs. `LoRA 2`; `s777`: $-1.63\text{ pp*}$, $-1.23\text{ pp*}$, $+2.71\text{ pp*}$ `All10 OK`) with statistically tied LPIPS and reaches the best DoSSR BoxErr ($66.94\%$) and Disag ($43.88\%$) vs. `Base DoSSR` ($67.60\%$); on cross-dataset `RealSRVal_crop128`, $\gamma=0.75$ closes the BoxErr gap vs. `Base DoSSR` ($+0.49\text{ pp}$, CI spanning zero), beats `LoRA 2` across both seeds on Disag ($-5.45\text{ pp*}$ / $-4.51\text{ pp*}$), and cuts Disag by $-9.36\text{ pp*}$ vs. `Base DoSSR`. Stability-mode analysis shows `LoRA 3` preserves `Base`'s out-of-domain unanimous-correct rate ($27.27\%$) while exposing consistent-wrong and empty-OCR collapse on hard degraded boxes ($+16.08\text{ pp*}$ SameW vs. `Base`). Finally, benchmarking `CCSR-v2` ($3.87\text{ GiB}$ allocated VRAM, $0.62\text{--}0.71\text{ s/img}$) confirms low pixel variance still leaves $40.92\%$ / $34.14\%$ text disagreement, whereas $0.12\%$ `LoRA 3` halves `RealSRVal` disagreement vs. `CCSR-v2` ($-16.92\text{ pp*}$). Future work should combine higher-peak cosine schedules (eliminating constant-LR seed variance), balanced bilingual training, and dual-decoder TADiSR comparisons.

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
