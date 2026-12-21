# Text-Region Cross-Noise Consistency for LoRA Adaptation of DoSSR in Real-World Super-Resolution

**Authors:** Nguyen-Anh Hoang<sup>1,2</sup>, Gia-Han Huynh-Tran<sup>1,2</sup>, Quang-Minh Ho<sup>1,2</sup>, Phan-Minh-Nhat Nguyen<sup>1,2</sup>, Trong-Thuan Nguyen<sup>1,2</sup>

<sup>1</sup> Faculty of Information Technology, University of Science, Ho Chi Minh City, Vietnam
<sup>2</sup> Vietnam National University, Ho Chi Minh City, Vietnam
**Contact:** `{hnanh2540,htghan2524,hqminh2512,npmnhat2523}@apcs.fitus.edu.vn`, `ntthuan@ailab.hcmus.edu.vn`

## Abstract

Diffusion models can produce sharp images while changing the text on a sign from one random seed to another. We test whether a consistency loss inside text boxes improves recognition accuracy and stability in real-world $4\times$ super-resolution. We adapt DoSSR using Low-Rank Adaptation (LoRA) and penalize differences between two latent predictions in these boxes. Inference uses the learned adapters and the original five-step sampler without text annotations.

We evaluate optical character recognition (OCR) over ten seeds, focusing on boxes read correctly in the high-resolution reference. On held-out Real-CE, adding masked consistency to text-weighted LoRA reduced box error by $1.67$ and $1.63$ percentage points for the two training seeds at an inference scale of $0.75$. Both runs also showed lower disagreement. The box error advantage did not hold consistently against unadapted DoSSR.

On RealSRVal, the adapter trained with seed $231$ at the same scale reduced disagreement from $33.01\%$ to $23.65\%$ relative to unadapted DoSSR. Box error rose from $69.02\%$ to $69.51\%$, and the fraction of boxes with the same incorrect reading across all seeds increased from $16.08\%$ to $32.17\%$. These results show why agreement across seeds needs to be evaluated alongside recognition errors.

**Keywords** Real-world super-resolution · Scene text restoration · Diffusion models · Low-rank adaptation · Cross-noise consistency

## 1. Introduction

### 1.1 Problem Statement

**Definition.**

A restored sign can look sharp yet display the wrong word. In real-world $4\times$ super-resolution (SR), we estimate a $512\times512\times3$ image $\hat I_{\text{SR}}=G_\theta(I_{\text{LR}},\epsilon)$ from a degraded $128\times128\times3$ low-resolution (LR) image and a noise draw $\epsilon$. For a fixed input, changing the seed may change the appearance of letters (Fig. 1). We use annotated boxes $\{B_i\}_{i=1}^N$ and transcripts $y_i$ to evaluate two properties of these outputs. How often does optical character recognition (OCR) recover the reference text, and how often does the reading change across seeds?

| LR (bicubic ×4) | Base seed 46 | Base seed 48 | HR (eduroam) |
|---|---|---|---|
| ![Crop 1](Figures/fig1_lr_eduroam.png) | ![Crop 2](Figures/fig1_seed46_eduroam.png) | ![Crop 3](Figures/fig1_seed48_eduroam.png) | ![Crop 4](Figures/fig1_hr_eduroam.png) |

**Figure 1.** Base DoSSR reconstructions of the same RealSRVal_crop128 input (Canon_001_LR4) with two evaluation seeds. The high-resolution (HR) reference reads eduroam.

**Applications.**

A single misread letter or digit on a street sign or scanned document can change a name, price or address.

**Challenges.**

Whole-image measures such as PSNR, SSIM and LPIPS summarize differences across a crop. A small text region may contribute little to these scores. Conversely, a model can produce the same incorrect text on every run. We therefore evaluate accuracy, agreement and image quality separately. We also require the restoration model to work without text annotations at inference.

### 1.2 Research Scope

We ask whether a consistency loss inside text boxes reduces OCR errors and disagreement across seeds without reducing image quality. We adapt DoSSR [2] using Low-Rank Adaptation (LoRA) on Real-CE [9]. We evaluate on the official validation split and on RealSRVal, keeping the decoder, empty prompt and five-step sampler fixed across DoSSR variants. We measure OCR accuracy. Human readability remains untested.

### 1.3 Contributions

We investigate this question in three steps.

1. We examine how DoSSR mixes LR and HR information during training and compare two timestep ranges on internal validation data.

1. We implement a masked consistency loss for two noise draws and compute the gradient in two passes to avoid storing both computation graphs together.

1. We compare adapters with and without consistency and distinguish correct agreement from repeated OCR errors. On Real-CE, masked consistency lowered box error and disagreement relative to text-weighted LoRA for both training seeds tested at the reduced scale. On RealSRVal, lower disagreement relative to Base DoSSR did not translate into lower box error.

## 2. Literature Review

### 2.1 Real-World Image Super-Resolution with Diffusion Priors

Real-ESRGAN [17] learns blind super-resolution from synthetically degraded images. Latent diffusion models [12] offer a generative prior for restoring details, and ControlNet [20] provides a way to condition generation on spatial information. Restoration methods use these priors in different ways. StableSR [15] uses timestep-aware conditioning, DiffBIR [7] separates degradation removal from synthesis, and SeeSR [19] uses semantic guidance. DoSSR [2] uses a domain-shift diffusion process that starts from the LR input. We use its five-step sampler throughout the DoSSR comparisons.

### 2.2 Output Stability and Seed Sensitivity in Diffusion SR

Different noise draws can change fine details such as letter strokes. CCSR [14] uses diffusion to recover structure and an adversarially fine-tuned decoder to enhance details. PNFS [5] predicts discrepancies associated with candidate noise maps and combines noise elements before sampling. These methods motivate a question about measurement. If the image varies less across seeds, does OCR also return the same text more often?

### 2.3 Scene-Text Super-Resolution and Parameter-Efficient Adaptation

TextZoom [16] provides paired text crops, while Real-CE [9] includes Chinese and English text in real scenes. TATT [10] uses text attention to address spatial deformation in word images. TADiSR [4] combines attention adaptation using LoRA [3] with interacting image restoration and segmentation decoders. Our experiments use box annotations to define training losses and retain the DoSSR decoder.

**Research Gap.**

Table 1 compares prior methods with our approach. We study whether adding a consistency term to text-weighted reconstruction improves both OCR accuracy and agreement across seeds. We keep the DoSSR sampler fixed and use text boxes for training and scoring only.

**Table 1.** How related methods address image stability or text restoration.

| Method | Core Mechanism | Inference Change | Difference from Ours |
|---|---|---|---|
| CCSR [14] | Structure recovery and detail synthesis | Fine-tuned decoder | Focuses on image content stability |
| PNFS [5] | Predicts noise discrepancies | Fuses candidate noise maps | Changes the initial noise |
| TADiSR [4] | Text-aware attention and segmentation | Joint decoders | Learns a text segmentation task |
| **Ours (LoRA 3)** | Text-weighted reconstruction and masked consistency | Learned adapters, five steps | Measures OCR errors and agreement across seeds |

## 3. Approach

### 3.1 Overview

We adapt pretrained DoSSR [2] to reduce variation in reconstructed text across random seeds. We freeze the base model (Stable Diffusion 2.1 [12, 13], ControlNet [20], and Real-ESRNet [17]) and train rank-$8$ LoRA adapters in selected attention layers.

For LoRA 3, we sample a timestep $t \le 499$ and compare clean latent predictions for two different noise draws. We give more weight to reconstruction errors in annotated text regions and penalize differences between the two predictions within those regions using $\mathcal{L}_{\text{cons}}^{\text{mask}}$. At inference, we retain the learned adapters and use the five-step DoSSR sampler. The model requires only the LR image and an empty prompt, with no HR target or text boxes (Fig. 2 and Table 2).

~~~text
Training    LR + HR → sample t ≤ 499, two noise draws → DoSSR + LoRA
            HR boxes → latent mask → weighted reconstruction + masked consistency → AdamW
Inference   LR + empty prompt → Real-ESRNet + encoder → DoSSR + learned LoRA
            → five sampling steps (499, 399, 299, 200, 100) → SR
~~~

**Figure 2.** LoRA 3 training and inference. During training, the same text mask weights the reconstruction loss and selects the cells used for consistency. At inference, DoSSR [2] uses the learned adapters without the mask.

**Table 2.** Inputs and use of supervision for the three LoRA variants. HR images and boxes are also used for evaluation after inference.

| Phase | Inputs Received | HR / Text Box Usage | Sampling / Objective |
|---|---|---|---|
| Training (LoRA 1–3) | LR ($128^2$), HR ($512^2$), boxes, empty prompt | HR target for all variants. Boxes weight the loss in LoRA 2 and 3. | Two noise draws ($\epsilon_a,\epsilon_b$), two-pass backward |
| Inference (validation and held-out) | LR ($128^2$), empty prompt | No HR image or boxes supplied to the model | Five steps with SpacedSampler ($499\to 100$) |

### 3.2 Methodological Details

**Adopted DoSSR Forward Model and trunc_12 Schedule Audit.**

During training, we normalize the HR target to $[-1,1]$ and upsample the LR image to $512\times512$ by bicubic interpolation, with values in $[0,1]$. DoSSR encodes the target as $x_0 = 0.18215\,E(\text{HR})$ and the upsampled input as $\hat{x}_{\text{LR}} = 0.18215\,E_{\text{cond}}(\text{RealESRNet}(\text{LR}))$. Both latents have shape $B\times 4\times 64\times 64$, where $B$ denotes the batch size.

The shift coefficient $\eta_t$ controls the mixture of the two latents. The noise schedule $\bar{\alpha}_t$ controls how much of this mixture is retained when Gaussian noise $\epsilon \sim \mathcal{N}(0,I)$ is added. With an empty CLIP prompt $c$, DoSSR's predict_ x0_ out_mix estimates the clean latent $\hat{x}_0(\epsilon)$ using the predicted noise $\hat{\epsilon}_\theta$:

$$
\begin{aligned}
x_{\text{rect}}(t) &= \eta_t\,\hat{x}_{\text{LR}} + (1 - \eta_t)\,x_0,\qquad (1)\\
x_t(\epsilon) &= \sqrt{\bar{\alpha}_t}\,x_{\text{rect}}(t) + \sqrt{1 - \bar{\alpha}_t}\,\epsilon,\qquad (2)\\
\hat{x}_0(\epsilon) &= \frac{1}{\sqrt{\bar{\alpha}_t}}\,x_t(\epsilon) - \sqrt{\frac{1}{\bar{\alpha}_t} - 1}\;\hat{\epsilon}_\theta\!\left(x_t(\epsilon), t, c\right).\qquad (3)
\end{aligned}
$$

We examined the trunc_12 schedule ($T=1000$, $t_1=500$) to choose the training timestep range. For $0\le t\le499$, $\eta_t = \frac{1}{2}(1-\cos(\pi s_t))$, where $s_t$ increases linearly from $0.001$ to $0.999$. The coefficient of $x_0$ in Eq. (1) decreases to approximately $2.47\times10^{-6}$ at $t=499$. For $500\le t\le999$, $\eta_t=1$ and $x_{\text{rect}}(t)=\hat{x}_{\text{LR}}$ (Table 3). The HR latent is still the reconstruction target even when it no longer contributes to this mixture.

The five-step SpacedSampler evaluates the model at $t \in \{499,\allowbreak399,\allowbreak299,\allowbreak200,\allowbreak100\}$. We sample $t \sim \mathcal{U}\{0,\dots,499\}$ during training. This range includes all five inference timesteps and keeps the HR coefficient positive in the mixture.

**Table 3.** Coefficients of the DoSSR trunc_12 schedule at selected timesteps, computed in float64 and rounded for display. The first row gives the HR weight in the latent mixture, and the second gives the weight of the mixture after noise is added.

| $t$ | $0$ | $100$ | $200$ | $299$ | $399$ | $499$ | $500$ | $999$ |
|---|---|---|---|---|---|---|---|---|
| $1-\eta_t$ | $1.0000$ | $0.9036$ | $0.6530$ | $0.3470$ | $0.0964$ | $0.0000^\dagger$ | $0.0000$ | $0.0000$ |
| $\sqrt{\bar{\alpha}_t}$ | $0.9996$ | $0.9456$ | $0.8682$ | $0.7695$ | $0.6528$ | $0.5269$ | $0.5257$ | $0.0683$ |

${}^\dagger\text{Rounded value: }2.47\times 10^{-6}\text{ }(s_{499}=0.999).$

**LoRA Adapter Injection.**

We insert LoRA adapters [3] into the query, key, value, and output projections (.to_q, .to_k, .to_v, and .to_out.0) of attention layers in control_model and the UNet output_blocks. For an input $h$, LoRALinear adds a low-rank update to the frozen layer output:

$$
h' = W_0 h + \frac{\alpha}{r} B A h.
$$

We use rank $r=8$, scaling parameter $\alpha=16$, and no dropout. We initialize $A$ with Kaiming uniform initialization and set $B=\mathbf{0}$, so the adapter initially contributes zero. The adapters add $1{,}659{,}904$ trainable parameters across $256$ tensors, about $0.12\%$ of the base model's approximately $1{,}330\text{M}$ parameters.

**Training-Only HR Text Mask Construction.**

For each $512\times512$ HR training crop, we mark pixels inside the annotated rectangles $\{(x_i,y_i,w_i,h_i)\}$ to form a binary mask $M_{\text{HR}} \in \{0,1\}^{B\times 1\times 512\times 512}$. We apply adaptive_max_pool2d to obtain $M_{\text{lat}} \in \{0,1\}^{B\times 1\times 64\times 64}$. A latent cell is marked if at least one pixel in its $8\times8$ region lies inside a box. The mask can therefore include background pixels around the characters.

### 3.3 Learning Objectives and Optimization

**Reconstruction and Consistency Losses.**

For each minibatch, we use the same $t \sim \mathcal{U}\{0,\dots,499\}$ and independent Gaussian noise draws $\epsilon_a,\epsilon_b$ to obtain predictions $p_a=\hat{x}_0^{(a)}$ and $p_b=\hat{x}_0^{(b)}$. Let $N$ be the number of latent elements across the batch, including channels. We broadcast $M_{\text{lat}}$ across the $C=4$ channels and set $w_{\text{rec}}=1+(\alpha_{\text{text}}-1)M_{\text{lat}}$, with $\alpha_{\text{text}}=1$ for LoRA 1 and $5$ for LoRA 2 and 3. We average the weighted absolute errors over all elements and both predictions:

$$
\ell(p)=\frac{1}{N}\big\|w_{\text{rec}}\odot(p-x_0)\big\|_1,\qquad
\mathcal{L}_{\text{rec}}=\tfrac12\big(\ell(p_a)+\ell(p_b)\big). \tag{4}
$$

We minimize $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + \lambda_{\text{cons}}\,\mathcal{L}_{\text{cons}}$. With $D=|p_a-p_b|$ and $S=C\sum_{n,h,w}M_{\text{lat}}^{(n,1,h,w)}$, the two consistency variants are

$$
\begin{aligned}
\mathcal{L}_{\text{cons}}^{\text{wt}} &= \frac{1}{N}\big\|(1+4M_{\text{lat}})\odot D\big\|_1,\qquad (5)\\
\mathcal{L}_{\text{cons}}^{\text{mask}} &= \frac{\big\|M_{\text{lat}}\odot D\big\|_1}{S}\quad (S>0).\qquad (6)
\end{aligned}
$$

We set the mask-only loss to zero when $S=0$. The weighted variant penalizes differences across the full latent grid, with five times the weight inside boxes. LoRA 3 uses the mask-only variant to restrict the penalty to marked cells. The variants differ in both spatial coverage and normalization.

**Two-Pass Backpropagation.**

Algorithm 1 computes the two branches of the gradient sequentially. For each branch, the other prediction is detached and treated as constant. With consistency enabled, we first evaluate branch $b$ without tracking gradients and recompute it for the second backward pass using the same noise and timestep. The model runs in evaluation mode with dropout disabled. Each branch contributes half of its reconstruction gradient and its own derivative of the consistency term. This avoids retaining both computation graphs at once.

In FP32 checks against joint backpropagation, the maximum absolute gradient difference was $1.49\times10^{-8}$ in the CPU toy test and $1.93\times10^{-7}$ for the ControlLDM LoRA parameters (relative $L_2$ difference $2.08\times10^{-5}$). These checks cover the tested inputs and precision.

**Algorithm 1**

Two backward passes per minibatch and one AdamW update per $G$ minibatches (run_two_noise_step and the training loop).

**Input:** Preprocessed HR latent $x_0$, LR condition $\hat{x}_{\text{LR}}$, training mask $M_{\text{lat}}$, LoRA parameters $\theta$, loss weight $\lambda_{\text{cons}}$, accumulation factor $G=4$.

**Output:** Accumulated gradients and, after $G$ minibatches, updated $\theta$. Omit the consistency terms when $\lambda_{\text{cons}}=0$.

1. Sample $t \sim \mathcal{U}\{0,\dots,499\}$ and independent noises $\epsilon_a, \epsilon_b \sim \mathcal{N}(0,I)$.

1. Compute noisy latents $x_t^{(a)}, x_t^{(b)}$ via Eqs. (1)–(2) under trunc_12.

1. If $\lambda_{\text{cons}}>0$, compute $\tilde{x}_0^{(b)}$ for noise $\epsilon_b$ under torch.no_grad using Eq. (3).

1. **Pass 1.** Compute $p_a$ with gradients enabled and cache $\tilde{x}_0^{(a)}=\text{detach}(p_a)$.

1. Backpropagate $\big(\tfrac{1}{2}\ell(p_a) + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}}(p_a,\tilde{x}_0^{(b)}, M_{\text{lat}})\big)/G$ and release the first graph.

1. **Pass 2.** Compute $p_b$ with gradients enabled using the original $\epsilon_b$.

1. Backpropagate $\big(\tfrac{1}{2}\ell(p_b) + \lambda_{\text{cons}}\mathcal{L}_{\text{cons}}(p_b,\tilde{x}_0^{(a)}, M_{\text{lat}})\big)/G$ and release the second graph.

1. After $G=4$ minibatches, clip the accumulated gradient to a maximum $L_2$ norm of $1.0$, update $\theta$ with AdamW, and clear the gradients.

## 4. Experiments

### 4.1 Datasets

We use paired $128\times128$ LR and $512\times512$ HR crops from two datasets (Table 4). A box is HR-solvable if OCR on the HR crop matches its normalized reference transcript.

- **Real-CE** [9] provides street scenes with polygon text annotations. We split the $645$ distinct scene IDs in RealCE/train into $516$ training and $129$ internal validation scenes. The two ID lists are disjoint. We use two internal validation subsets, a text-rich set for tuning and checkpoint selection (Val-30) and a set balanced by scene script for diagnostics (Bal-60). We evaluate separately on the $300$ pairs in the official RealCE/val split. Of the HR-solvable boxes, $35/63$ in Val-30 contain Chinese, Japanese or Korean (CJK) characters, compared with $0/258$ in the official split.

- **RealSRVal_crop128** (packaged in StableSR [15] from RealSR [1], hereafter RealSRVal) contains $100$ real Canon and Nikon camera pairs. We manually annotated $25$ text-positive scenes ($193$ readable boxes, $143$ HR-solvable across $20$ scenes, $0$ CJK) for cross-dataset evaluation.

**Table 4.** Dataset roles and counts. All and Solv refer to readable and HR-solvable boxes. Scene counts for the two evaluation sets refer to scenes with boxes in each subset.

| Dataset / Split | Pairs | Boxes (All / Solv) | Solv (CJK / Lat.) | Scenes (All / Solv) | Role |
|---|---|---|---|---|---|
| Real-CE Int. Train | 516 | Masks | Mixed | 516 / — | LoRA training |
| Real-CE Val-30 | 30 | 154 / 63 | 35 / 16 | 30 (of 129) | Selection |
| Real-CE Bal-60 | 60 | 220 / 87 | Mixed$^\ddagger$ | 60 (of 129) | Scale / Cos. |
| Real-CE Held-Out | 300 | 754 / 258 | 0 / 215 | 237 / 100 | Evaluation |
| RealSRVal_crop128 | 100 | 193 / 143 | 0 / 121 | 25 / 20 | Cross-dataset |

\raggedright Solv boxes without CJK or Latin letters number $12$ (Val-30), $43$ (Real-CE held-out) and $22$ (RealSRVal).

\raggedright On the two evaluation sets, $30/73$ and $22/44$ boxes containing digits also contain Latin letters.

\raggedright All $645$ RealCE/train pairs correspond to $645$ distinct scene IDs ($516$ train $+ 129$ val).

\raggedright ${}^\ddagger$Bal-60 has $30$ Latin + $30$ CJK scenes ($115$ CJK / $105$ Lat./num boxes in total).

### 4.2 Evaluation Protocol

**Metrics.**

For each stochastic method, we reconstruct each LR image with $K=10$ evaluation seeds ($42$–$51$). We crop the annotated boxes and run RapidOCR [11] with –rec-only, –rotate-vertical and –upscale 2. We apply Unicode NFKC normalization, trim surrounding whitespace and ASCII punctuation, collapse internal whitespace and lowercase both predictions and references. We report results on all readable boxes and on the fixed HR-solvable subset. Here $N$ counts boxes in the chosen subset, $y_b$ is the normalized reference and $\hat T_k(b)$ is the OCR prediction for box $b$ and seed $k$.

1. **Box Error Rate ($\text{BoxErr} \downarrow$, primary):** Fraction of normalized box transcripts that differ from ground truth, $\frac{1}{NK}\sum_{b,k}\mathbf{1}(\hat{T}_k(b) \ne y_b)$.

1. **Mean Character Error Rate ($\text{CER} \downarrow$).** We average the normalized edit distance $\text{edit}(\hat{T}_k(b), y_b)/\max(1,|y_b|)$ over all boxes and seeds, giving each box equal weight.

1. **Cross-Seed Disagreement ($\text{Disag} \downarrow$).** For each box, we compute the fraction of the $\binom{10}{2}=45$ seed pairs with different normalized predictions, then average over boxes. We also report the fractions of boxes read correctly on all seeds (All10 OK) or identically but incorrectly on all seeds (All10 SameW). Empty OCR is the fraction of individual predictions that are empty. These measures can overlap.

1. **Whole-patch fidelity and spread.** We compare SR with HR using peak signal-to-noise ratio ($\text{PSNR}_Y$) and structural similarity ($\text{SSIM}_Y$ [18]) on BT.601 luminance, and AlexNet LPIPS [6, 21] for perceptual distance. Higher PSNR and SSIM and lower LPIPS indicate closer agreement with HR. Across seed pairs, we measure mean absolute pixel differences (pair_px, $0$–$255$ scale) and perceptual distance (pair_lpips). Lower spread indicates more similar outputs.

**Baselines and Statistical Testing.**

We compare Base DoSSR with LoRA 1 (uniform reconstruction weights), LoRA 2 (text-weighted reconstruction) and LoRA 3 (the same reconstruction loss plus mask-only consistency, $\lambda_{\text{cons}}=0.2$). We set $\lambda_{\text{cons}}=0$ for LoRA 1 and 2. The inference scale $\gamma$ multiplies the learned LoRA residual. We report full strength ($1.00$) and a reduced scale ($0.75$) selected on Bal-60. Training seed $231$ (s231) covers all three variants. We also evaluated LoRA 2 and 3 with training seed $777$ (s777) at the reduced scale. The full-scale comparison includes LoRA 3 for both seeds.

Bicubic $\times4$ and OCR on HR images provide deterministic references. We also evaluated six-step CCSR-v2 [14] with the same ten evaluation seeds and scoring scripts in a separate environment (Python 3.10, PyTorch 2.2.2, diffusers 0.21.4).

We group OCR records by image and box ID, aggregate the ten predictions per box and pair corresponding boxes across methods. For image metrics we pair the corresponding images. We draw scenes with replacement $2{,}000$ times per comparison, keeping all paired observations in each sampled scene together. Each replicate averages differences over the sampled boxes or images. We use the 2.5th and 97.5th percentiles as a $95\%$ confidence interval (CI). These intervals describe uncertainty across scenes for fixed runs. An interval containing zero leaves the direction uncertain and does not establish equivalence.

### 4.3 Experimental Settings

Table 5 summarizes the main hardware, preprocessing, and training settings on NVIDIA L4 GPUs ($22.5$ GiB VRAM). Training uses deterministic $512^2$ HR crops in $[-1,1]$ and aligned $128^2$ LR crops bicubically resized to $512^2$ in $[0,1]$, without geometric or color augmentation. We train with AdamW [8] ($\text{lr}=10^{-4}$, weight_decay=0.0) in FP16 mixed precision with gradient clipping at $1.0$ and gradient accumulation $G=4$.

All three variants use two noise draws per minibatch. LoRA 3 additionally computes a detached reference. We saved checkpoints every $400$ optimizer steps and evaluated LoRA 1 at step $1{,}600$. For LoRA 2 and 3, we selected step $1{,}600$ for s231 and step $1{,}200$ for s777 on Val-30. At the latter checkpoint, HR-solvable BoxErr was $75.40\%$ for LoRA 2 and $73.17\%$ for LoRA 3. We also used Val-30 to compare timestep ranges (Gate A) and to screen $\lambda_{\text{cons}}\in\{0.1,0.2,0.5\}$ after $400$ steps (Gate B).

**Table 5.** Main LoRA training and inference settings. Section 4.4 describes the scaling and learning-rate experiments.

| Setting | Value | Setting | Value |
|---|---|---|---|
| Base ckpt | dossr_default | Optimizer | AdamW [8], $\text{lr}=10^{-4}$ |
| LoRA target | ControlNet + UNet output blocks | AdamW specs | $\beta=(0.9,0.999)$, $\text{WD}=0$ |
| LoRA rank | $r=8$, $\alpha=16$ | Grad clip / Prec. | $\le 1.0$, FP16, batch 1, accum. 4 |
| Crop / Aug. | $512^2$, zero aug. | Updates / Noise | $1{,}600\text{--}2{,}000$, 2 draws |
| Preprocess | HR $[-1,1]$, LR $[0,1]$ | Training seeds | 231 (main), 777 |
| Cons. $\lambda_{\text{cons}}$ | $0.2$ (LoRA 3) | Inference | 5-step, seeds 42..51 |
| Rec. $\alpha_{\text{text}}$ | $1.0$ (1), $5.0$ (2, 3) | HW / Env | L4, Py3.13, PT2.11 |

### 4.4 Results and Discussion

#### 4.4.1 Comparative Experiments.

Tables 6–8 compare the five-step DoSSR variants on Real-CE and RealSRVal. We include CCSR-v2 [14] as an external reference with six DDPM steps ($t_{\max}=0.6667$, $t_{\min}=0.5$). PNFS [5] and TADiSR [4] are discussed in Section 2 but were not evaluated.

**Table 6.** Real-CE held-out results ($300$ pairs, $754$ readable and $258$ HR-solvable boxes). Method labels give the training seed and scale. Bold and underlined values mark the best and second-best scores among DoSSR variants. Differences in rates are in percentage points (pp). An asterisk marks a paired $95\%$ scene bootstrap CI excluding zero. Paired estimates may differ slightly from differences of rounded means. See Table 8 for structural similarity and pixel spread.

| Method (seed, $\gamma$) | All BoxErr $\downarrow$ | Solvable BoxErr $\downarrow$ | Solvable CER $\downarrow$ | Solvable Disag $\downarrow$ | LPIPS $\downarrow$ | $\text{PSNR}_Y$ $\uparrow$ |
|---|---|---|---|---|---|---|
| HR Ceiling | 65.78% | 0.00% | 0.0000 | 0.00% | — | — |
| Bicubic $\times 4$ | 87.00% | 62.02% | 0.4308 | 0.00% | 0.5381 | 20.2079 |
| CCSR-v2 (ext.) | 86.79% | 61.67% | 0.3975 | 40.92% | 0.3189 | 19.4968 |
| Base DoSSR ($0.00$) | <u>88.87%</u> | <u>67.60%</u> | **0.4434** | 44.80% | **0.3408** | 19.0786 |
| LoRA 1 (231, $1.00$) | 90.15% | 71.40% | 0.5009 | 46.89% | 0.3566 | 19.1517 |
| LoRA 2 (231, $1.00$) | 89.99% | 70.93% | 0.4969 | 47.60% | 0.3529 | 19.1364 |
| LoRA 3 (231, $1.00$) | 89.51% | 69.65% | 0.4850 | <u>43.91%</u> | 0.3599 | 19.3088 |
| LoRA 3 (777, $1.00$) | 91.26% | 74.50% | 0.5409 | 45.49% | 0.3835 | **19.4648** |
| LoRA 1 (231, $0.75$) | 89.10% | 68.37% | 0.4705 | 46.55% | <u>0.3420</u> | 19.1168 |
| LoRA 2 (231, $0.75$) | 89.19% | 68.60% | 0.4681 | 47.13% | 0.3433 | 19.0822 |
| LoRA 3 (231, $0.75$) | **88.59%** | **66.94%** | <u>0.4555</u> | **43.88%** | 0.3425 | 19.2292 |
| LoRA 2 (777, $0.75$) | 89.88% | 70.66% | 0.4942 | 47.98% | 0.3511 | 19.1853 |
| LoRA 3 (777, $0.75$) | 89.32% | 69.03% | 0.4830 | 46.74% | 0.3507 | <u>19.3974</u> |
| $\Delta$ L3-L2 (231, $0.75$) | $-0.60$ pp\* | $-1.67$ pp\* | $-0.0125$\* | $-3.26$ pp\* | $-0.0008$ | $+0.1470$\* |
| [95% CI] | [-0.92, -0.32] | [-2.44, -0.95] | [-0.0185, -0.0074] | [-4.42, -2.03] | [-0.0024, +0.0008] | [+0.1257, +0.1680] |
| $\Delta$ L3-L1 (231, $0.75$) | $-0.50$ pp\* | $-1.43$ pp\* | $-0.0150$\* | $-2.68$ pp\* | $+0.0005$ | $+0.1124$\* |
| [95% CI] | [-0.74, -0.28] | [-2.11, -0.80] | [-0.0206, -0.0104] | [-4.01, -1.59] | [-0.0014, +0.0021] | [+0.0923, +0.1321] |
| $\Delta$ L3-L2 (777, $0.75$) | $-0.56$ pp\* | $-1.63$ pp\* | $-0.0112$\* | $-1.23$ pp\* | $-0.0003$ | $+0.2121$\* |
| [95% CI] | [-0.89, -0.25] | [-2.52, -0.86] | [-0.0191, -0.0036] | [-2.44, -0.02] | [-0.0021, +0.0016] | [+0.1857, +0.2392] |
| $\Delta$ L3-Base (231, $0.75$) | $-0.28$ pp | $-0.66$ pp | $+0.0121$\* | $-0.92$ pp | $+0.0017$ | $+0.1506$\* |
| [95% CI] | [-0.73, +0.16] | [-1.95, +0.67] | [+0.0005, +0.0231] | [-2.79, +0.79] | [-0.0032, +0.0067] | [+0.0890, +0.2121] |
| $\Delta$ L3-CCSR (231,$0.75$) | $+1.80$ pp\* | $+5.27$ pp\* | $+0.0581$\* | $+2.95$ pp | $+0.0236$\* | $-0.2676$\* |
| [95% CI] | [+0.64, +3.07] | [+2.15, +8.33] | [+0.0177, +0.0993] | [-4.44, +9.02] | [+0.0173, +0.0305] | [-0.3679, -0.1678] |

**Table 7.** Cross-dataset results on RealSRVal_crop128 ($100$ pairs, $193$ readable and $143$ HR-solvable boxes). Formatting, paired differences and intervals follow Table 6.

| Method (seed, $\gamma$) | All BoxErr $\downarrow$ | Solvable BoxErr $\downarrow$ | Solvable CER $\downarrow$ | Solvable Disag $\downarrow$ | LPIPS $\downarrow$ | $\text{PSNR}_Y$ $\uparrow$ |
|---|---|---|---|---|---|---|
| HR Ceiling | 25.91% | 0.00% | 0.0000 | 0.00% | — | — |
| Bicubic $\times 4$ | 76.17% | 68.53% | 0.6611 | 0.00% | 0.4563 | 27.1128 |
| CCSR-v2 (ext.) | 76.01% | 67.62% | 0.6379 | 34.14% | 0.2935 | 25.8222 |
| Base DoSSR ($0.00$) | **77.05%** | **69.02%** | **0.6373** | 33.01% | **0.3341** | **24.2489** |
| LoRA 1 (231, $1.00$) | 78.65% | 71.19% | 0.6737 | 22.98% | 0.4452 | 22.8546 |
| LoRA 2 (231, $1.00$) | 78.91% | 71.54% | 0.6793 | 24.10% | 0.4540 | 22.7127 |
| LoRA 3 (231, $1.00$) | 78.39% | 70.84% | 0.6706 | **17.22%** | 0.4710 | 23.3218 |
| LoRA 3 (777, $1.00$) | 80.05% | 73.15% | 0.7060 | <u>18.24%</u> | 0.4926 | 22.7753 |
| LoRA 1 (231, $0.75$) | <u>77.41%</u> | <u>69.51%</u> | 0.6536 | 26.22% | <u>0.3967</u> | 23.4555 |
| LoRA 2 (231, $0.75$) | 77.56% | 69.72% | 0.6543 | 29.11% | 0.4081 | 23.2701 |
| LoRA 3 (231, $0.75$) | <u>77.41%</u> | <u>69.51%</u> | <u>0.6509</u> | 23.65% | 0.4097 | <u>23.8715</u> |
| LoRA 2 (777, $0.75$) | 78.76% | 71.33% | 0.6739 | 29.60% | 0.4157 | 22.9623 |
| LoRA 3 (777, $0.75$) | 78.13% | 70.49% | 0.6728 | 25.10% | 0.4206 | 23.6248 |
| $\Delta$ L3-L2 (231, $0.75$) | $-0.16$ pp | $-0.21$ pp | $-0.0034$ | $-5.45$ pp\* | $+0.0016$ | $+0.6014$\* |
| [95% CI] | [-0.61, +0.10] | [-0.81, +0.14] | [-0.0078, +0.0008] | [-8.81, -1.39] | [-0.0028, +0.0064] | [+0.5306, +0.6741] |
| $\Delta$ L3-L1 (231, $0.75$) | $0.00$ pp | $0.00$ pp | $-0.0027$ | $-2.56$ pp\* | $+0.0130$\* | $+0.4159$\* |
| [95% CI] | [-0.34, +0.32] | [-0.49, +0.42] | [-0.0083, +0.0024] | [-4.89, -0.19] | [+0.0087, +0.0175] | [+0.3408, +0.4854] |
| $\Delta$ L3-L2 (777, $0.75$) | $-0.62$ pp\* | $-0.84$ pp\* | $-0.0011$ | $-4.51$ pp\* | $+0.0049$ | $+0.6625$\* |
| [95% CI] | [-1.53, -0.12] | [-2.02, -0.17] | [-0.0129, +0.0053] | [-7.19, -1.72] | [+0.0000, +0.0103] | [+0.5925, +0.7389] |
| $\Delta$ L3-Base (231, $0.75$) | $+0.36$ pp | $+0.49$ pp | $+0.0136$\* | $-9.36$ pp\* | $+0.0756$\* | $-0.3774$\* |
| [95% CI] | [-0.26, +0.95] | [-0.33, +1.32] | [+0.0022, +0.0261] | [-17.03, -2.18] | [+0.0638, +0.0884] | [-0.6020, -0.1623] |
| $\Delta$ L3-CCSR (231,$1.00$) | $+2.38$ pp | $+3.22$ pp\* | $+0.0327$\* | $-16.92$ pp\* | $+0.1775$\* | $-2.5004$\* |
| [95% CI] | [-0.05, +6.57] | [+0.08, +8.54] | [+0.0040, +0.0760] | [-32.65, -2.61] | [+0.1514, +0.2040] | [-2.8190, -2.2020] |
| $\Delta$ L3-CCSR (231,$0.75$) | $+1.40$ pp | $+1.89$ pp | $+0.0130$ | $-10.49$ pp | $+0.1162$\* | $-1.9507$\* |
| [95% CI] | [-0.51, +4.73] | [-0.59, +6.40] | [-0.0099, +0.0493] | [-23.72, +2.20] | [+0.0987, +0.1334] | [-2.1903, -1.7228] |

**Table 8.** Structural similarity ($\text{SSIM}_Y \uparrow$) and mean cross-seed pixel spread (pair_px $\downarrow$, $0$–$255$ scale) on both datasets. Formatting and intervals follow Table 6.

| Method (seed, $\gamma$) | RealCE/val $\text{SSIM}_Y$ $\uparrow$ | RealCE/val Pixel spread $\downarrow$ | RealSRVal $\text{SSIM}_Y$ $\uparrow$ | RealSRVal Pixel spread $\downarrow$ |
|---|---|---|---|---|
| Bicubic $\times 4$ | 0.6755 | 0.000 | 0.7560 | 0.000 |
| CCSR-v2 (ext.) | 0.6705 | 5.301 | 0.7326 | 5.956 |
| Base DoSSR ($0.00$) | 0.6571 | 8.057 | **0.6852** | 10.271 |
| LoRA 1 (231, $1.00$) | 0.6796 | 8.410 | 0.6257 | 11.654 |
| LoRA 2 (231, $1.00$) | 0.6772 | 8.563 | 0.6154 | 11.763 |
| LoRA 3 (231, $1.00$) | **0.6855** | **7.170** | 0.6410 | **8.752** |
| LoRA 3 (777, $1.00$) | <u>0.6829</u> | 7.400 | 0.6182 | <u>8.954</u> |
| LoRA 1 (231, $0.75$) | 0.6743 | 8.337 | 0.6456 | 11.593 |
| LoRA 2 (231, $0.75$) | 0.6713 | 8.498 | 0.6333 | 11.948 |
| LoRA 3 (231, $0.75$) | 0.6797 | <u>7.392</u> | <u>0.6557</u> | 9.873 |
| LoRA 2 (777, $0.75$) | 0.6682 | 9.072 | 0.6171 | 12.709 |
| LoRA 3 (777, $0.75$) | 0.6787 | 7.702 | 0.6415 | 10.213 |
| $\Delta$ L3-L2 (231, $0.75$) | $+0.0083$\* | $-1.106$\* | $+0.0225$\* | $-2.075$\* |
| [95% CI] | [+0.0074, +0.0093] | [-1.185, -1.031] | [+0.0197, +0.0253] | [-2.355, -1.816] |
| $\Delta$ L3-L2 (777, $0.75$) | $+0.0105$\* | $-1.370$\* | $+0.0244$\* | $-2.496$\* |
| [95% CI] | [+0.0093, +0.0117] | [-1.477, -1.269] | [+0.0215, +0.0272] | [-2.852, -2.151] |
| $\Delta$ L3-Base (231, $0.75$) | $+0.0226$\* | $-0.665$\* | $-0.0295$\* | $-0.398$\* |
| [95% CI] | [+0.0198, +0.0254] | [-0.790, -0.539] | [-0.0401, -0.0202] | [-0.787, -0.031] |
| $\Delta$ L3-CCSR (231,$0.75$) | $+0.0092$\* | $+2.091$\* | $-0.0769$\* | $+3.917$\* |
| [95% CI] | [+0.0056, +0.0129] | [+1.879, +2.292] | [-0.0917, -0.0625] | [+3.343, +4.517] |

On HR-solvable Real-CE boxes at $\gamma=0.75$, LoRA 3 reduced BoxErr relative to LoRA 2 by $1.67$ pp for s231 and $1.63$ pp for s777. Disagreement fell by $3.26$ and $1.23$ pp, respectively. The paired CIs for these differences and for the reductions in CER excluded zero. LoRA 3 also had higher PSNR and SSIM and lower pixel spread. The LPIPS intervals included zero. For LoRA 1, only s231 was available. Relative to that run, LoRA 3 reduced BoxErr by $1.43$ pp and disagreement by $2.68$ pp.

The comparison with Base DoSSR was less consistent. At $\gamma=0.75$, LoRA 3 had a BoxErr of $66.94\%$ for s231 and $69.03\%$ for s777, compared with $67.60\%$ for Base. For s231, the BoxErr difference was $-0.66$ pp (95% CI $[-1.95,+0.67]$). The intervals for disagreement and LPIPS also included zero, while CER increased by $0.0121$ (95% CI $[0.0005,0.0231]$).

On RealSRVal at $\gamma=0.75$, LoRA 3 reduced disagreement relative to LoRA 2 by $5.45$ pp for s231 and $4.51$ pp for s777. Only the latter BoxErr reduction ($0.84$ pp) had a CI excluding zero. Relative to Base, LoRA 3 (s231) reduced disagreement from $33.01\%$ to $23.65\%$ ($-9.36$ pp, 95% CI $[-17.03,-2.18]$). BoxErr was $0.49$ pp higher (95% CI $[-0.33,+1.32]$), and both CER and LPIPS were higher. At full strength, disagreement fell further to $17.22\%$, but BoxErr rose to $70.84\%$.

**Table 9.** OCR stability on HR-solvable boxes. We report the percentage of boxes read correctly or with the same error on all ten seeds, and the percentage of empty predictions. Bold and underlined values indicate the two best distinct scores among DoSSR variants for All10 OK and Empty OCR. Asterisks follow Table 6.

| Method (seed, $\gamma$) | Real-CE All 10 correct $\uparrow$ | Real-CE Identical error | Real-CE Empty OCR $\downarrow$ | RealSRVal All 10 correct $\uparrow$ | RealSRVal Identical error | RealSRVal Empty OCR $\downarrow$ |
|---|---|---|---|---|---|---|
| CCSR-v2 (ext.) | 26.36% | 12.02% | 24.07% | 28.67% | 10.49% | 45.03% |
| Base DoSSR ($0.00$) | **19.38%** | 18.60% | **28.84%** | **27.27%** | 16.08% | **46.22%** |
| LoRA 1 (231, $0.75$) | 16.67% | 17.83% | 30.35% | **27.27%** | 27.97% | 51.75% |
| LoRA 2 (231, $0.75$) | 16.28% | 16.28% | <u>29.84%</u> | 25.87% | 23.78% | <u>50.42%</u> |
| LoRA 3 (231, $0.75$) | 17.05% | 19.38% | 30.85% | **27.27%** | 32.17% | 52.87% |
| LoRA 2 (777, $0.75$) | 14.73% | 16.28% | 31.32% | 24.48% | 22.38% | 51.19% |
| LoRA 3 (777, $0.75$) | <u>17.44%</u> | 17.83% | 30.78% | <u>26.57%</u> | 29.37% | 53.50% |
| LoRA 3 (231, $1.00$) | 16.28% | 18.99% | 33.80% | 25.87% | 45.45% | 58.39% |
| $\Delta$ L3-L2 (231, $0.75$) | $+0.78$ pp | $+3.10$ pp | $+1.01$ pp | $+1.40$ pp | $+8.39$ pp\* | $+2.45$ pp |
| [95% CI] | [0.00, +1.98] | [0.00, +6.84] | [-0.19, +2.08] | [0.00, +3.57] | [+1.57, +18.5] | [-0.18, +4.63] |
| $\Delta$ L3-L2 (777, $0.75$) | $+2.71$ pp\* | $+1.55$ pp | $-0.54$ pp | $+2.10$ pp | $+6.99$ pp | $+2.31$ pp |
| [95% CI] | [+0.76, +5.42] | [-1.41, +4.94] | [-1.26, +0.24] | [0.00, +6.06] | [0.00, +14.3] | [-0.09, +4.13] |
| $\Delta$ L3-Base (231, $0.75$) | $-2.33$ pp | $+0.78$ pp | $+2.02$ pp\* | $0.00$ pp | $+16.08$ pp\* | $+6.64$ pp\* |
| [95% CI] | [-5.67, +0.65] | [-1.23, +3.23] | [+1.01, +3.08] | [-2.11, +2.16] | [+5.95, +28.1] | [+2.07, +11.6] |

Table 9 distinguishes agreement on the correct transcript from repeated errors. On Real-CE at $\gamma=0.75$, LoRA 3 increased All10 OK relative to LoRA 2 by $0.78$ pp for s231 and $2.71$ pp for s777. Only the second interval excluded zero. Empty OCR increased by $1.01$ pp for s231 and decreased by $0.54$ pp for s777. Both intervals included zero.

On RealSRVal, Base and LoRA 3 (s231, $\gamma=0.75$) each read $27.27\%$ of boxes correctly on all ten seeds. LoRA 3 returned the same incorrect string on $32.17\%$ of boxes, compared with $16.08\%$ for Base and $45.45\%$ for LoRA 3 at full strength. Empty OCR also increased relative to Base by $6.64$ pp at the reduced scale. Lower disagreement thus coexisted with more repeated errors.

CCSR-v2 [14] had the lowest Real-CE HR-solvable BoxErr among the diffusion methods ($61.67\%$). Its mean pixel spread was $5.30$ on Real-CE and $5.96$ on RealSRVal, with OCR disagreement of $40.92\%$ and $34.14\%$, respectively. On RealSRVal, LoRA 3 (s231, $\gamma=1.00$) had $16.92$ pp less disagreement than CCSR-v2 but $3.22$ pp higher BoxErr and $0.1775$ higher LPIPS. At $\gamma=0.75$, the BoxErr and CER intervals against CCSR-v2 included zero. The models differ in both architecture and sampling procedure.

**Table 10.** HR-solvable BoxErr and mean CER (lower is better) at full LoRA strength. The digit and Latin categories overlap for $30$ Real-CE and $22$ RealSRVal boxes. Bold and underlined values denote the two best distinct scores among the diffusion methods shown.

**(a) RealCE/val (Solv-258):** $n=73$, $215$, $73$ boxes

| Method (seed) | Contains digits | Latin only | Border-touching |
|---|---|---|---|
| Bicubic $\times 4$ | 68.49% / 0.5746 | 62.79% / 0.4286 | 54.79% / 0.3633 |
| Base DoSSR | **68.36% / 0.5758** | **69.53% / 0.4438** | **60.82% / 0.3520** |
| LoRA 1 (231) | 74.11% / 0.6242 | 72.23% / 0.4985 | 61.92% / 0.3898 |
| LoRA 2 (231) | 73.97% / 0.6208 | 71.67% / 0.4946 | 61.64% / 0.3908 |
| LoRA 3 (231) | <u>72.88% / 0.6107</u> | <u>70.47% / 0.4835</u> | <u>61.23% / 0.3793</u> |
| LoRA 3 (777) | 77.26% / 0.6532 | 75.02% / 0.5373 | 66.30% / 0.4202 |

**(b) RealSRVal_crop128 (Solv-143):** $n=44$, $121$, $41$ boxes

| Method (seed) | Contains digits | Latin only | Border-touching |
|---|---|---|---|
| Bicubic $\times 4$ | 79.55% / 0.7955 | 70.25% / 0.6738 | 46.34% / 0.4339 |
| Base DoSSR | **77.95% / 0.7472** | **71.40% / 0.6635** | **45.37% / 0.4088** |
| LoRA 1 (231) | <u>81.14%</u> / 0.7941 | 72.81% / 0.6921 | <u>49.76% / 0.4559</u> |
| LoRA 2 (231) | 81.36% / 0.7994 | 73.14% / 0.6965 | 50.73% / 0.4647 |
| LoRA 3 (231) | <u>81.14% / 0.7875</u> | <u>72.40% / 0.6891</u> | 50.00% / 0.4681 |
| LoRA 3 (777) | 83.86% / 0.8195 | 74.13% / 0.7202 | 52.68% / 0.4833 |

At full strength, Base DoSSR had lower BoxErr and CER than the LoRA variants in all categories shown in Table 10. For Real-CE numeric and Latin boxes, LoRA 3 (s231) had the lowest BoxErr among the adapters. On RealSRVal numeric boxes it tied with LoRA 1. Differences in script composition may affect transfer, but the category results do not isolate this effect. Figure 3 illustrates individual successes and errors. In the date example, the separators are present even though one digit is wrong.

The columns show HR, bicubic ×4, Base DoSSR, LoRA 1, LoRA 2 and LoRA 3 from left to right.

![Example 1](Figures/01_heldout_win_sugar.png)

(a) sugar (renew_68, box 4). LoRA 3 gives sugar (CER $0.00$), compared with sugen and sugan for LoRA 1 and 2.

![Example 2](Figures/02_heldout_win_tools.png)

(b) Tools (renew_96, box 3). LoRA 3 gives Tools (CER $0.00$), compared with Teals and Teols for LoRA 1 and 2.

![Example 3](Figures/03_heldout_win_date_2021129.png)

(c) 2021-12-9 (renew_59, box 3). LoRA 3 gives 2021-17-9 (CER $0.11$, compared with $0.33$ for LoRA 2).

![Example 4](Figures/04_heldout_fail_percent_22.png)

(d) 22% (renew_3, box 8). The final symbol requires visual inspection because normalization strips trailing ASCII punctuation.

![Example 5](Figures/05_heldout_fail_pafc_mall.png)

(e) Storefront (PAFC MALL, renew_7 box 4). The reported readings include PAPE MALL for Base and SU'E MRV. for an adapted output.

**Figure 3.** Held-out Real-CE crops with HR and bicubic references. All diffusion outputs use evaluation seed $42$. LoRA 1–3 use training seed $231$ and $\gamma=1.00$.

On the NVIDIA L4, the two $2{,}000$-step runs of LoRA 2 and mask-only LoRA 3 with s231 both recorded $8.0396$ GiB of peak allocated memory (Table 11). Peak reserved memory increased from $8.5176$ to $8.5371$ GiB. Mean step time increased from $4.68$ to $5.41$ s and training time from $2.60$ to $3.00$ hours. These measurements compare two training configurations using sequential backward passes. They do not measure the cost of retaining both graphs. Changing $\gamma$ requires no retraining and keeps the five sampling steps.

**Table 11.** Training and inference on one NVIDIA L4 ($22.5$ GiB). LoRA training uses FP16 mixed precision, one crop per minibatch, four minibatches per update and two noise draws. Cons. Active is the fraction of minibatches with consistency enabled. Timings reflect the listed implementations.

| Run / Stage | Steps | Cons. Active | Peak VRAM (GiB) | Mean / p95 (s/step) | Wall / Inf. |
|---|---|---|---|---|---|
| P2 LoRA 2 ($t{\in}[0,999]$, s231) | 2,000 | 0.0% | 8.04 / 8.52 | 4.74 / 4.79 | 2.63 hr |
| P2 LoRA 3 (wt., $[0,999]$, s231) | 2,000 | 49.4% | 8.04 / 8.52 | 5.10 / 5.43 | 2.84 hr |
| LoRA 1 ($t{\le}499$, s231) | 1,600 | 0.0% | 8.04 / 8.52 | 4.72 / 4.76 | 2.10 hr |
| LoRA 2 ($t{\le}499$, s231) | 2,000 | 0.0% | 8.04 / 8.52 | 4.68 / 4.72 | 2.60 hr |
| LoRA 2 ($t{\le}499$, s777) | 2,000 | 0.0% | 8.04 / 8.52 | 4.71 / 4.74 | 2.62 hr |
| LoRA 3 (wt., $t{\le}499$, s231) | 2,000 | 100.0% | 8.04 / 8.54 | 5.38 / 5.43 | 2.99 hr |
| LoRA 3 Mask ($t{\le}499$, s231) | 2,000 | 100.0% | 8.04 / 8.54 | 5.41 / 5.47 | 3.00 hr |
| LoRA 3 Mask ($t{\le}499$, s777) | 1,600 | 100.0% | 8.04 / 8.54 | 5.38 / 5.41 | 2.39 hr |
| 5-Step Inf. (Base/LoRA) | — | Mask-free | 7.32 / 8.28 | 1.92 s/img | 1.42 s$^\dagger$ |
| 6-Step Inf. (CCSR-v2) | — | xformers | 3.87 / 4.25 | 0.62–0.71$^\ddagger$ | 6 DDPM |

VRAM: alloc / reserved GiB; ${}^\dagger$sampler time (SDPA off); ${}^\ddagger$s/img across RealCE/RealSRVal.

#### 4.4.2 Ablation Study.

We compare three changes on Val-30 at step $1{,}600$ with training seed $231$ (Table 12). For LoRA 2 (Q1), restricting training timesteps to $0$–$499$ lowered HR-solvable BoxErr from $77.46\%$ to $70.48\%$ and LPIPS from $0.4091$ to $0.3995$. Adding weighted consistency (Q2) lowered BoxErr to $68.57\%$ and disagreement to $42.82\%$, but LPIPS rose to $0.4188$.

With mask-only consistency (Q3), BoxErr fell to $68.25\%$ and CER to $0.4873$. LPIPS improved to $0.4072$ relative to weighted consistency, while disagreement rose to $43.35\%$. This comparison changes both the region and the denominator of the loss. The mask-only run had $\text{PSNR}_Y=17.6738$ dB, $\text{SSIM}_Y=0.6613$ and pair_px $=7.0389$. Bicubic had lower BoxErr and CER than any diffusion variant here, but higher LPIPS.

**Table 12.** Val-30 ablations ($154$ readable boxes, $63$ HR-solvable, ten evaluation seeds). LoRA rows use step $1{,}600$ and s231. P2 denotes the earlier full-range runs, where weighted consistency (wt.) was active only for $t\le499$. Bold and underlined values rank the diffusion methods.

| Configuration | $t$ / $\mathcal{L}_{\text{cons}}$ | Solvable BoxErr $\downarrow$ | All BoxErr $\downarrow$ | Solvable CER $\downarrow$ | Solvable Disag $\downarrow$ | LPIPS $\downarrow$ |
|---|---|---|---|---|---|---|
| Bicubic $\times 4$ | — | 55.56% | 80.52% | 0.4184 | — | 0.5888 |
| Base DoSSR | — | 69.21% | <u>86.36%</u> | <u>0.4887</u> | **36.90%** | **0.3928** |
| P2 LoRA 2 | $[0,999]$, None | 77.46% | 90.06% | 0.5759 | 50.26% | 0.4091 |
| P2 LoRA 3 (wt.) | $[0,999]$, wt. | 74.13% | 88.64% | 0.5488 | 46.98% | 0.4252 |
| LoRA 1 (unwt.) | $[0,499]$, None | 70.95% | 87.27% | 0.5088 | 44.44% | 0.4010 |
| LoRA 2 (Q1) | $[0,499]$, None | 70.48% | 87.14% | 0.5056 | 44.34% | <u>0.3995</u> |
| LoRA 3 (Q2: wt.) | $[0,499]$, wt. | <u>68.57%</u> | 86.43% | 0.4928 | <u>42.82%</u> | 0.4188 |
| LoRA 3 (Q3: mask) | $[0,499]$, Mask | **68.25%** | **86.30%** | **0.4873** | 43.35% | 0.4072 |

In the $400$-step Gate B sweep, increasing $\lambda_{\text{cons}}$ from $0.1$ to $0.2$ to $0.5$ lowered mask-only BoxErr on HR-solvable boxes from $81.43\%$ to $79.68\%$ to $78.89\%$. LPIPS increased from $0.4144$ to $0.4208$ to $0.4502$. We selected $0.2$ as a compromise. At this setting the weighted consistency term was about $4.2\%$ of the reconstruction loss ($0.0236/0.5680$).

Checkpoint choice also mattered (Fig. 4). For mask-only LoRA 3 with s231, BoxErr rose from $68.25\%$ at step $1{,}600$ to $76.67\%$ at step $2{,}000$, even as disagreement fell from $43.35\%$ to $34.85\%$. For s777, BoxErr rose from $73.17\%$ at step $1{,}200$ to $79.68\%$ at step $1{,}600$.

[BoxErr and CER (PDF)](Figures/phase3_curve1_ocr_boxerr_cer.pdf)

[Disagreement and LPIPS (PDF)](Figures/phase3_curve2_disag_lpips.pdf)

**Figure 4.** Val-30 results across checkpoints ($t\le499$, ten evaluation seeds). For mask-only LoRA 3 trained with seed $231$, the minimum HR-solvable BoxErr and minimum disagreement occur at different checkpoints.

#### 4.4.3 Post-Training Residual Scaling and Cosine-LR Diagnostics.

On Bal-60 we varied the inference scale of a single LoRA 3 checkpoint (s231, step $1{,}600$) without retraining (Table 13). Of the five scales, $\gamma=0.75$ gave the lowest HR-solvable BoxErr ($68.28\%$, compared with $70.69\%$ for Base). It also gave lower LPIPS and pixel spread than Base, but higher disagreement ($34.05\%$ vs. $32.80\%$). CER and LPIPS were lowest at $\gamma=0.50$. We chose $0.75$ based on BoxErr.

We separately trained adapters with a lower peak learning rate ($5\times10^{-5}$), $100$ warmup steps, cosine decay to $10^{-6}$ and weight decay of $0.01$. At step $1{,}200$, LoRA 3 had lower BoxErr than LoRA 2 for s231 ($76.67\%$ vs. $79.66\%$). The two LoRA 3 runs differed by $0.11$ pp at steps $1{,}200$ and $2{,}000$, and by $1.04$ pp at step $1{,}600$ ($78.51\%$ vs. $77.47\%$). These runs cannot isolate the effect of cosine decay or establish robustness across training seeds. The $4.85$ pp difference between the full-strength LoRA 3 runs in Table 6 concerns a different dataset split and different selected checkpoints. We retained the constant-rate configuration for the main comparisons.

**Table 13.** Bal-60 diagnostics ($60$ scenes, $220$ readable and $87$ HR-solvable boxes, ten evaluation seeds). Panel (a) varies inference scale. Panel (b) shows selected checkpoints from separate training runs. Bold and underlined values rank the rows shown within each panel.

**(a) Inference residual scaling (LoRA 3 s231 st1600)**

| Variant / Scale | All BoxErr $\downarrow$ | Solvable BoxErr $\downarrow$ | Solvable CER $\downarrow$ | Solvable Disag $\downarrow$ | LPIPS $\downarrow$ | Pixel Spread $\downarrow$ |
|---|---|---|---|---|---|---|
| $\gamma = 0.00$ (Base DoSSR) | 88.00% | 70.69% | 0.5418 | **32.80%** | 0.4226 | 7.503 |
| $\gamma = 0.25$ | 87.73% | 70.00% | <u>0.5347</u> | 34.66% | 0.4201 | 7.366 |
| $\gamma = 0.50$ | <u>87.45%</u> | <u>69.08%</u> | **0.5317** | 34.18% | **0.4193** | 7.318 |
| $\gamma = 0.75$ (selected) | **87.18%** | **68.28%** | 0.5337 | <u>34.05%</u> | <u>0.4199</u> | <u>7.215</u> |
| $\gamma = 1.00$ (full strength) | 87.50% | 69.20% | 0.5495 | 34.15% | 0.4309 | **6.984** |

**(b) Cosine-LR + warmup + WD ($5\times 10^{-5}\to 10^{-6}$, $2{,}000$ steps)**

| Variant / Scale | All BoxErr $\downarrow$ | Solvable BoxErr $\downarrow$ | Solvable CER $\downarrow$ | Solvable Disag $\downarrow$ | LPIPS $\downarrow$ | Pixel Spread $\downarrow$ |
|---|---|---|---|---|---|---|
| LoRA 2 cos (s231 st1200) | 91.55% | 79.66% | 0.6257 | 42.58% | **0.4346** | 9.233 |
| LoRA 3 cos (s231 st1200) | **90.41%** | **76.67%** | **0.6118** | 40.77% | <u>0.4383</u> | 7.361 |
| LoRA 3 cos (s777 st1200) | **90.41%** | <u>76.78%</u> | <u>0.6151</u> | **36.91%** | 0.4477 | **7.099** |
| LoRA 3 cos (s231 st2000) | <u>90.59%</u> | 77.13% | 0.6190 | <u>38.62%</u> | 0.4483 | <u>7.136</u> |
| LoRA 3 cos (s777 st2000) | <u>90.59%</u> | 77.24% | 0.6194 | 38.72% | 0.4502 | 7.220 |

## 5. Conclusion

Adding a text-region consistency loss to text-weighted LoRA reduced OCR box error and cross-seed disagreement on Real-CE for both training seeds at $\gamma=0.75$. Compared with Base DoSSR, however, one run had lower box error and the other had higher box error. Our experiments support a benefit over the text-weighted adapter under these conditions, with limited evidence for an accuracy gain over the base model.

The RealSRVal comparison illustrates the limit of using agreement as a measure of restoration quality. For training seed $231$, LoRA 3 at $\gamma=0.75$ reduced disagreement relative to Base by $9.36$ percentage points. The proportion of boxes read correctly on every seed was unchanged, while repeated errors, empty predictions, CER and LPIPS increased. CCSR-v2 also showed that low pixel spread can coexist with substantial disagreement in recognized text.

Our results depend on the OCR engine, the available scripts and the small number of training seeds. In particular, the HR-solvable subset excludes boxes that the recognizer misses even in the reference image. Future work could test more training seeds, compare learning-rate schedules with other hyperparameters held fixed, and use human transcription to assess whether the observed OCR errors reflect differences in readability.

## References

1. Cai, J., Zeng, H., Yong, H., Cao, Z., Zhang, L.: Toward real-world single image super-resolution: A new benchmark and a new model. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 3086--3095 (2019).
2. Cui, Q., Liu, Y., Zhang, X., Bao, Q., Liao, Q., Wang, L., Lu, T., Liu, Z., Wang, Z., Barsoum, E.: Taming diffusion prior for image super-resolution with domain shift SDEs. In: Advances in Neural Information Processing Systems (NeurIPS) (2024), arXiv:2409.17778.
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
