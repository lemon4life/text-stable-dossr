# text-stable-dossr

**Keeping letters, numbers, and street signs clear and consistent in AI image upscaling.**

When diffusion super-resolution models sharpen a blurry photo, they start from random noise. That randomness helps invent realistic textures, **but it also causes text to change every time you change the random seed**—even on the exact same input image.

---

## The Problem in One Picture (`eduroam`)

On a real camera sample from `RealSRVal_crop128` (`Canon_001_LR4`), the input is upscaled 4× bicubically from `128×128` to `512×512`. Running frozen 5-step **DoSSR** on the exact same blurry input under two different random seeds produces equally sharp strokes—yet RapidOCR reads completely different words (`"adaromd"` vs. `"odoroem"` instead of `"eduroam"`):

| Blurry Input (4× Bicubic, 128² → 512²) | Base DoSSR (Run 1 / Seed 46) | Base DoSSR (Run 2 / Seed 48) | Ground Truth (512×512) |
| :---: | :---: | :---: | :---: |
| ![Input LR eduroam](docs/paper/Figures/fig1_lr_eduroam.png) | ![Base DoSSR seed 46](docs/paper/Figures/fig1_seed46_eduroam.png) | ![Base DoSSR seed 48](docs/paper/Figures/fig1_seed48_eduroam.png) | ![Ground Truth HR eduroam](docs/paper/Figures/fig1_hr_eduroam.png) |
| Input | OCR reads: **`adaromd`** (CER `0.57`) | OCR reads: **`odoroem`** (CER `0.43`) | Target: **`eduroam`** |

---

## How Our Fix Works (3 Simple Steps)

We keep the base DoSSR upscaler frozen and train a tiny LoRA add-on (**`1.66M` weights, only `0.12%` of the model**) on paired street-sign photos (`516` training scenes):

1. **Skip dead training steps (`t <= 499`):**  
   Auditing DoSSR's noise schedule (`trunc_12`) showed that half of the training timesteps (`t >= 500`) receive zero high-res target signal and are never visited during 5-step inference. Training only on `t <= 499` cuts validation text error by **6.98 points** right away.
2. **Keep text consistent across random runs (`+0.00 GiB` extra GPU memory):**  
   During training only, we run two random-noise passes per image and penalize differences **strictly inside annotated text boxes** using a two-pass gradient trick—using the exact same **`8.04 GiB`** peak VRAM on an NVIDIA L4. **No text boxes or prompts are needed at test time.**
3. **Turn the LoRA dial to `0.75` at test time (no retraining):**  
   Scaling the trained LoRA residual by `0.75` ($\gamma = 0.75$, chosen strictly on an internal 60-scene validation split `Bal-60` with zero held-out overlap and verified across two independent training seeds `seed=231` and `seed=777`) removes mild fine-tuning drift while keeping the text-stability gains.

---

## Results at a Glance

Every model was tested across **10 random seeds (`42..51`)** on two held-out benchmarks we never tuned on (**lower is better** for error rate, disagreement, and perceptual distance LPIPS):

| Benchmark | Model | Readable Text Error ↓ | Cross-Run Disagreement ↓ | Perceptual Quality (LPIPS) ↓ |
| :--- | :--- | :---: | :---: | :---: |
| **Real-CE Val** *(300 street scenes, 258 HR-solvable boxes)* | `Base DoSSR` (unmodified) | 67.60% | 44.80% | **0.3408** |
| | `LoRA 2 @ 0.75` *(matched-scale baseline)* | 68.60% | 47.13% | 0.3433 |
| | `LoRA 3 @ 1.00` *(full scale)* | 69.65% | 43.91% | 0.3599 |
| | **`LoRA 3 @ 0.75` (Ours)** | **66.94%** | **43.88%** | 0.3425 |
| | `CCSR-v2` *(6-step external ControlNet)* | *61.67%* | *40.92%* | *0.3189* |
| **RealSRVal** *(100 DSLR photos, 143 HR-solvable boxes)* | `Base DoSSR` (unmodified) | **69.02%** | 33.01% | **0.3341** |
| | `LoRA 2 @ 0.75` *(matched-scale baseline)* | 69.72% | 29.11% | 0.4081 |
| | `LoRA 3 @ 1.00` *(full scale)* | 70.84% | **17.22%** | 0.4710 |
| | **`LoRA 3 @ 0.75` (Ours)** | 69.51% | 23.65% | 0.4097 |
| | `CCSR-v2` *(6-step external ControlNet)* | *67.62%* | *34.14%* | *0.2935* |

**Key Takeaways:**
- **Confirmed matched-scale wins over `LoRA 1/2` across both training seeds (`s231` and `s777`):** On `Real-CE` at `0.75`, `LoRA 3` significantly beats `LoRA 2` on text error (`-1.67 pp*` on `s231`; `-1.63 pp*` on `s777`), character error, cross-seed disagreement (`-3.26 pp*` / `-1.23 pp*`), PSNR, SSIM, and pixel spread with statistically tied LPIPS (95% scene-clustered bootstrap CIs).
- **Closes fine-tuning drift vs. `Base DoSSR` (without overclaiming):** Scaling to `0.75` brings `LoRA 3` to **66.94%** vs. **67.60%** `Base DoSSR` on `Real-CE` (matched LPIPS `0.3425` vs. `0.3408`; the 95% CI spans zero, so it ties rather than statistically outperforms unmodified `Base DoSSR`) and **69.51%** vs. **69.02%** on `RealSRVal`.
- **Honest cross-dataset stability trade-off:** On `RealSRVal`, `LoRA 3 @ 0.75` cuts disagreement by `-9.36 pp*` vs. `Base DoSSR` (`23.65%` vs. `33.01%`) while keeping the exact same all-10-seed exact-correct rate (`27.27%`), though stability-mode analysis shows part of that drop comes from hard degraded boxes collapsing onto consistent wrong or empty OCR (`32.17%` vs. `16.08%` unanimous-wrong).
- **External `CCSR-v2` comparison:** `CCSR-v2` (`6` steps, `3.87 GiB` peak VRAM, `0.62–0.71 s/img`) achieves low whole-image pixel variance (`pair_px 5.30–5.96`) and the lowest `Real-CE` error (`61.67%`), yet still leaves **40.92%** (`Real-CE`) and **34.14%** (`RealSRVal`) cross-seed text disagreement—while `LoRA 3` (`0.12%` params) cuts `RealSRVal` disagreement in half at `1.00` (**17.22%** vs. 34.14%, `-16.92 pp*`).

---

## Visual Comparisons (`seed=42`, Held-Out `Real-CE`)

Left to right in each strip: **Ground Truth (HR)** | **Bicubic 4×** | **Base DoSSR** | **LoRA 1** | **LoRA 2** | **LoRA 3 (Ours)**

![Held-out word sugar comparison](docs/paper/Figures/01_heldout_win_sugar.png)
*`sugar` (`renew_68`): `LoRA 3` recovers `"sugar"` (`CER = 0.00`), whereas RapidOCR reads `LoRA 1/2` as `"sugen"` / `"sugan"`.*

![Held-out word Tools comparison](docs/paper/Figures/02_heldout_win_tools.png)
*`Tools` (`renew_96`): `LoRA 3` restores `"Tools"` (`CER = 0.00`), whereas RapidOCR reads `LoRA 1/2` as `"Teals"` / `"Teols"`.*

![Held-out failure 22 percent comparison](docs/paper/Figures/04_heldout_fail_percent_22.png)
*`22%` (`renew_3`, honest failure mode): `Base DoSSR` preserves `"22%"` cleanly, while full-scale LoRAs distort `%` into digits. (All 5 qualitative strips `01`–`05` are in [`docs/paper/Figures/`](docs/paper/Figures/).)*

---

## Quick Start

### 1. Clone the Repo
```bash
git clone https://github.com/lemon4life/text-stable-dossr.git
cd text-stable-dossr
```

### 2. Run on Google Colab (GPU Experiments)
All training and GPU evaluation notebooks live in `notebooks/` and read/write datasets and checkpoints from Google Drive (`/content/drive/MyDrive/lemmepass` — large weights and images are not stored in Git):

| Notebook | What It Runs |
| :--- | :--- |
| [`01_dossr_baseline.ipynb`](notebooks/01_dossr_baseline.ipynb) | Base DoSSR 10-seed study (`RealSRVal`, default vs. empty prompt) |
| [`02_realce_feasibility_check.ipynb`](notebooks/02_realce_feasibility_check.ipynb) | Audits `Real-CE` pairs and builds scene-disjoint train/val splits |
| [`03_lora_pilot_colab.ipynb`](notebooks/03_lora_pilot_colab.ipynb) | Initial 400-step pilot (`LoRA 2` vs. `LoRA 3`) |
| [`04_lora_sweep_and_2000step_colab.ipynb`](notebooks/04_lora_sweep_and_2000step_colab.ipynb) | Phase-2 $\lambda_{\text{cons}}$ sweep, FP32 gradient check, & 2,000-step curve |
| [`05_phase3_t499_and_maskonly_colab.ipynb`](notebooks/05_phase3_t499_and_maskonly_colab.ipynb) | Active-timestep gating (`t <= 499`) & mask-only consistency ablations |
| [`06_phase3_final_heldout_eval_colab.ipynb`](notebooks/06_phase3_final_heldout_eval_colab.ipynb) | Locked one-shot evaluation on `RealCE/val` & `RealSRVal` + 95% CIs |
| [`07_phase4_track1_drift_and_cosine_colab.ipynb`](notebooks/07_phase4_track1_drift_and_cosine_colab.ipynb) | `--lora-scale` (`0.75`) sweep, Cosine-LR diagnostic, & held-out `0.75` eval |
| [`08_phase4_track2_ccsr_baseline_colab.ipynb`](notebooks/08_phase4_track2_ccsr_baseline_colab.ipynb) | External `CCSR-v2` baseline inside an isolated `uv` Python 3.10 venv |
| [`09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb`](notebooks/09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb) | Matched-scale (`0.75`) `LoRA 1/2/3`, independent `seed=777` runs, stability-mode breakdown, & `CCSR-v2` VRAM/timing audit |

### 3. Local Setup (Evaluation & Stats — No GPU Needed)
Use this on macOS/Linux/Windows to run RapidOCR scoring, image quality metrics, stability-mode analysis, or scene-clustered bootstrap CIs:

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

*(Note: `requirements.txt` comes from macOS Apple Silicon; on Windows/CUDA machines, install a matching `torch` + `torchvision` build first from [pytorch.org](https://pytorch.org/get-started/locally/).)*

---

## Folder Guide

- `src/` — Core DoSSR compatibility helpers and text-masked consistency loss (`src/lora_text_loss.py`)
- `scripts/` — CLI runners for LoRA training, `CCSR-v2`, RapidOCR text evaluation, PSNR/SSIM/LPIPS, stability-mode analysis, and 95% CIs
- `configs/` — YAML experiment configs and fixed evaluation seeds (`configs/seeds_10.yaml`)
- `notebooks/` — Step-by-step Colab notebooks (`01`–`09`)
- `data/` — Tracked bounding-box CSVs and leak-free `Real-CE` split manifest (`data/realce_splits_manifest.json`)
- `results/` — Tracked metric CSVs and summaries organized by phase (`phase1_baseline/`, `phase1_pilot/`, `phase2/`, `phase3/`)
- `docs/` — Cleanly grouped documentation:
  - `docs/paper/` — Final revised Springer LNCS report (`main.tex`, `main.pdf`, `main.md`, figures & bibliography; 20 pages)
  - `docs/slides/` — Presentation decks & Vietnamese scripts: simplified 17-slide talk (`docs/slides/simplified/main.{tex,pdf}`, `presentation_script_vi.md`) and full 21-slide backup (`final_presentation.{tex,pdf}`)
  - `docs/fact_sheets/` — Verified experimental data sheets (`Phase 1–5`, including `fact_sheet_phase5.md` and `phase2_train_val_scene_pair_ids.csv`)
  - `docs/guides/` — Environment setup and related-work notes (`setup_notes.md`, `related_methods_ccsr_pnfs_tadisr.md`)
  - `docs/figures/` — Standalone validation trajectory curve PNGs

---

## Report, Slides & Team

*All code, experiments, and data fact sheets are finalized; the written report and presentation slides are undergoing final wording polish ahead of submission.*

- **Final Report (Revised, Springer LNCS, 20 pages):** [`docs/paper/main.tex`](docs/paper/main.tex) · [`docs/paper/main.pdf`](docs/paper/main.pdf) · [`docs/paper/main.md`](docs/paper/main.md)
- **Simplified Presentation (17 slides, 20-minute talk):** [`docs/slides/simplified/main.tex`](docs/slides/simplified/main.tex) · [`docs/slides/simplified/main.pdf`](docs/slides/simplified/main.pdf) · [`docs/slides/simplified/presentation_script_vi.md`](docs/slides/simplified/presentation_script_vi.md)
- **Full Presentation Backup (21 slides):** [`docs/slides/final_presentation.tex`](docs/slides/final_presentation.tex) · [`docs/slides/final_presentation.pdf`](docs/slides/final_presentation.pdf) · [`docs/slides/presentation_script_full_vi.md`](docs/slides/presentation_script_full_vi.md)
- **Verified Data Fact Sheets:** [`docs/fact_sheets/fact_sheet_for_report.md`](docs/fact_sheets/fact_sheet_for_report.md) · [`docs/fact_sheets/fact_sheet_phase5.md`](docs/fact_sheets/fact_sheet_phase5.md)

**Team 1 (`LEMMEPASS`) — SC203 Scientific Methods (Class 25A02), University of Science, VNU-HCM**
- **Hoàng Nguyên Anh** (`25125002`) — Pipeline, GPU runs & LoRA infrastructure
- **Huỳnh Trần Gia Hân** (`25125042`) — Text annotation, qualitative crops & evaluation
- **Hồ Quang Minh** (`25125060`) — OCR calibration, loss design & stats
- **Nguyễn Phan Minh Nhật** (`25125033`) — Whole-image metrics, figures, paper & slides
- **Mentor:** **Nguyễn Trọng Thuận**
