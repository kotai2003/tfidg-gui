# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

The actual codebase lives in the nested `TF-IDG/` directory (it is a separate git repo — the outer folder is just a workspace wrapper containing `00.docs/`, `01.reports/`, `skills/`, and `TF-IDG/`). All commands below assume CWD is `TF-IDG/`.

## Project

TF-IDG: Training-Free Industrial Defect Generation with Diffusion Models (ICCV 2025). Given a reference defect image+mask and a clean target image+mask, it synthesizes a realistic defective version of the target. The generation pipeline is **training-free**: it reuses a pretrained AnyDoor checkpoint and steers it via attention sharing and DDIM inversion. A separate downstream module trains/evaluates an anomaly localization U-Net on the generated data (this part *is* trained).

## Environment & checkpoints

- Python 3.8.5, torch 2.0.0. Install with `pip install -r requirements.txt`. `environment.yaml` is the conda alternative.
- Required checkpoints (gitignored, must be placed manually in `./checkpoint/`):
  - `./checkpoint/epoch=1-step=8687.ckpt` — AnyDoor (ModelScope / HuggingFace)
  - `./checkpoint/dinov2_vitg14_pretrain.pth` — DINOv2 ViT-G/14
  - `./iseg/coarse_mask_refine.pth` — interactive segmentation refiner (already present in repo)
- Paths are wired in `configs/inference.yaml` → `configs/anydoor.yaml` (DINOv2 path is hardcoded at `configs/anydoor.yaml:83`).

## Common commands

Run defect generation (auto-picks GPU with most free memory):
```bash
bash run.sh                    # or: bash shell/run.sh
python run_inference.py        # direct invocation
```

Before running `run_inference.py`, set `dataset_path` near the bottom of the file (`run_inference.py:341`) to your MVTec root. The script iterates over `{dataset_path}/{category}/test/{defect_class}` and writes results under `./Result/MVTec_few/{category}/{test,ground_truth,source}/{defect_class}/`.

Anomaly localization (trains/evaluates a U-Net on generated defects):
```bash
bash shell/localization.sh     # edit paths inside first
# train
python anomaly_detection/train-localization.py --generated_data_path <path> --mvtec_path <path> \
    --save_path ./anomaly_detection/checkpoints/mvtec/localization \
    --epochs 200 --numbers 500 --sample_name all
# test
python anomaly_detection/test-localization.py --mvtec_path <path> \
    --checkpoint_path ./anomaly_detection/checkpoints/mvtec/localization --sample_name all
```

The Cog wrapper (`predict.py`, `cog.yaml`) exists but targets the upstream AnyDoor model on Replicate, not TF-IDG specifically.

## Architecture

The generation pipeline (`run_inference.py` → `inference_single_image`) is the core. It:

1. **Preprocesses ref + target** (`process_pairs`): crops via mask bbox, expands, pads to square, resizes ref→224×224 and target→512×512, builds a Sobel high-frequency "collage" of the ref pasted into the target's defect region. Output dict keys: `ref`, `jpg` (target), `hint` (collage+mask, 4ch), `ref_background`, `mask`, `ref_mask`, plus crop-back metadata (`extra_sizes`, `tar_box_yyxx_crop`, `tar_box_yyxx`).
2. **Encodes** ref via DINOv2 (cross-attn condition) and the collage via ControlNet (concat condition).
3. **Two DDIM inversions** of the VAE-encoded latents: one for `ref_background` (`x0_tar`), one for the clean target (`x0`). Both produce per-step latent trajectories saved in `latents_list` / `ori_latents_list`.
4. **Attention sharing** via `atten/shareatten.py`: `ShareSelfAttentionControl` is registered into the LDM through `regiter_attention_editor_ldm` to inject K/V from the ref trajectory into the target's self-attention during sampling. `start_step=25` controls when sharing kicks in.
5. **DDIM sampling** (`cldm/ddim_hacked.py`) with extra args specific to this paper: `energy_score`, `ref_latents`, `tar_latents`, `ref_mask`, `adain_weight`, `x0_tar`, `adaptive_mask`. The custom sampler also instantiates a second `MyControledUnetmodel` (`atten/feature_extraction.py`) used as a feature estimator — separate from the main `model`.
6. **Crop back** (`crop_back`) pastes the 512×512 prediction back into the original target image at the original bbox, then `raw_background[y1:y2,x1:x2]` is overwritten so only the defect region changes.

### Module boundaries

- `cldm/` — ControlLDM and ControlNet definitions (`cldm.py`), the patched DDIM sampler with inversion + energy score + AdaIN (`ddim_hacked.py`), model factory (`model.py`), verbosity/sliced-attention hacks (`hack.py`).
- `ldm/` — Stable Diffusion / LDM backbone (autoencoder, U-Net, attention, encoders). `FrozenDinoV2Encoder` lives in `ldm/modules/encoders/modules.py` and is the cross-attention conditioner.
- `atten/` — TF-IDG's training-free contributions: `shareatten.py` (attention editor + register hook), `feature_extraction.py` (parallel U-Net used by the sampler for feature estimation), `anomaly_map.py`, `resnet.py`.
- `iseg/` — Coarse mask refinement model (loaded only when `use_interactive_seg` is truthy in config).
- `dinov2/` — Vendored facebookresearch/dinov2; not modified.
- `datasets/` — `data_utils.py` holds the geometry helpers (`pad_to_square`, `expand_image_mask`, `get_bbox_from_mask`, `box_in_box`, `expand_bbox`, `box2squre`, `sobel`, `extract_foreground_mask`, `seg_mask_random_placement_region`, `compose_images`, `get_next_image_index`). `base.py` is the training-time dataset class (unused by inference).
- `anomaly_detection/` — Self-contained downstream task: `DiscriminativeSubNetwork` U-Net, `MVTec_Anomaly_Detection` / `MVTecDRAEMTestDataset_partial` loaders, focal+SSIM loss. Reports AUROC / AP / F1 / PRO via `au_pro_util.py` and writes `result.csv`.

### Config flow

`run_inference.py` loads `configs/inference.yaml`, which points to `configs/anydoor.yaml`. The latter is instantiated via `instantiate_from_config` (target: `cldm.cldm.ControlLDM`) with the DINOv2 weight path embedded at line 83. Toggling `save_memory: True` in `inference.yaml` triggers fp16 weights, sliced attention, and CPU↔GPU shuttling via `model.low_vram_shift` — keep this in mind when modifying the sampler.

### Sampler-specific quirks

- `ddim_hacked.DDIMSampler` is *not* a drop-in for `ldm/models/diffusion/ddim.py` — it constructs its own `MyControledUnetmodel` on init and `.sample()` accepts TF-IDG-specific kwargs (`energy_score`, `ref_latents`, `tar_latents`, `ref_mask`, `adain_weight`, `x0_tar`, `adaptive_mask`). When changing call sites, expect mismatches with the upstream LDM API.
- Attention editing is global state: every generation calls `regiter_attention_editor_ldm(model, editor)` then `editor.reset()` at the end. Skipping the reset leaks step counters into the next image.

## GPU selection

Both shell scripts run `nvidia-smi --query-gpu=memory.free` + awk to pick the freest GPU and export `CUDA_VISIBLE_DEVICES`. The Python entry points themselves do not select a device, so on Windows / non-bash environments either set `CUDA_VISIBLE_DEVICES` manually or run via WSL.
