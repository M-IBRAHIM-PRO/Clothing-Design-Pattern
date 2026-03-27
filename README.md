# Train DreamBooth LoRA for Clothing Designs

This project contains a Google Colab notebook, [`Train_Dreambooth_LoRA_.ipynb`](./Train_Dreambooth_LoRA_.ipynb), for fine-tuning **Stable Diffusion XL (SDXL)** with **DreamBooth + LoRA** on a custom clothing-design dataset.

The notebook is designed for a lightweight SDXL personalization workflow:

- upload your own clothing or fabric design images
- rename and preview the dataset
- auto-caption images with BLIP
- train an SDXL DreamBooth LoRA using Hugging Face `diffusers`
- optionally upload the trained LoRA to the Hugging Face Hub
- run inference with the trained model
- optionally save generated images to Google Drive

## What The Notebook Does

The notebook follows this sequence:

1. Checks GPU availability with `nvidia-smi`.
2. Installs the required training dependencies.
3. Installs the latest `diffusers` from GitHub.
4. Downloads the SDXL DreamBooth LoRA training script:
   - `train_dreambooth_lora_sdxl.py`
5. Uploads your local training images into a `./design/` folder in Colab.
6. Renames uploaded files into a consistent naming pattern.
7. Previews the dataset as an image grid.
8. Generates captions for each image using `Salesforce/blip-image-captioning-base`.
9. Writes captions to `design/metadata.jsonl` in Hugging Face dataset format.
10. Configures `accelerate`.
11. Logs in to Hugging Face.
12. Launches SDXL DreamBooth LoRA training.
13. Uploads the trained LoRA output to the Hugging Face Hub.
14. Loads the SDXL base pipeline for inference.
15. Generates an image from a prompt.
16. Optionally mounts Google Drive and saves generated outputs.

## Environment

This notebook is written for **Google Colab** and assumes:

- a CUDA-enabled GPU runtime
- access to Colab upload widgets
- optional access to Google Drive
- a Hugging Face account and token for model upload

## Dependencies Installed In The Notebook

The notebook installs these packages during execution:

- `bitsandbytes`
- `transformers`
- `accelerate`
- `peft`
- `diffusers` from GitHub `main`
- `datasets==2.19.1`
- `pyarrow==14.0.2`
- `fsspec==2024.6.1` and later `fsspec==2024.5.0`

Core model components used:

- Base model: `stabilityai/stable-diffusion-xl-base-1.0`
- VAE: `madebyollin/sdxl-vae-fp16-fix`
- Caption model: `Salesforce/blip-image-captioning-base`

## Dataset Format

The notebook creates a local dataset directory:

```text
/content/design/
```

Images are uploaded there and then captioned into a `metadata.jsonl` file like this:

```json
{"file_name":"design.jpg","prompt":"a photo of a clothing design pattren, ..."}
```

Important dataset assumptions in the notebook:

- image preview and caption generation currently look for `*.jpg`
- if your files are PNG or another format, those cells should be adjusted
- the dataset is referenced during training as `--dataset_name="design"`

## Step-By-Step Notebook Flow

### 1. Setup

The notebook starts by:

- checking GPU availability
- installing dependencies
- installing `diffusers` from source
- downloading the official Hugging Face SDXL DreamBooth LoRA training script

### 2. Upload Images

You upload images from your local machine using Colab:

```python
uploaded_images = files.upload()
```

Images are stored in:

```text
./design/
```

### 3. Rename Files

The notebook renames files inside `/content/design` to a simple sequential pattern such as:

```text
design.jpg
design(1).jpg
design(2).jpg
```

This helps normalize file naming before captioning and training.

### 4. Preview Images

A helper function builds an image grid so you can visually inspect the uploaded examples before training.

### 5. Auto-Caption With BLIP

The notebook loads BLIP and generates one caption per image. It then prepends a custom concept prefix:

```python
caption_prefix = "a photo of a clothing design pattren, "
```

Each caption is written to `metadata.jsonl` under the `prompt` field.

This means training uses per-image custom captions instead of relying only on a single shared instance prompt.

### 6. Prepare Training

The notebook:

- clears BLIP from memory
- runs `accelerate config default`
- prompts you to log in with `notebook_login()`

### 7. Train The LoRA

The main training cell launches the downloaded script with these notebook defaults:

```bash
accelerate launch train_dreambooth_lora_sdxl.py \
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" \
  --pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix" \
  --dataset_name="design" \
  --output_dir="clothe_multipleDesigns_LoRA" \
  --caption_column="prompt" \
  --instance_prompt="a photo of a clothing design pattren" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=3 \
  --gradient_checkpointing \
  --learning_rate=1e-4 \
  --snr_gamma=5.0 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --mixed_precision="fp16" \
  --use_8bit_adam \
  --max_train_steps=500 \
  --checkpointing_steps=717 \
  --seed="0"
```

### 8. Push To Hugging Face Hub

After training, the notebook:

- computes `repo_id`
- creates the repository if needed
- generates a model card
- uploads the local `output_dir`

This is useful when Colab training succeeds but the session is memory-constrained during final packaging.

### 9. Inference

For inference, the notebook loads the SDXL base model and VAE, sends the pipeline to CUDA, and generates an image from a prompt.

Example prompt from the notebook:

```text
a photo of a clothing design pattren, a green and white polka dot fabric with red flower
```

### 10. Save To Google Drive

The final cells optionally:

- mount Google Drive
- create `/content/drive/My Drive/design-generated`
- save the generated image with a timestamped filename

## Outputs

Typical outputs produced by the notebook include:

- uploaded dataset in `./design/`
- `./design/metadata.jsonl`
- LoRA training artifacts in `clothe_multipleDesigns_LoRA/`
- optional Hugging Face Hub repository containing the LoRA weights
- optional generated images in Google Drive

## Notes And Gotchas

A few notebook-specific details are worth knowing before you run it:

### 1. The notebook is clearly Colab-oriented

It uses:

- `google.colab.files`
- `notebook_login()`
- Drive mounting under `/content/drive`

If you want to run it outside Colab, several cells will need adaptation.

### 2. The caption prefix contains a spelling typo

The notebook uses:

```text
a photo of a clothing design pattren,
```

Because the same phrase is also used for training and prompting, it is internally consistent, but you may want to change `pattren` to `pattern` everywhere before training a new model.

### 3. Inference does not currently load LoRA weights

The inference section includes this line:

```python
# pipe.load_lora_weights(repo_id)
```

It is commented out. That means the notebook, as written, loads the SDXL base model but does not actually apply the trained LoRA during inference unless you uncomment and configure that line.

### 4. `output_dir` is inconsistent in one later cell

Training uses:

```text
clothe_multipleDesigns_LoRA
```

But the upload-prep cell later sets:

```text
clothe_multipleDxesign_LoRA
```

Notice the extra `x` in `Dxesign`. These should match, or Hub upload and later references can fail.

### 5. Image globbing is limited to `.jpg`

Preview and caption collection use `*.jpg`. If your dataset includes `.png`, `.jpeg`, or mixed formats, you should broaden those glob patterns.

### 6. Checkpointing may never trigger with the current defaults

The notebook sets:

- `--max_train_steps=500`
- `--checkpointing_steps=717`

Since checkpointing happens after the checkpoint interval, no intermediate checkpoint may be saved before training ends.

## Recommended Improvements Before Training

If you plan to reuse this notebook, these small fixes will make it more reliable:

- change `pattren` to `pattern`
- make `output_dir` identical in all cells
- uncomment and configure `pipe.load_lora_weights(...)` for inference
- support image formats beyond `.jpg`
- choose a `checkpointing_steps` value lower than `max_train_steps`
- consider using a more descriptive concept token if you want multiple styles or brands

## Who This Is For

This notebook is useful if you want to:

- train an SDXL LoRA on your own clothing or textile designs
- build a reusable style adapter for apparel concepts
- prototype design generation in Colab without building a full training pipeline from scratch

## File In This Repository

- [`Train_Dreambooth_LoRA_.ipynb`](./Train_Dreambooth_LoRA_.ipynb): the end-to-end Colab notebook for dataset prep, captioning, training, upload, inference, and image export

## Quick Summary

In short, this notebook is a practical Colab workflow for turning a folder of clothing design images into a DreamBooth LoRA trained on SDXL, with optional Hugging Face Hub publishing and basic inference support.
