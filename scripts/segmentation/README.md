# SAM3 patent segmentation

This folder contains command-line helpers for running SAM3 segmentation over a
patent PDF and writing per-page overlays plus JSONL records.

## Official facebookresearch runtime

Use `run_sam3_official_patent.py` when the Hugging Face `facebook/sam3` gated
repository is not directly available. It uses the official
`facebookresearch/sam3` Python package and a local checkpoint.

Example setup:

```bash
python3 -m venv sam3-env
. sam3-env/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install pymupdf pillow numpy==1.26.4 huggingface_hub safetensors tqdm
pip install git+https://github.com/facebookresearch/sam3.git
pip install einops hydra-core omegaconf submitit pandas pycocotools
python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download("1038lab/sam3", "sam3.pt", local_dir="models/1038lab-sam3")
PY
```

Run over a full PDF:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/segmentation/run_sam3_official_patent.py \
  --pdf /path/to/WO2014149164A1.pdf \
  --output-dir outputs/WO2014149164A1-sam3 \
  --checkpoint models/1038lab-sam3/sam3.pt \
  --bpe-path sam3-env/lib/python3.12/site-packages/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --prompt "chemical structure" \
  --dpi 120 \
  --confidence-threshold 0.35
```

Outputs:

- `manifest.json`
- `sam3_records.jsonl`
- `sam3_page_summary.csv`
- `sam3_summary.json`
- `overlays/page_XXXX_overlay.png`
- optional `pages/` and `masks/` files when `--save-page-images` or
  `--save-masks` are set.

## Transformers runtime

Use `run_sam3_patent.py` only when the running account has accepted access to
the gated Hugging Face model, for example `facebook/sam3` or `facebook/sam3.1`.

```bash
HF_TOKEN=... CUDA_VISIBLE_DEVICES=0 python scripts/segmentation/run_sam3_patent.py \
  --pdf /path/to/WO2014149164A1.pdf \
  --output-dir outputs/WO2014149164A1-sam3-hf \
  --model-id facebook/sam3 \
  --prompt "chemical structure" \
  --dpi 120 \
  --threshold 0.35
```

If Hugging Face returns `403 Forbidden`, the token is valid but the account is
not authorized for the gated SAM3 repository.
