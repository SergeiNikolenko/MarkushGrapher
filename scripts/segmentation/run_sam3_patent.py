#!/usr/bin/env python3
"""Run SAM3 text-prompted segmentation over every page of a patent PDF."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import fitz
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Sam3Model, Sam3Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--prompt", default="chemical structure")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--save-page-images", action="store_true")
    parser.add_argument("--save-masks", action="store_true")
    return parser.parse_args()


def render_page(page: fitz.Page, dpi: int) -> Image.Image:
    zoom = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def draw_overlay(image: Image.Image, masks: torch.Tensor, boxes: torch.Tensor, scores: torch.Tensor) -> Image.Image:
    overlay = image.convert("RGBA")
    rng = np.random.default_rng(42)
    palette = rng.integers(40, 230, size=(max(len(masks), 1), 3), dtype=np.uint8)

    for idx, mask_tensor in enumerate(masks):
        mask = mask_tensor.detach().cpu().numpy().astype(bool)
        color = tuple(int(c) for c in palette[idx]) + (85,)
        color_img = Image.new("RGBA", image.size, color)
        alpha = Image.fromarray((mask.astype(np.uint8) * 120), mode="L")
        overlay.alpha_composite(Image.composite(color_img, Image.new("RGBA", image.size, (0, 0, 0, 0)), alpha))

    draw = ImageDraw.Draw(overlay)
    for idx, (box_tensor, score_tensor) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = [float(v) for v in box_tensor.detach().cpu().tolist()]
        color = tuple(int(c) for c in palette[idx]) + (255,)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1 + 3, max(0, y1 - 14)), f"{idx}:{float(score_tensor):.2f}", fill=color)

    return overlay.convert("RGB")


def mask_area(mask_tensor: torch.Tensor) -> int:
    return int(mask_tensor.detach().cpu().to(torch.int64).sum().item())


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = args.output_dir / "pages"
    overlays_dir = args.output_dir / "overlays"
    masks_dir = args.output_dir / "masks"
    records_path = args.output_dir / "sam3_records.jsonl"
    pages_dir.mkdir(exist_ok=True)
    overlays_dir.mkdir(exist_ok=True)
    if args.save_masks:
        masks_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = Sam3Processor.from_pretrained(args.model_id)
    model = Sam3Model.from_pretrained(args.model_id, torch_dtype=dtype).to(device).eval()

    doc = fitz.open(args.pdf)
    page_count = len(doc)
    run_page_count = min(page_count, args.max_pages) if args.max_pages else page_count

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pdf": str(args.pdf),
        "output_dir": str(args.output_dir),
        "model_id": args.model_id,
        "prompt": args.prompt,
        "dpi": args.dpi,
        "threshold": args.threshold,
        "mask_threshold": args.mask_threshold,
        "device": str(device),
        "dtype": str(dtype),
        "document_page_count": page_count,
        "processed_page_count": run_page_count,
        "records_jsonl": str(records_path),
        "save_page_images": args.save_page_images,
        "save_masks": args.save_masks,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total_instances = 0
    started = time.time()
    with records_path.open("w", encoding="utf-8") as records_file:
        for page_index in range(run_page_count):
            page_started = time.time()
            image = render_page(doc[page_index], args.dpi)
            page_number = page_index + 1
            page_stem = f"page_{page_number:04d}"
            page_image_path = pages_dir / f"{page_stem}.png"
            overlay_path = overlays_dir / f"{page_stem}_overlay.png"
            if args.save_page_images:
                image.save(page_image_path)

            inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=args.threshold,
                mask_threshold=args.mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]

            masks = results["masks"]
            boxes = results["boxes"]
            scores = results["scores"]
            total_instances += len(masks)

            overlay = draw_overlay(image, masks, boxes, scores)
            overlay.save(overlay_path)

            for instance_index, (mask_tensor, box_tensor, score_tensor) in enumerate(zip(masks, boxes, scores)):
                mask_path = None
                if args.save_masks:
                    mask_path = masks_dir / f"{page_stem}_instance_{instance_index:03d}.png"
                    mask_img = Image.fromarray(mask_tensor.detach().cpu().numpy().astype(np.uint8) * 255, mode="L")
                    mask_img.save(mask_path)

                record = {
                    "page": page_number,
                    "instance": instance_index,
                    "prompt": args.prompt,
                    "score": float(score_tensor.detach().cpu().item()),
                    "bbox_xyxy": [float(v) for v in box_tensor.detach().cpu().tolist()],
                    "mask_area_px": mask_area(mask_tensor),
                    "page_image": str(page_image_path) if args.save_page_images else None,
                    "overlay": str(overlay_path),
                    "mask": str(mask_path) if mask_path else None,
                }
                records_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            records_file.flush()

            elapsed = time.time() - page_started
            print(
                json.dumps(
                    {
                        "event": "page_done",
                        "page": page_number,
                        "instances": len(masks),
                        "seconds": round(elapsed, 2),
                        "total_instances": total_instances,
                    }
                ),
                flush=True,
            )

    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["elapsed_seconds"] = round(time.time() - started, 2)
    manifest["total_instances"] = total_instances
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
