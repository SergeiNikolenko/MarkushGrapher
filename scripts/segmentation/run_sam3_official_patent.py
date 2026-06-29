#!/usr/bin/env python3
"""Run the official facebookresearch SAM3 image API over a patent PDF."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import fitz
import numpy as np
import torch
from PIL import Image, ImageDraw
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--bpe-path", required=True, type=Path)
    parser.add_argument("--prompt", default="chemical structure")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--confidence-threshold", type=float, default=0.35)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--save-page-images", action="store_true")
    parser.add_argument("--save-masks", action="store_true")
    return parser.parse_args()


def render_page(page: fitz.Page, dpi: int) -> Image.Image:
    zoom = dpi / 72.0
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def normalize_masks(masks: torch.Tensor) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        return masks[:, 0]
    return masks


def draw_overlay(image: Image.Image, masks: torch.Tensor, boxes: torch.Tensor, scores: torch.Tensor) -> Image.Image:
    masks = normalize_masks(masks)
    overlay = image.convert("RGBA")
    rng = np.random.default_rng(42)
    palette = rng.integers(40, 230, size=(max(len(masks), 1), 3), dtype=np.uint8)

    for idx, mask_tensor in enumerate(masks):
        mask = mask_tensor.detach().cpu().numpy().astype(bool)
        color = tuple(int(c) for c in palette[idx]) + (90,)
        color_img = Image.new("RGBA", image.size, color)
        alpha = Image.fromarray(mask.astype(np.uint8) * 120, mode="L")
        transparent = Image.new("RGBA", image.size, (0, 0, 0, 0))
        overlay.alpha_composite(Image.composite(color_img, transparent, alpha))

    draw = ImageDraw.Draw(overlay)
    for idx, (box_tensor, score_tensor) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = [float(v) for v in box_tensor.detach().cpu().tolist()]
        color = tuple(int(c) for c in palette[idx]) + (255,)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        draw.text((x1 + 3, max(0, y1 - 14)), f"{idx}:{float(score_tensor):.2f}", fill=color)

    return overlay.convert("RGB")


def mask_area(mask_tensor: torch.Tensor) -> int:
    return int(mask_tensor.detach().cpu().to(torch.int64).sum().item())


def write_summary(output_dir: Path, manifest: dict, records_path: Path) -> None:
    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records_by_page = Counter(record["page"] for record in records)
    page_rows = []
    for page in range(1, manifest["document_page_count"] + 1):
        page_records = [record for record in records if record["page"] == page]
        scores = [record["score"] for record in page_records]
        areas = [record["mask_area_px"] for record in page_records]
        page_rows.append(
            {
                "page": page,
                "instances": records_by_page[page],
                "max_score": max(scores) if scores else "",
                "mean_score": (sum(scores) / len(scores)) if scores else "",
                "total_mask_area_px": sum(areas),
                "overlay": f"overlays/page_{page:04d}_overlay.png",
            }
        )

    page_summary_path = output_dir / "sam3_page_summary.csv"
    with page_summary_path.open("w", newline="", encoding="utf-8") as page_summary_file:
        writer = csv.DictWriter(page_summary_file, fieldnames=list(page_rows[0].keys()))
        writer.writeheader()
        writer.writerows(page_rows)

    scores = [record["score"] for record in records]
    summary = {
        "run_id": output_dir.name,
        "document_page_count": manifest["document_page_count"],
        "processed_page_count": manifest["processed_page_count"],
        "total_instances": len(records),
        "pages_with_instances": sum(1 for row in page_rows if row["instances"] > 0),
        "pages_without_instances": sum(1 for row in page_rows if row["instances"] == 0),
        "max_instances_on_page": max(row["instances"] for row in page_rows),
        "top_pages_by_instances": sorted(
            [
                {"page": row["page"], "instances": row["instances"]}
                for row in page_rows
            ],
            key=lambda row: row["instances"],
            reverse=True,
        )[:20],
        "score_stats": {
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "mean": (sum(scores) / len(scores)) if scores else None,
            "median": statistics.median(scores) if scores else None,
        },
        "files": {
            "records_jsonl": str(records_path),
            "page_summary_csv": str(page_summary_path),
            "manifest": str(output_dir / "manifest.json"),
            "overlays_dir": str(output_dir / "overlays"),
        },
    }
    (output_dir / "sam3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(
        bpe_path=str(args.bpe_path),
        device=device,
        eval_mode=True,
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
    )
    processor = Sam3Processor(
        model,
        resolution=args.resolution,
        device=device,
        confidence_threshold=args.confidence_threshold,
    )

    doc = fitz.open(args.pdf)
    page_count = len(doc)
    run_page_count = min(page_count, args.max_pages) if args.max_pages else page_count
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pdf": str(args.pdf),
        "output_dir": str(args.output_dir),
        "checkpoint": str(args.checkpoint),
        "bpe_path": str(args.bpe_path),
        "runtime": "facebookresearch/sam3",
        "prompt": args.prompt,
        "dpi": args.dpi,
        "resolution": args.resolution,
        "confidence_threshold": args.confidence_threshold,
        "device": device,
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
            page_number = page_index + 1
            page_stem = f"page_{page_number:04d}"
            page_image_path = pages_dir / f"{page_stem}.png"
            overlay_path = overlays_dir / f"{page_stem}_overlay.png"

            image = render_page(doc[page_index], args.dpi)
            if args.save_page_images:
                image.save(page_image_path)

            with torch.inference_mode():
                if device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        state = processor.set_image(image)
                        state = processor.set_text_prompt(args.prompt, state)
                else:
                    state = processor.set_image(image)
                    state = processor.set_text_prompt(args.prompt, state)

            masks = normalize_masks(state["masks"])
            boxes = state["boxes"]
            scores = state["scores"]
            total_instances += len(masks)
            draw_overlay(image, masks, boxes, scores).save(overlay_path)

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
                    "score": float(score_tensor.detach().cpu().float().item()),
                    "bbox_xyxy": [float(v) for v in box_tensor.detach().cpu().tolist()],
                    "mask_area_px": mask_area(mask_tensor),
                    "page_image": str(page_image_path) if args.save_page_images else None,
                    "overlay": str(overlay_path),
                    "mask": str(mask_path) if mask_path else None,
                }
                records_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            records_file.flush()
            print(
                json.dumps(
                    {
                        "event": "page_done",
                        "page": page_number,
                        "instances": len(masks),
                        "seconds": round(time.time() - page_started, 2),
                        "total_instances": total_instances,
                    }
                ),
                flush=True,
            )

    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["elapsed_seconds"] = round(time.time() - started, 2)
    manifest["total_instances"] = total_instances
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_summary(args.output_dir, manifest, records_path)


if __name__ == "__main__":
    main()
