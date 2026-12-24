from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "training")]

from review_runtime import (
    build_model,
    build_split_dataset,
    forward_batch,
    iter_samples,
    load_config,
    move_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the review codebook/layout model on InternScenes samples."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "album_train.yaml"))
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="outputs/review_infer")
    parser.add_argument("--reference-bank", help="External DINO .meta.pt bank with aligned layout projections")
    parser.add_argument(
        "--candidate-ids",
        help="JSON list of unique candidate row IDs; RGB pairwise models allow any nonempty size",
    )
    parser.add_argument(
        "--teacher-force-shape",
        action="store_true",
        help="Use GT code IDs for projection conditioning (validation-compatible mode).",
    )
    return parser.parse_args()


def override_candidates(batch, candidate_ids, *, external_bank=False):
    batch["candidate_ids"] = candidate_ids.to(batch["images"].device).unsqueeze(0)
    for key in ("reference_features", "reference_images", "reference_image_indices", "reference_directions",
                "target_candidate_index", "layout_references"):
        batch.pop(key, None)
    if external_bank:
        batch.pop("bank_ids", None)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    config = load_config(args.config)
    model = build_model(config, args.checkpoint, device)
    external_ids = None
    if args.reference_bank:
        if not args.candidate_ids or args.teacher_force_shape:
            raise ValueError("External bank inference requires --candidate-ids and predicted shape conditioning")
        from album.model.reference_bank import bind_reference_bank
        bind_reference_bank(model, args.reference_bank)
    if args.candidate_ids:
        external_ids = torch.tensor(json.loads(Path(args.candidate_ids).read_text()), dtype=torch.long)
        matcher = model.instance_latent_decoder.reference_candidates
        expected = matcher.candidate_count
        variable = getattr(matcher, 'supports_variable_eval_candidates', False)
        if (
            external_ids.ndim != 1
            or len(external_ids) == 0
            or (not variable and len(external_ids) != expected)
            or len(external_ids.unique()) != len(external_ids)
        ):
            width = "a nonempty list of" if variable else f"exactly {expected}"
            raise ValueError(
                f"Candidate JSON must contain {width} unique row IDs"
            )
    dataset, common = build_split_dataset(config, args.split)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    with torch.inference_mode():
        for index, batch_cpu in iter_samples(
            dataset,
            common,
            start_index=args.sample_index,
            limit=args.limit,
        ):
            batch = move_batch(batch_cpu, device)
            if external_ids is not None:
                override_candidates(batch, external_ids, external_bank=bool(args.reference_bank))
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                predictions = forward_batch(
                    model,
                    batch,
                    teacher_force_shape=args.teacher_force_shape,
                )
            cpu_predictions = {
                key: value.detach().cpu()
                for key, value in predictions.items()
                if torch.is_tensor(value)
            }
            from album.model.reference_bank import predicted_asset_ids
            pred_ids = predicted_asset_ids(cpu_predictions)
            output_path = output_dir / f"sample_{index:06d}.pt"
            torch.save(
                {
                    "sample_index": index,
                    "predictions": cpu_predictions,
                    "predicted_code_id": pred_ids,
                    "seq_name": batch_cpu.get("seq_name"),
                    "frame_ids": batch_cpu.get("ids"),
                },
                output_path,
            )
            summary = {
                "sample_index": index,
                "output": str(output_path),
                "predicted_code_id": pred_ids.tolist(),
                "layout": cpu_predictions["layout"].float().tolist(),
            }
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False))

    (output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
