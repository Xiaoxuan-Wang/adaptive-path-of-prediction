"""Export both models from one verified training checkpoint."""

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import onnx
import torch
from safetensors.torch import save_file

from .encoding import ENCODING_VERSION, NPITCH, Limits
from .model_files import DEFAULT_MODEL_ID, GRAPH_NAMES, TRAINING_NAMES, file_sha256
from .networks import ACTOR_DIMS, DENOISER_DIMS, Actor, Reconstruction, ReconstructionLoss


def export_pair(actor, reconstruction, directory, *, model_id, limits, provenance):
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Choose a new model directory. {directory} already exists.")

    rows = torch.tensor([[[t, 144 + t // 480, 480, t, 1920, 4, 4] for t in (0, 480, 960)]])
    valid = torch.ones((1, 3), dtype=torch.bool)
    retained = torch.tensor([[True, False, True]])
    queries = rows.clone()
    queries[:, 0, 1:3] = torch.tensor([NPITCH, 0])
    target = torch.tensor([[limits.target_quarters, 0, 145, 479]])
    axes = {0: "batch", 1: "notes"}
    with tempfile.TemporaryDirectory(prefix=".export-", dir=directory.parent) as staging:
        stage = Path(staging) / "model"
        stage.mkdir()
        actor.eval()
        reconstruction.eval()
        for model, inputs, names, output, dynamic, graph, tensors in (
            (actor, (rows, valid, retained), ["rows", "valid", "retained"], "probabilities",
             {"rows": axes, "valid": axes, "retained": axes, "probabilities": axes}, GRAPH_NAMES[0], TRAINING_NAMES[0]),
            (ReconstructionLoss(reconstruction), (queries, valid, target), ["rows", "valid", "target"], "ce",
             {"rows": axes, "valid": axes, "target": {0: "batch"}, "ce": {0: "batch"}}, GRAPH_NAMES[1], TRAINING_NAMES[1]),
        ):
            model = model.cpu().eval()
            torch.onnx.export(
                model, inputs, str(stage / graph), input_names=names, output_names=[output],
                dynamic_axes=dynamic, opset_version=17, dynamo=False,
            )
            onnx.checker.check_model(str(stage / graph))
            weights = model.model if isinstance(model, ReconstructionLoss) else model
            save_file({name: data.detach().contiguous() for name, data in weights.state_dict().items()}, stage / tensors)

        manifest = {
            "schema_version": 1,
            "model_id": model_id,
            "encoding": ENCODING_VERSION,
            "limits": asdict(limits),
            "architecture": {"actor": ACTOR_DIMS, "reconstruction": DENOISER_DIMS},
            "provenance": provenance,
            "files": {name: file_sha256(stage / name) for name in GRAPH_NAMES + TRAINING_NAMES},
        }
        (stage / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--long", action="store_true", help="Use the validated 16-measure model dimensions.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if file_sha256(args.checkpoint) != args.sha256:
        parser.error("Checkpoint checksum mismatch.")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    limits = Limits(16, 256, 128, 8) if args.long else Limits()
    actor = Actor()
    actor.load_state_dict(state["actor"], strict=True)
    reconstruction = Reconstruction(target_quarters=limits.target_quarters)
    reconstruction.load_state_dict(state["denoiser"], strict=True)
    export_pair(
        actor,
        reconstruction,
        args.out,
        model_id="note-transformer-1-w16m" if args.long else DEFAULT_MODEL_ID,
        limits=limits,
        provenance={"checkpoint_sha256": args.sha256, "selected_cycle": state["counters"]["cycle"]},
    )


if __name__ == "__main__":
    main()
