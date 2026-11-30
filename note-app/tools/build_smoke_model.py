"""Export a deterministic randomly initialized pair for workflow checks."""

import sys

import torch

from note_app.encoding import Limits
from note_app.export import export_pair
from note_app.networks import Actor, Reconstruction

torch.manual_seed(10)
torch.set_num_threads(2)
export_pair(
    Actor(), Reconstruction(), sys.argv[1], model_id="note-transformer-smoke",
    limits=Limits(), provenance={"initialization": "random", "seed": 10},
)
