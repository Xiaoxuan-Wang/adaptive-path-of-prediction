"""Paired training on a portable corpus with work-level validation."""

import json
import math
import os
import random
import tempfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock, Timeout
from safetensors.torch import load_file

from .analysis import json_bytes, write_atomic
from .export import export_pair
from .inference import reconstruction_inputs
from .model_files import read_manifest, sha256
from .networks import Actor, Reconstruction, ReconstructionLoss
from .training import CHUNK, GAMMA, GROUPS, SIBLINGS


def _cosine(step, total, peak):
    fraction = (step - 1) / max(1, total - 1)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * fraction)))


def _set_rate(optimizer, rate):
    for group in optimizer.param_groups:
        group["lr"] = rate


@torch.no_grad()
def _orders(actor, rows, generator, count=SIBLINGS):
    device = torch.device(generator.device)
    n = len(rows)
    if actor is None:
        return torch.rand((count, n), generator=generator, device=device).argsort(dim=1).cpu().tolist()
    packed = torch.as_tensor(rows, device=device).expand(count, -1, -1)
    valid = torch.ones((count, n), dtype=torch.bool, device=device)
    retained = valid.clone()
    prepared = actor.prepare(packed, valid)
    order = []
    for _ in range(n - 1):
        probabilities = actor.from_prepared(prepared, valid, retained)
        action = torch.multinomial(probabilities, 1, generator=generator)
        retained.scatter_(1, action, False)
        order.append(action.squeeze(1))
    order.append(retained.int().argmax(1))
    return torch.stack(order, dim=1).cpu().tolist()


def _score_batches(rows, order, quarters, device):
    for start in range(0, len(order) - 1, CHUNK):
        steps = range(start, min(start + CHUNK, len(order) - 1))
        context, visible, target = reconstruction_inputs(rows, order, steps, quarters)
        yield steps, tuple(torch.from_numpy(value).to(device) for value in (context, visible, target))


def _position_weights(n, device):
    return torch.arange(n - 1, 0, -1, device=device, dtype=torch.float32) / (n * n)


@torch.no_grad()
def _score(model, rows, orders, limits, device):
    return torch.stack([
        torch.cat([model(*batch) for _, batch in _score_batches(rows, order, limits.target_quarters, device)])
        for order in orders
    ])


def _actor_gradient(actor, reconstruction, corpus, generator, limits, device):
    weighted_total = 0.0
    for rows in corpus:
        orders = _orders(actor, rows, generator)
        costs = _score(reconstruction, rows, orders, limits, device)
        weights = _position_weights(len(rows), device)
        discounts = GAMMA ** torch.arange(len(rows) - 1, device=device)
        reward = -costs * weights * discounts
        returns = reward.flip(1).cumsum(1).flip(1)
        advantage = returns - (returns.sum(dim=0) - returns) / (len(orders) - 1)
        weighted_total += -float(reward.sum(dim=1).mean())
        rows_device = torch.from_numpy(rows).to(device)
        for sibling, order in enumerate(orders):
            retained = torch.ones((len(rows), len(rows)), dtype=torch.bool, device=device)
            deletion = torch.as_tensor(order, device=device)
            depth = torch.arange(len(rows), device=device)
            retained[:, deletion] = depth[:, None] <= depth[None, :]
            for start in range(0, len(rows) - 1, CHUNK):
                stop = min(start + CHUNK, len(rows) - 1)
                masks = retained[start:stop]
                initial = rows_device.expand(stop - start, -1, -1)
                probabilities = actor(initial, torch.ones_like(masks), masks)
                chosen = probabilities.gather(1, deletion[start:stop, None]).squeeze(1)
                policy_loss = -(chosen.clamp_min(1e-30).log() * advantage[sibling, start:stop]).sum()
                (policy_loss / (len(corpus) * len(orders))).backward()
    return weighted_total / len(corpus)


def _reconstruction_gradient(actor, reconstruction, corpus, generator, limits, device):
    weighted_total = 0.0
    for rows in corpus:
        weights = _position_weights(len(rows), device)
        orders = _orders(actor, rows, generator)
        for order in orders:
            for steps, batch in _score_batches(rows, order, limits.target_quarters, device):
                ce = reconstruction(*batch)
                weighted = (weights[steps.start : steps.stop] * ce).sum() / (len(corpus) * len(orders))
                weighted.backward()
                weighted_total += float(weighted.detach())
    return weighted_total


@torch.no_grad()
def _validate(actor, reconstruction, sources, limits, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed + 811)
    by_work = defaultdict(list)
    for work, rows in sources:
        orders = _orders(actor, rows, rng, count=2)
        costs = _score(reconstruction, rows, orders, limits, device)
        weighted = (costs * _position_weights(len(rows), device)).sum(1).mean().item()
        by_work[work].append(weighted)
    means = {work: sum(values) / len(values) for work, values in by_work.items()}
    return sum(means.values()) / len(means), means


def _save(path, packet):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(packet, stream)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _state(network):
    return {name: tensor.detach().cpu().clone() for name, tensor in network.state_dict().items()}


def train(corpus, manifest, limits, args):
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".training.lock", timeout=0):
            _train(corpus, manifest, limits, args, output)
    except Timeout as exc:
        raise ValueError(f"Another training run is writing to {output}.") from exc


def _train(corpus, manifest, limits, args, output):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose --device cpu or use a CUDA-enabled PyTorch environment.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    choose = random.Random(args.seed + 19)
    generators = [torch.Generator(device=device).manual_seed(args.seed + offset) for offset in (23, 29)]
    init_manifest = None
    checkpoint = output / "checkpoint.pt"
    if args.resume:
        if not checkpoint.is_file():
            raise ValueError(f"No checkpoint to resume in {output}.")
        packet = torch.load(checkpoint, map_location="cpu", weights_only=True)
        init_manifest = packet["config"]["initial_model"]
    elif any(path.name != ".training.lock" for path in output.iterdir()):
        raise ValueError(f"{output} contains files. Use --resume or a new output directory.")

    actor = Actor()
    teacher = Reconstruction(target_quarters=limits.target_quarters)
    if args.init_model and not args.resume:
        directory, init_manifest = read_manifest(args.init_model, training=True)
        if init_manifest["limits"]["target_quarters"] != limits.target_quarters:
            raise ValueError("The initial checkpoint and requested onset range must match. Check --long.")
        actor.load_state_dict(load_file(directory / "actor.safetensors"), strict=True)
        teacher.load_state_dict(load_file(directory / "reconstruction.safetensors"), strict=True)
    actor = actor.to(device).eval()
    teacher = teacher.to(device).eval()
    reconstruction = ReconstructionLoss(teacher)
    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.learning_rate)
    teacher_opt = torch.optim.AdamW(teacher.parameters(), lr=args.learning_rate)
    config = {
        "limits": asdict(limits), "steps": args.steps, "warmup_steps": args.warmup_steps,
        "seed": args.seed, "learning_rate": args.learning_rate, "validate_every": args.validate_every,
        "device": str(device), "torch_version": str(torch.__version__),
        "initial_model": init_manifest, "corpus_sha256": sha256(json_bytes(manifest)),
    }
    completed = 0
    metrics = []
    selected = None
    if args.resume:
        if config != packet["config"]:
            raise ValueError("Training settings or corpus changed. Resume with the original options.")
        completed = packet["completed"]
        actor.load_state_dict(packet["actor"])
        teacher.load_state_dict(packet["teacher"])
        actor_opt.load_state_dict(packet["actor_optimizer"])
        teacher_opt.load_state_dict(packet["teacher_optimizer"])
        choose.setstate(packet["work_rng"])
        for rng, state in zip(generators, packet["path_rng"], strict=True):
            rng.set_state(state)
        selected = packet["selected"]
        metrics = packet["metrics"]

    source = [np.asarray(rows, dtype=np.int64) for _, rows in corpus["train"]]
    validation = [(work, np.asarray(rows, dtype=np.int64)) for work, rows in corpus["validation"]]
    write_atomic(output / "corpus.json", json_bytes(manifest))
    write_atomic(output / "config.json", json_bytes(config))
    total_steps = args.warmup_steps + args.steps
    for step in range(completed + 1, total_steps + 1):
        batch = choose.choices(source, k=GROUPS)
        warm = step <= args.warmup_steps
        actor_ce = None
        if not warm:
            _set_rate(actor_opt, _cosine(step - args.warmup_steps, args.steps, args.learning_rate))
            actor_opt.zero_grad(set_to_none=True)
            actor_ce = _actor_gradient(actor, reconstruction, batch, generators[0], limits, device)
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            actor_opt.step()
        _set_rate(teacher_opt, _cosine(step, total_steps, args.learning_rate))
        teacher_opt.zero_grad(set_to_none=True)
        teacher_ce = _reconstruction_gradient(None if warm else actor, reconstruction, batch, generators[1], limits, device)
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0, error_if_nonfinite=True)
        teacher_opt.step()
        if not warm and ((step - args.warmup_steps) % args.validate_every == 0 or step == total_steps):
            metric, work_metrics = _validate(actor, reconstruction, validation, limits, device, args.seed)
            metrics.append({"step": step, "weighted_validation_ce": metric, "works": work_metrics})
            if selected is None or metric < selected["weighted_validation_ce"]:
                selected = {
                    "step": step, "weighted_validation_ce": metric,
                    "actor": _state(actor), "teacher": _state(teacher),
                }
        if step == 1 or step % 20 == 0 or step == total_steps or (metrics and metrics[-1]["step"] == step):
            _save(checkpoint, {
                "completed": step, "config": config, "actor": actor.state_dict(), "teacher": teacher.state_dict(),
                "actor_optimizer": actor_opt.state_dict(), "teacher_optimizer": teacher_opt.state_dict(),
                "work_rng": choose.getstate(), "path_rng": [rng.get_state() for rng in generators],
                "metrics": metrics, "selected": selected,
            })
            write_atomic(output / "validation.json", json_bytes(metrics))
            print(json.dumps({
                "step": step, "stage": "warmup" if warm else "alternating",
                "actor_path_weighted_ce": actor_ce, "reconstruction_weighted_ce": teacher_ce,
            }), flush=True)

    model_path = output / "model"
    model_id = f"note-transformer-custom-{config['corpus_sha256'][:10]}-{args.seed}"
    provenance = {
        "selected_step": selected["step"], "corpus_sha256": config["corpus_sha256"],
        "weighted_validation_ce": selected["weighted_validation_ce"],
        "initial_model_id": init_manifest["model_id"] if init_manifest else None,
    }
    actor.load_state_dict(selected["actor"])
    teacher.load_state_dict(selected["teacher"])
    if model_path.exists():
        _, deployed = read_manifest(model_path)
        if deployed["model_id"] != model_id or deployed["provenance"] != provenance:
            raise ValueError(f"Existing exported model in {model_path} does not match the selection.")
    else:
        export_pair(actor, teacher, model_path, model_id=model_id, limits=limits, provenance=provenance)
    card = (
        f"# {model_id}\n\n"
        f"Selected update {selected['step']} using mean weighted validation cross-entropy across "
        f"{manifest['validation_works']} held-out work(s).\n\n"
        f"Training corpus manifest SHA-256 {config['corpus_sha256']}.\n\n"
        f"Initialization {provenance['initial_model_id'] or 'random weights'}.\n\n"
        "The corpus split and validation curve are in corpus.json and validation.json.\n"
    )
    write_atomic(output / "MODEL.md", card.encode())
    print(f"Model ready at {model_path}.", flush=True)
