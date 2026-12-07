"""Balanced NM fine-tuning with resumable plain-PyTorch checkpoints (V3 cell 11).

Baseline behavior is preserved when spatial augmentation is disabled.
Optional spatial transforms run only in BalancedNMBatches.augment.
Former notebook globals are now explicit arguments:
``src``, ``sequence_length``, ``loss_diagnostic_seed``, ``loss_diagnostic_batches``,
``loss_eval_every_epochs``. Saved state/protocol formats are identical, so V4 can
resume a V3 ``last.pt`` (same settings and fingerprint).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .evaluate import evaluate_model
from .utils import atomic_json, atomic_torch_save, progress


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BalancedNMBatches:
    def __init__(
        self,
        src,
        records,
        poses,
        identities,
        clips_per_id,
        augmented_views,
        seed,
        flip_time=0.5,
        flip_lr=0.5,
        sequence_length=60,
        spatial_augmentation=None,
    ):
        if identities < 2 or clips_per_id < 1 or augmented_views < 1:
            raise ValueError("Need at least two identities and positive clips/views per batch")
        if clips_per_id * augmented_views < 2:
            raise ValueError("Each identity needs at least two examples in every SupCon batch")
        self.src = src
        self.spatial_augmentation = spatial_augmentation
        self.sequence_length = sequence_length
        self.records, self.poses = records, poses
        self.identities, self.clips_per_id = identities, clips_per_id
        self.augmented_views = augmented_views
        self.flip_time, self.flip_lr = flip_time, flip_lr
        self.rng = np.random.default_rng(seed)
        self.by_subject = defaultdict(list)
        for idx, record in enumerate(records):
            self.by_subject[record["subject"]].append(idx)
        self.subjects = sorted(self.by_subject)
        if identities > len(self.subjects):
            raise ValueError("identities_per_batch exceeds the number of training identities")
        if any(len(indices) < clips_per_id for indices in self.by_subject.values()):
            raise ValueError("Not enough distinct training clips for clips_per_id")
        self.labels = {s: i for i, s in enumerate(self.subjects)}
        graph = src.Graph("oumvlp")
        self.graph = graph
        self.multi = src.MultiInput(graph.connect_joint, graph.center, enabled=True)

    def augment(self, pose):
        T = self.sequence_length
        x = pose.clone()
        if torch.rand(()) < self.flip_time:
            x = x.flip(0)
        # Include the last possible contiguous crop, unlike the release's off-by-one random crop.
        start = int(torch.randint(0, len(x) - T + 1, ()).item())
        x = x[start : start + T]
        if torch.rand(()) < self.flip_lr:
            x = x[:, self.graph.flip_idx]
        data = SimpleNamespace(x=x)
        if self.spatial_augmentation is not None:
            data = self.spatial_augmentation(data)
        result = self.multi(data).x
        if result.shape != (T, 18, 3, 5) or not torch.isfinite(result).all():
            raise ValueError("Invalid training features")
        return result

    def next_batch(self):
        subjects = self.rng.choice(self.subjects, self.identities, replace=False)
        inputs, labels = [], []
        for subject in subjects:
            indices = self.rng.choice(self.by_subject[subject], self.clips_per_id, replace=False)
            for idx in indices:
                for _ in range(self.augmented_views):
                    inputs.append(self.augment(self.poses[int(idx)]))
                    labels.append(self.labels[subject])
        return torch.stack(inputs), torch.tensor(labels, dtype=torch.long)


def supcon_euclidean(embeddings, labels, temperature=0.01):
    """The release's SupCon variant: negative Euclidean distance of L2-normalized embeddings."""
    if temperature <= 0 or embeddings.ndim != 2 or len(embeddings) != len(labels):
        raise ValueError("Invalid SupCon arguments")
    z = F.normalize(embeddings, p=2, dim=1)
    logits = -torch.cdist(z, z, p=2) / temperature
    diagonal = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = labels[:, None].eq(labels[None, :]) & ~diagonal
    negative = ~labels[:, None].eq(labels[None, :])
    if not torch.all(positive.any(1)) or not torch.all(negative.any(1)):
        raise ValueError("Every SupCon anchor needs another same-ID example and a different ID")
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    denominator = torch.logsumexp(logits.masked_fill(diagonal, -torch.inf), dim=1, keepdim=True)
    log_probability = logits - denominator
    per_anchor = -log_probability.masked_fill(~positive, 0).sum(1) / positive.sum(1)
    # The official implementation uses AvgNonZeroReducer.
    nonzero = per_anchor[per_anchor > 0]
    return nonzero.mean() if len(nonzero) else embeddings.sum() * 0


def selected_tail_blocks(model, count):
    if not hasattr(model, "main_stream") or not hasattr(model, "fcn"):
        raise ValueError("Expected the verified ResGCN main_stream + fcn architecture")
    if type(count) is not int or not 1 <= count <= len(model.main_stream):
        raise ValueError(f"last_backbone_blocks must be between 1 and {len(model.main_stream)}")
    return list(range(len(model.main_stream) - count, len(model.main_stream)))


def set_training_mode(model, trainable_scope, last_backbone_blocks=None):
    if trainable_scope == "all":
        model.train()
    elif trainable_scope in {"projection", "last_blocks"}:
        model.eval()  # Frozen early BatchNorm statistics must not drift.
        model.fcn.train()
        if trainable_scope == "last_blocks":
            for idx in selected_tail_blocks(model, last_backbone_blocks):
                model.main_stream[idx].train()  # Update BN only inside the trainable late blocks.
    else:
        raise ValueError("trainable_scope must be all, projection, or last_blocks")


def configure_trainable(model, scope, last_backbone_blocks=None):
    if scope == "all":
        model.requires_grad_(True)
    elif scope in {"projection", "last_blocks"}:
        model.requires_grad_(False)
        model.fcn.requires_grad_(True)
        if scope == "last_blocks":
            for idx in selected_tail_blocks(model, last_backbone_blocks):
                model.main_stream[idx].requires_grad_(True)
    else:
        raise ValueError("trainable_scope must be all, projection, or last_blocks")
    return [p for p in model.parameters() if p.requires_grad]


def trainable_manifest(model, scope, last_backbone_blocks=None):
    tail = selected_tail_blocks(model, last_backbone_blocks) if scope == "last_blocks" else []
    return {
        "scope": scope,
        "last_backbone_blocks": last_backbone_blocks if tail else None,
        "total_main_stream_blocks": len(model.main_stream),
        "trainable_main_stream_indices": list(range(len(model.main_stream))) if scope == "all" else tail,
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameter_names": [name for name, p in model.named_parameters() if p.requires_grad],
        "frozen_parameter_names": [name for name, p in model.named_parameters() if not p.requires_grad],
        "batchnorm_policy": "all update"
        if scope == "all"
        else ("late selected blocks update; early backbone stays eval" if tail else "all backbone BN frozen"),
    }


def rng_snapshot(sampler):
    return {
        "python": random.getstate(),
        "numpy": sampler.rng.bit_generator.state,
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(saved, sampler):
    random.setstate(saved["python"])
    sampler.rng.bit_generator.state = saved["numpy"]
    torch.set_rng_state(saved["torch_cpu"].cpu())
    if torch.cuda.is_available() and saved["torch_cuda"]:
        if len(saved["torch_cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([x.cpu() for x in saved["torch_cuda"]])
        else:
            print("GPU count changed. Weights and optimizer resume, but CUDA RNG continuity differs.")


def training_fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fresh_state(config, fingerprint):
    return {
        "format_version": 1,
        "config": config,
        "fingerprint": fingerprint,
        "next_epoch": 1,
        "next_step": 0,
        "global_step": 0,
        "epoch_loss_sum": 0.0,
        "epoch_loss_count": 0,
        "best_dev_rank1": None,
        "best_epoch": None,
        "history": [],
        "complete": False,
    }


def save_training_checkpoint(path, model, optimizer, scheduler, sampler, state, local_dir):
    value = dict(state)
    value.update(
        model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        optimizer_state=optimizer.state_dict(),
        scheduler_state=scheduler.state_dict(),
        rng=rng_snapshot(sampler),
    )
    atomic_torch_save(value, path, local_dir)


def restore_training_checkpoint(path, model, optimizer, scheduler, sampler, fingerprint):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("format_version") != 1 or value.get("fingerprint") != fingerprint:
        raise ValueError("Checkpoint/configuration mismatch. Keep settings fixed to resume, or choose a new run_name.")
    model.load_state_dict(value["model_state"], strict=True)
    optimizer.load_state_dict(value["optimizer_state"])
    scheduler.load_state_dict(value["scheduler_state"])
    restore_rng(value["rng"], sampler)
    return {k: v for k, v in value.items() if k not in {"model_state", "optimizer_state", "scheduler_state", "rng"}}


def make_loss_diagnostics(
    sampler,
    eval_features,
    eval_records,
    config,
    run_dir,
    *,
    loss_diagnostic_seed,
    loss_diagnostic_batches,
    loss_eval_every_epochs,
):
    """Fixed, equal P×K batches with distinct clips, centered inputs, no augmentation/TTA."""
    src, T = sampler.src, sampler.sequence_length
    if config["mode"] != "dev":
        raise ValueError("Loss diagnostics must not receive final-test data")
    if set(sampler.subjects) & {r["subject"] for r in eval_records}:
        raise ValueError("Train and validation identities overlap")
    identities = sampler.identities
    clips = sampler.clips_per_id
    if clips < 2:
        raise ValueError("Fixed loss diagnostics need clips_per_id>=2 for same-ID positives")
    batches = {}
    keys = {}
    for name, records, seed_offset in [("train", sampler.records, 1000), ("val", eval_records, 2000)]:
        groups = defaultdict(list)
        for idx, r in enumerate(records):
            groups[r["subject"]].append(idx)
        subjects = sorted(groups)
        if len(subjects) < identities or any(len(indices) < clips for indices in groups.values()):
            raise ValueError("Not enough validation/train identities or distinct clips for matched loss P×K")
        rng = np.random.default_rng(loss_diagnostic_seed + seed_offset)
        labels = {subject: idx for idx, subject in enumerate(subjects)}
        batches[name] = []
        keys[name] = []
        for _ in range(loss_diagnostic_batches):
            indices = []
            batch_labels = []
            for subject in rng.choice(subjects, identities, replace=False):
                chosen = rng.choice(groups[subject], clips, replace=False)
                indices.extend(int(i) for i in chosen)
                batch_labels.extend([labels[subject]] * clips)
            if name == "train":
                tensors = [
                    sampler.multi(
                        SimpleNamespace(
                            x=src.Aug.SelectSequenceCenter(T)(SimpleNamespace(x=sampler.poses[idx].clone())).x
                        )
                    ).x
                    for idx in indices
                ]
                inputs = torch.stack(tensors)
            else:
                inputs = eval_features[indices].clone()
            batches[name].append((inputs, torch.tensor(batch_labels, dtype=torch.long)))
            keys[name].append([records[idx]["relative"] for idx in indices])
    protocol = {
        "version": "fixed-centered-PK-SupCon-v1",
        "sequence_length": T,
        "identities_per_batch": identities,
        "clips_per_id": clips,
        "batches_per_split": loss_diagnostic_batches,
        "seed": loss_diagnostic_seed,
        "every_epochs": loss_eval_every_epochs,
        "temperature": config["temperature"],
        "train_data_sha256": config.get("train_data_sha256"),
        "eval_data_sha256": config.get("eval_data_sha256"),
        "clips": keys,
        "mode": "model.eval, centered crops, no random augmentation, no TTA",
        "interpretation": "fixed-batch diagnostic estimate; not full validation loss; compare train-eval vs val-eval",
    }
    path = Path(run_dir) / "loss_diagnostic_protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError(
            "Loss diagnostic sampling settings differ from this run. Keep them fixed or use a new run_name."
        )
    atomic_json(path, protocol)
    return batches


def fixed_eval_losses(model, batches, temperature):
    # Preserve every module's mode: partial fine-tuning mixes eval early blocks and train late blocks.
    previous_modes = {module: module.training for module in model.modules()}
    previous_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    try:
        model.eval()
        values = {}
        with torch.inference_mode():
            for name, fixed_batches in batches.items():
                losses = []
                for inputs, labels in fixed_batches:
                    device = next(model.parameters()).device
                    embedding, _ = model(inputs.to(device))
                    loss = supcon_euclidean(embedding.reshape(len(inputs), 128), labels.to(device), temperature)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite diagnostic SupCon loss")
                    losses.append(float(loss))
                values[f"{name}_eval_loss"] = float(np.mean(losses))
        return values
    finally:
        for module, mode in previous_modes.items():
            module.training = mode
        torch.set_rng_state(previous_rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)


def fit_nm(
    src,
    model,
    sampler,
    config,
    run_dir,
    eval_features=None,
    eval_records=None,
    resume=True,
    local_dir=None,
    stop_after_epochs=None,
    stop_after_steps=None,
    initial_dev_score=None,
    loss_diagnostics=None,
    loss_eval_every_epochs=1,
):
    sequence_length = config["sequence_length"]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    local_dir = Path(local_dir or run_dir / "local_checkpoint_work")
    mode = config["mode"]
    if mode not in {"dev", "final"}:
        raise ValueError("Training mode must be dev or final")
    if mode == "final" and (eval_features is not None or eval_records is not None or loss_diagnostics is not None):
        raise ValueError("Final-mode training must not receive test data or test labels")
    if mode == "dev" and (eval_features is None or eval_records is None):
        raise ValueError("Dev mode requires validation data for checkpoint selection")
    if set(sampler.subjects) != set(config["train_subjects"]):
        raise ValueError("Training sampler identities do not match the declared training split")
    if set(config["train_subjects"]) & set(config["eval_subjects"]):
        raise ValueError("Training and evaluation identities must be disjoint")
    if mode == "dev" and {r["subject"] for r in eval_records} != set(config["eval_subjects"]):
        raise ValueError("Validation identities do not match the declared development split")
    epochs, steps = config["epochs"], config["steps_per_epoch"]
    if epochs < 1 or steps < 1:
        raise ValueError("Positive epochs and steps_per_epoch are required")
    parameters = configure_trainable(model, config["trainable_scope"], config.get("last_backbone_blocks"))
    optimizer = torch.optim.Adam(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=config["min_learning_rate"])
    fingerprint = training_fingerprint(config)
    last_path, best_path = run_dir / "last.pt", run_dir / "best_dev.pt"
    if last_path.exists():
        if not resume:
            raise FileExistsError("This run already has last.pt. Enable resume or choose a new run_name.")
        state = restore_training_checkpoint(last_path, model, optimizer, scheduler, sampler, fingerprint)
        print(f"Resume epoch {state['next_epoch']}, step {state['next_step']}, global step {state['global_step']}")
    else:
        state = fresh_state(config, fingerprint)
        atomic_json(run_dir / "training_config.json", config)
        if mode == "dev":
            if initial_dev_score is None:
                _, initial = evaluate_model(
                    src, model, eval_features, eval_records, sequence_length, config["eval_batch_size"], config["tta"]
                )
            else:
                initial = {"mean": float(initial_dev_score)}  # same released model / data / protocol
            state.update(best_dev_rank1=initial["mean"], best_epoch=0)
            initial_losses = (
                fixed_eval_losses(model, loss_diagnostics, config["temperature"]) if loss_diagnostics else {}
            )
            state["history"].append(
                {
                    "epoch": 0,
                    "train_loss": None,
                    "dev_rank1_percent": initial["mean"],
                    "learning_rate": config["learning_rate"],
                    "global_step": 0,
                    **initial_losses,
                }
            )
            print(f"Initial development Rank-1: {initial['mean']:.2f}%")
            save_training_checkpoint(best_path, model, optimizer, scheduler, sampler, state, local_dir)
        save_training_checkpoint(last_path, model, optimizer, scheduler, sampler, state, local_dir)
    final_target = config.get("final_selected_epoch")
    final_path = run_dir / f"final_epoch{final_target:03d}.pt" if final_target else None
    if final_target is not None and not 1 <= final_target <= epochs:
        raise ValueError("final_selected_epoch must be between 1 and epochs")
    if mode == "final" and final_target and state.get("final_stop_reached") and final_path.exists():
        print(f"Predeclared final epoch {final_target} already reached. Reusing {final_path.name}.")
        return state, final_path
    if state["complete"]:
        print("Training already complete. Reusing saved checkpoint.")
        return state, best_path if mode == "dev" else last_path
    if stop_after_epochs is not None and state["next_epoch"] > stop_after_epochs:
        print("Already reached stop_after_epoch. Increase it or set it to None to continue.")
        return state, None
    invocation_steps = 0
    try:
        while state["next_epoch"] <= epochs:
            epoch = state["next_epoch"]
            set_training_mode(model, config["trainable_scope"], config.get("last_backbone_blocks"))
            learning_rate = float(optimizer.param_groups[0]["lr"])
            bar = progress(range(state["next_step"], steps), desc=f"{mode} epoch {epoch}/{epochs}", leave=False)
            for step in bar:
                x, labels = sampler.next_batch()
                device = next(model.parameters()).device
                x, labels = x.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                embedding, _ = model(x)
                embedding = embedding.reshape(len(x), 128)
                if not torch.isfinite(embedding).all() or torch.any(embedding.norm(dim=1) <= 0):
                    raise FloatingPointError("Non-finite or zero-norm training embeddings")
                loss = supcon_euclidean(embedding, labels, config["temperature"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss. Last completed checkpoint remains available.")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    parameters, config["gradient_clip_norm"], error_if_nonfinite=True
                )
                optimizer.step()
                value = float(loss.detach())
                state["epoch_loss_sum"] += value
                state["epoch_loss_count"] += 1
                state["next_step"] = step + 1
                state["global_step"] += 1
                invocation_steps += 1
                if hasattr(bar, "set_postfix"):
                    bar.set_postfix(loss=f"{value:.3f}", grad=f"{float(gradient_norm):.2f}")
                interval = config["checkpoint_every_steps"]
                if interval and state["global_step"] % interval == 0:
                    save_training_checkpoint(last_path, model, optimizer, scheduler, sampler, state, local_dir)
                if stop_after_steps is not None and invocation_steps >= stop_after_steps and state["next_step"] < steps:
                    save_training_checkpoint(last_path, model, optimizer, scheduler, sampler, state, local_dir)
                    print("Paused at the configured per-session update budget. Rerun with resume=True.")
                    return state, None
            mean_loss = state["epoch_loss_sum"] / state["epoch_loss_count"]
            dev_score = None
            if mode == "dev" and (epoch % config["eval_every_epochs"] == 0 or epoch == epochs):
                _, result = evaluate_model(
                    src, model, eval_features, eval_records, sequence_length, config["eval_batch_size"], config["tta"]
                )
                dev_score = result["mean"]
            diagnostic_losses = {}
            if loss_diagnostics and (epoch % loss_eval_every_epochs == 0 or epoch == epochs):
                diagnostic_losses = fixed_eval_losses(model, loss_diagnostics, config["temperature"])
            scheduler.step()
            state["history"].append(
                {
                    "epoch": epoch,
                    "train_loss": mean_loss,
                    "dev_rank1_percent": dev_score,
                    "learning_rate": learning_rate,
                    "global_step": state["global_step"],
                    **diagnostic_losses,
                }
            )
            state.update(
                next_epoch=epoch + 1, next_step=0, epoch_loss_sum=0.0, epoch_loss_count=0, complete=epoch == epochs
            )
            if dev_score is not None and (state["best_dev_rank1"] is None or dev_score > state["best_dev_rank1"]):
                state.update(best_dev_rank1=dev_score, best_epoch=epoch)
                save_training_checkpoint(best_path, model, optimizer, scheduler, sampler, state, local_dir)
            save_training_checkpoint(last_path, model, optimizer, scheduler, sampler, state, local_dir)
            pd.DataFrame(state["history"]).to_csv(run_dir / "training_history.csv", index=False)
            print(
                f"Epoch {epoch}: loss={mean_loss:.4f}"
                + (
                    f", development Rank-1={dev_score:.2f}%, best epoch={state['best_epoch']}"
                    if dev_score is not None
                    else ""
                ),
                flush=True,
            )
            if diagnostic_losses:
                print(
                    f"  Fixed-batch train-eval loss={diagnostic_losses['train_eval_loss']:.4f}, "
                    f"validation-eval loss={diagnostic_losses['val_eval_loss']:.4f}",
                    flush=True,
                )
            if mode == "final" and final_target and epoch == final_target:
                state["final_stop_reached"] = True
                save_training_checkpoint(final_path, model, optimizer, scheduler, sampler, state, local_dir)
                save_training_checkpoint(last_path, model, optimizer, scheduler, sampler, state, local_dir)
                print(f"Reached predeclared final epoch {epoch} (of a {epochs}-epoch schedule); evaluating it.")
                return state, final_path
            if stop_after_epochs is not None and epoch >= stop_after_epochs and not state["complete"]:
                print("Paused after the configured epoch. Rerun with resume=True to continue.")
                return state, None
            if stop_after_steps is not None and invocation_steps >= stop_after_steps and not state["complete"]:
                print("Paused at the configured per-session update budget. Rerun with resume=True.")
                return state, None
    except KeyboardInterrupt:
        # A manual interrupt may occur between optimizer updates. Restore the latest committed state on resume.
        print("Interrupted. Resume from the most recent committed last.pt checkpoint.")
        raise
    return state, best_path if mode == "dev" else last_path
