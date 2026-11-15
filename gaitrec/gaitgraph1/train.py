"""Version-08 training with explicit runtime dependencies; no work runs at import.

Source: run_training_phase L1053–1324; epoch zero/cycles L1327–1479.
Checkpoints preserve legacy fields and are for evaluation, not exact resumption.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from functools import partial
import random
import numpy as np
import torch
from tqdm.auto import tqdm
from .evaluate import (
    compute_comparable_supcon_loss,
    collect_eval_embeddings,
    evaluate_casia_b_rank1,
    train_subset_rank1,
)
from .report import write_training_history

write_history = write_training_history


def checkpoint_payload(
    *,
    cfg,
    model,
    epoch: int,
    phase_name: str,
    phase_epoch: int,
    metrics: dict,
    optimizer: torch.optim.Optimizer,
):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "phase": phase_name,
        "phase_epoch": phase_epoch,
        "network_name": cfg.network_name,
        "embedding_dim": cfg.embedding_dim,
        "train_subjects": list(cfg.train_subjects),
        "validation_subjects": list(cfg.eval_subjects),
        "reserved_test_subjects": list(cfg.reserved_test_subjects),
        "sequence_length": cfg.sequence_length,
        "short_sequence_policy": "GaitGraph2-style reflection padding for T<60",
        "experiment_mode": cfg.experiment,
        "phase1_epochs": cfg.phase1_epochs,
        "phase1_max_lr": cfg.phase1_max_lr,
        "phase2_epochs": cfg.phase2_epochs,
        "phase2_max_lr": cfg.phase2_max_lr,
        "weight_decay": cfg.weight_decay,
        "supcon_temperature": cfg.supcon_temperature,
        "comparable_supcon_policy": cfg.comparable_supcon_policy,
        "loss_eval_identities_per_batch": cfg.loss_eval_identities_per_batch,
        "loss_eval_samples_per_identity": cfg.loss_eval_samples_per_identity,
        "loss_eval_num_batches": cfg.loss_eval_num_batches,
        "metrics": metrics,
        "seed": cfg.seed,
    }


def save_checkpoint(
    path, *, cfg, model, epoch, phase_name, phase_epoch, metrics, optimizer
):
    """Atomically replace a completed checkpoint; preserve version-08 payload."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        checkpoint_payload(
            cfg=cfg,
            model=model,
            epoch=epoch,
            phase_name=phase_name,
            phase_epoch=phase_epoch,
            metrics=metrics,
            optimizer=optimizer,
        ),
        temporary,
    )
    temporary.replace(path)


def run_training_phase(
    phase_name: str,
    epochs: int,
    max_lr: float,
    optimizer: torch.optim.Optimizer,
    global_epoch_start: int,
    history: list,
    best_state: dict,
    *,
    runtime,
):
    cfg, model, criterion = runtime.cfg, runtime.model, runtime.criterion
    DEVICE, USE_AMP = runtime.device, runtime.use_amp
    train_loader = runtime.train_loader
    train_loss_loader, val_loss_loader = (
        runtime.train_loss_loader,
        runtime.val_loss_loader,
    )
    val_rank1_loader = runtime.val_rank1_loader
    compute_comparable_supcon_loss = runtime.loss
    collect_eval_embeddings = runtime.embeddings
    train_subset_rank1 = runtime.train_rank1
    save_checkpoint = runtime.save
    write_training_history = partial(write_history, path=cfg.training_history_path)
    if epochs <= 0:
        return global_epoch_start, history, best_state

    steps_this_epoch = (
        len(train_loader)
        if cfg.max_batches_per_epoch is None
        else min(len(train_loader), cfg.max_batches_per_epoch)
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=steps_this_epoch,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP,
    )

    global_epoch = global_epoch_start

    print("=" * 84)
    print(f"{phase_name}: {epochs} epochs, OneCycle max_lr={max_lr:g}")
    print("=" * 84)

    for phase_epoch in range(1, epochs + 1):
        global_epoch += 1
        model.train()

        total_loss = 0.0
        total_samples = 0
        retrieval_correct = 0
        retrieval_total = 0

        progress = tqdm(
            train_loader,
            desc=(f"{phase_name} {phase_epoch}/{epochs} (global {global_epoch})"),
            unit="batch",
        )

        for batch_index, ((view1, view2), labels) in enumerate(progress, start=1):
            if (
                cfg.max_batches_per_epoch is not None
                and batch_index > cfg.max_batches_per_epoch
            ):
                break

            view1 = view1.to(DEVICE, non_blocking=True)
            view2 = view2.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            batch_size = labels.size(0)
            points = torch.cat([view1, view2], dim=0)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP,
            ):
                features = model(points)

                f1, f2 = torch.split(
                    features,
                    [batch_size, batch_size],
                    dim=0,
                )

                contrastive_features = torch.stack([f1, f2], dim=1)
                loss = criterion(contrastive_features, labels)

            # Secondary training diagnostic retained from the previous script.
            with torch.no_grad():
                retrieval_features = features.detach().float()
                retrieval_labels = torch.cat([labels, labels], dim=0)

                distances = torch.cdist(
                    retrieval_features,
                    retrieval_features,
                    p=2,
                )
                distances.fill_diagonal_(float("inf"))

                indices = torch.arange(batch_size, device=distances.device)
                distances[indices, indices + batch_size] = float("inf")
                distances[indices + batch_size, indices] = float("inf")

                same_identity = retrieval_labels[:, None] == retrieval_labels[None, :]
                same_identity.fill_diagonal_(False)
                same_identity[indices, indices + batch_size] = False
                same_identity[indices + batch_size, indices] = False

                valid = same_identity.any(dim=1)
                nearest_indices = distances.argmin(dim=1)
                predicted_labels = retrieval_labels[nearest_indices]

                retrieval_correct += (
                    ((predicted_labels == retrieval_labels) & valid).sum().item()
                )
                retrieval_total += valid.sum().item()

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite optimization loss at epoch {global_epoch}"
                )
            scaler.scale(loss).backward()

            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            optimizer_step_skipped = scaler.get_scale() < scale_before
            if optimizer_step_skipped:
                print(
                    f"[AMP] Skipped optimizer update at epoch "
                    f"{global_epoch}, batch {batch_index}; "
                    "scheduler held."
                )
            else:
                scheduler.step()

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            running_retrieval_accuracy = (
                retrieval_correct / retrieval_total
                if retrieval_total > 0
                else float("nan")
            )

            progress.set_postfix(
                train_loss=f"{total_loss / total_samples:.4f}",
                retrieval=f"{running_retrieval_accuracy:.2%}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        if total_samples == 0:
            raise RuntimeError("Training epoch processed zero samples.")

        train_loss = total_loss / total_samples
        train_retrieval_accuracy = (
            retrieval_correct / retrieval_total if retrieval_total > 0 else float("nan")
        )

        # ----------------------------
        # Validation after every epoch
        # ----------------------------
        # Comparable train/validation loss: same deterministic preprocessing,
        # same P x K batch composition, and model.eval() for BOTH datasets.
        train_eval_loss = compute_comparable_supcon_loss(
            train_loss_loader,
            desc="Train eval SupCon",
        )
        if cfg.per_epoch_eval:
            val_loss = compute_comparable_supcon_loss(
                val_loss_loader,
                desc="Validation eval SupCon",
            )

            # Rank-1 still uses every validation sequence in the official
            # gallery/probe protocol; it is intentionally separate from the
            # sampled loss diagnostic.
            val_embeddings = collect_eval_embeddings(
                val_rank1_loader,
                desc="Validation Rank-1 embeddings",
            )
            val_result = evaluate_casia_b_rank1(
                val_embeddings, collect_predictions=False
            )
            val_rank1_means = val_result["rank1_means"]
            val_rank1_macro_mean = val_result["rank1_macro_mean"]

            # Same protocol, same identity count, but on TRAINING identities.
            train_sub_rank1_means, train_sub_rank1_macro_mean = train_subset_rank1(
                desc="Train-subset Rank-1 embeddings",
            )
        else:
            # cfg.split="final": the test set is never evaluated during training.
            val_loss = float("nan")
            val_rank1_means = np.full(3, np.nan)
            val_rank1_macro_mean = float("nan")
            train_sub_rank1_means = np.full(3, np.nan)
            train_sub_rank1_macro_mean = float("nan")

        learning_rate = float(scheduler.get_last_lr()[0])

        row = {
            "epoch": global_epoch,
            "phase": phase_name,
            "phase_epoch": phase_epoch,
            "learning_rate": f"{learning_rate:.12g}",
            "train_supcon_loss": f"{train_loss:.8f}",
            "train_eval_supcon_loss": f"{train_eval_loss:.8f}",
            "train_retrieval_accuracy": f"{train_retrieval_accuracy:.8f}",
            "val_supcon_loss": f"{val_loss:.8f}",
            "val_nm_rank1_percent": f"{val_rank1_means[0] * 100.0:.6f}",
            "val_bg_rank1_percent": f"{val_rank1_means[1] * 100.0:.6f}",
            "val_cl_rank1_percent": f"{val_rank1_means[2] * 100.0:.6f}",
            "val_mean_rank1_percent": f"{val_rank1_macro_mean * 100.0:.6f}",
            "train_subset_nm_rank1_percent": f"{train_sub_rank1_means[0] * 100.0:.6f}",
            "train_subset_bg_rank1_percent": f"{train_sub_rank1_means[1] * 100.0:.6f}",
            "train_subset_cl_rank1_percent": f"{train_sub_rank1_means[2] * 100.0:.6f}",
            "train_subset_mean_rank1_percent": f"{train_sub_rank1_macro_mean * 100.0:.6f}",
        }
        history.append(row)
        write_training_history(history)

        metrics = {
            "train_supcon_loss": float(train_loss),
            "train_eval_supcon_loss": float(train_eval_loss),
            "train_retrieval_accuracy": float(train_retrieval_accuracy),
            "val_supcon_loss": float(val_loss),
            "val_nm_rank1_percent": float(val_rank1_means[0] * 100.0),
            "val_bg_rank1_percent": float(val_rank1_means[1] * 100.0),
            "val_cl_rank1_percent": float(val_rank1_means[2] * 100.0),
            "val_mean_rank1_percent": float(val_rank1_macro_mean * 100.0),
            "learning_rate": learning_rate,
        }

        # No early stopping: these checkpoints do not interrupt training.
        # In cfg.split="final" val_* are NaN, so neither branch ever fires.
        if cfg.per_epoch_eval and val_loss < best_state["val_loss"]:
            best_state["val_loss"] = float(val_loss)
            best_state["val_loss_epoch"] = global_epoch
            save_checkpoint(
                cfg.best_val_loss_checkpoint,
                epoch=global_epoch,
                phase_name=phase_name,
                phase_epoch=phase_epoch,
                metrics=metrics,
                optimizer=optimizer,
            )
            print(
                f"  -> new best validation loss {val_loss:.6f} "
                f"at epoch {global_epoch}; saved {cfg.best_val_loss_checkpoint.name}"
            )

        if cfg.per_epoch_eval and val_rank1_macro_mean > best_state["val_rank1"]:
            best_state["val_rank1"] = float(val_rank1_macro_mean)
            best_state["val_rank1_epoch"] = global_epoch
            save_checkpoint(
                cfg.best_val_rank1_checkpoint,
                epoch=global_epoch,
                phase_name=phase_name,
                phase_epoch=phase_epoch,
                metrics=metrics,
                optimizer=optimizer,
            )
            print(
                f"  -> new best validation mean Rank-1 "
                f"{val_rank1_macro_mean * 100.0:.2f}% at epoch {global_epoch}; "
                f"saved {cfg.best_val_rank1_checkpoint.name}"
            )

        print(
            f"global_epoch={global_epoch:3d} | "
            f"{phase_name} epoch={phase_epoch:3d}/{epochs} | "
            f"train_opt_loss={train_loss:.5f} | "
            f"train_eval_loss={train_eval_loss:.5f} | "
            f"val_eval_loss={val_loss:.5f} | "
            f"val_rank1 NM={val_rank1_means[0] * 100.0:6.2f}% "
            f"BG={val_rank1_means[1] * 100.0:6.2f}% "
            f"CL={val_rank1_means[2] * 100.0:6.2f}% "
            f"mean={val_rank1_macro_mean * 100.0:6.2f}% | "
            f"train_subset_rank1 mean={train_sub_rank1_macro_mean * 100.0:6.2f}% | "
            f"lr={learning_rate:.3e}"
        )
        if cfg.run_until_epoch is not None and global_epoch >= cfg.run_until_epoch:
            print(
                f"[INFO] Reached selected stopping epoch "
                f"{cfg.run_until_epoch}; stopping training."
            )
            break

    return global_epoch, history, best_state


def train_cycles(runtime):
    cfg, model = runtime.cfg, runtime.model
    train_loss_loader, val_loss_loader = (
        runtime.train_loss_loader,
        runtime.val_loss_loader,
    )
    val_rank1_loader = runtime.val_rank1_loader
    compute_comparable_supcon_loss = runtime.loss
    collect_eval_embeddings = runtime.embeddings
    train_subset_rank1 = runtime.train_rank1
    save_checkpoint = runtime.save
    write_training_history = partial(write_history, path=cfg.training_history_path)
    run_phase = partial(run_training_phase, runtime=runtime)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.phase1_max_lr,
        weight_decay=cfg.weight_decay,
    )

    history = []
    best_state = {
        "val_loss": float("inf"),
        "val_loss_epoch": None,
        "val_rank1": float("-inf"),
        "val_rank1_epoch": None,
    }
    global_epoch = 0

    # -----------------------------------------------------------------------------
    # Epoch-0 baseline BEFORE any optimizer update.
    # This is useful when checking whether train/validation losses start on the same
    # scale.  The stochastic training loss/retrieval fields are NaN because no
    # training epoch has happened yet.
    # -----------------------------------------------------------------------------
    print("=" * 84)
    print("EPOCH-0 COMPARABLE LOSS BASELINE (before training)")
    print("=" * 84)
    initial_train_eval_loss = compute_comparable_supcon_loss(
        train_loss_loader,
        desc="Epoch 0 train eval SupCon",
    )
    if cfg.per_epoch_eval:
        initial_val_loss = compute_comparable_supcon_loss(
            val_loss_loader,
            desc="Epoch 0 validation eval SupCon",
        )
        initial_val_embeddings = collect_eval_embeddings(
            val_rank1_loader,
            desc="Epoch 0 validation Rank-1 embeddings",
        )
        initial_val_result = evaluate_casia_b_rank1(
            initial_val_embeddings,
            collect_predictions=False,
        )
        initial_val_rank1_means = initial_val_result["rank1_means"]
        initial_val_rank1_macro_mean = initial_val_result["rank1_macro_mean"]
        initial_train_sub_means, initial_train_sub_macro = train_subset_rank1(
            desc="Epoch 0 train-subset Rank-1 embeddings",
        )
    else:
        initial_val_loss = float("nan")
        initial_val_rank1_means = np.full(3, np.nan)
        initial_val_rank1_macro_mean = float("nan")
        initial_train_sub_means = np.full(3, np.nan)
        initial_train_sub_macro = float("nan")

    initial_row = {
        "epoch": 0,
        "phase": "initial",
        "phase_epoch": 0,
        "learning_rate": f"{optimizer.param_groups[0]['lr']:.12g}",
        "train_supcon_loss": "nan",
        "train_eval_supcon_loss": f"{initial_train_eval_loss:.8f}",
        "train_retrieval_accuracy": "nan",
        "val_supcon_loss": f"{initial_val_loss:.8f}",
        "val_nm_rank1_percent": f"{initial_val_rank1_means[0] * 100.0:.6f}",
        "val_bg_rank1_percent": f"{initial_val_rank1_means[1] * 100.0:.6f}",
        "val_cl_rank1_percent": f"{initial_val_rank1_means[2] * 100.0:.6f}",
        "val_mean_rank1_percent": f"{initial_val_rank1_macro_mean * 100.0:.6f}",
        "train_subset_nm_rank1_percent": f"{initial_train_sub_means[0] * 100.0:.6f}",
        "train_subset_bg_rank1_percent": f"{initial_train_sub_means[1] * 100.0:.6f}",
        "train_subset_cl_rank1_percent": f"{initial_train_sub_means[2] * 100.0:.6f}",
        "train_subset_mean_rank1_percent": f"{initial_train_sub_macro * 100.0:.6f}",
    }
    history.append(initial_row)
    write_training_history(history)
    print(
        f"epoch=0 | train_eval_loss={initial_train_eval_loss:.5f} | "
        f"val_eval_loss={initial_val_loss:.5f} | "
        f"val_rank1_mean={initial_val_rank1_macro_mean * 100.0:.2f}%"
    )
    print()

    # ----------------------------
    # Cycle 1
    # ----------------------------
    global_epoch, history, best_state = run_phase(
        "cycle-1",
        cfg.phase1_epochs,
        cfg.phase1_max_lr,
        optimizer,
        global_epoch,
        history,
        best_state,
    )

    phase1_metrics = {
        key: value
        for key, value in history[-1].items()
        if key not in {"phase", "phase_epoch"}
    }
    save_checkpoint(
        cfg.phase1_checkpoint,
        epoch=global_epoch,
        phase_name="cycle-1",
        phase_epoch=int(history[-1]["phase_epoch"]),
        metrics=phase1_metrics,
        optimizer=optimizer,
    )
    print(f"Saved cycle-1 checkpoint: {cfg.phase1_checkpoint}")

    # ----------------------------
    # Cycle 2
    # ----------------------------
    if cfg.phase2_epochs > 0 and (
        cfg.run_until_epoch is None or global_epoch < cfg.run_until_epoch
    ):
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg.phase2_max_lr

        global_epoch, history, best_state = run_phase(
            "cycle-2",
            cfg.phase2_epochs,
            cfg.phase2_max_lr,
            optimizer,
            global_epoch,
            history,
            best_state,
        )

    # ----------------------------
    # Final checkpoint
    # ----------------------------
    final_row = history[-1]
    final_metrics = {
        "train_supcon_loss": float(final_row["train_supcon_loss"]),
        "train_eval_supcon_loss": float(final_row["train_eval_supcon_loss"]),
        "train_retrieval_accuracy": float(final_row["train_retrieval_accuracy"]),
        "val_supcon_loss": float(final_row["val_supcon_loss"]),
        "val_nm_rank1_percent": float(final_row["val_nm_rank1_percent"]),
        "val_bg_rank1_percent": float(final_row["val_bg_rank1_percent"]),
        "val_cl_rank1_percent": float(final_row["val_cl_rank1_percent"]),
        "val_mean_rank1_percent": float(final_row["val_mean_rank1_percent"]),
        "learning_rate": float(final_row["learning_rate"]),
    }
    save_checkpoint(
        cfg.final_checkpoint,
        epoch=global_epoch,
        phase_name=final_row["phase"],
        phase_epoch=int(final_row["phase_epoch"]),
        metrics=final_metrics,
        optimizer=optimizer,
    )
    print(f"Saved final checkpoint: {cfg.final_checkpoint}")
    return {
        "history": history,
        "best_state": best_state,
        "completed_epoch": global_epoch,
        "final_checkpoint": cfg.final_checkpoint,
    }


@dataclass
class TrainingRuntime:
    cfg: object
    model: object
    criterion: object
    device: object
    use_amp: bool
    train_loader: object
    train_loss_loader: object
    val_loss_loader: object
    val_rank1_loader: object
    train_rank1_subset_loader: object
    data_stats: dict

    def loss(self, loader, desc):
        return compute_comparable_supcon_loss(
            loader,
            desc,
            model=self.model,
            criterion=self.criterion,
            device=self.device,
            use_amp=self.use_amp,
        )

    def embeddings(self, loader, desc):
        result = collect_eval_embeddings(
            loader,
            desc,
            model=self.model,
            device=self.device,
            use_amp=self.use_amp,
            use_time_reverse=self.cfg.use_eval_time_reverse,
        )
        if not result or not all(np.isfinite(x).all() for x in result.values()):
            raise FloatingPointError(f"Empty or non-finite embeddings in {desc}")
        return result

    def train_rank1(self, desc):
        return train_subset_rank1(
            self.train_rank1_subset_loader,
            desc,
            model=self.model,
            device=self.device,
            use_amp=self.use_amp,
            use_time_reverse=self.cfg.use_eval_time_reverse,
        )

    def save(self, path, **kwargs):
        return save_checkpoint(path, cfg=self.cfg, model=self.model, **kwargs)


def prepare_runtime(cfg, *, device, use_amp):
    """Original discovery/loader/model order, including the initial sample read.

    Final-mode test files are indexed here but are only read in finish_training.
    """
    from torch.utils.data import DataLoader
    from .external import load_gaitgraph
    from .constants import ALL_SEQUENCES, VIEWS
    from .data import (
        build_samples,
        CASIABGaitGraphTrainDataset,
        CASIABGaitGraphEvalDataset,
        FixedIdentityBalancedBatchSampler,
    )
    from .transforms import make_train_transform, make_eval_transform
    from .models import build_resgcn, build_criterion

    upstream = load_gaitgraph(cfg.gaitgraph_repo)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    train_samples, train_missing = build_samples(
        cfg.data_root, cfg.train_subjects, ALL_SEQUENCES, VIEWS
    )
    eval_samples, eval_missing = build_samples(
        cfg.data_root, cfg.eval_subjects, ALL_SEQUENCES, VIEWS
    )
    if not train_samples or not eval_samples:
        raise ValueError("Both training and evaluation splits need available clips")
    graph = upstream.Graph("coco")
    train_transform = make_train_transform(cfg, upstream, graph)
    eval_transform = make_eval_transform(cfg, upstream, graph)
    train_dataset = CASIABGaitGraphTrainDataset(
        train_samples, train_transform, cfg.train_subjects
    )
    train_eval_dataset = CASIABGaitGraphEvalDataset(train_samples, eval_transform)
    eval_dataset = CASIABGaitGraphEvalDataset(eval_samples, eval_transform)
    common = {"num_workers": cfg.num_workers, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        **common,
    )
    val_rank1_loader = DataLoader(
        eval_dataset, batch_size=cfg.batch_size, shuffle=False, **common
    )
    subset = set(cfg.train_rank1_subset_subjects)
    subset_samples = [sample for sample in train_samples if sample["subject"] in subset]
    train_rank1_subset_loader = DataLoader(
        CASIABGaitGraphEvalDataset(subset_samples, eval_transform),
        batch_size=cfg.batch_size,
        shuffle=False,
        **common,
    )
    train_sampler = FixedIdentityBalancedBatchSampler(
        train_samples,
        cfg.loss_eval_identities_per_batch,
        cfg.loss_eval_samples_per_identity,
        cfg.loss_eval_num_batches,
        cfg.loss_eval_seed,
    )
    eval_sampler = FixedIdentityBalancedBatchSampler(
        eval_samples,
        cfg.loss_eval_identities_per_batch,
        cfg.loss_eval_samples_per_identity,
        cfg.loss_eval_num_batches,
        cfg.loss_eval_seed + 1,
    )
    train_loss_loader = DataLoader(
        train_eval_dataset, batch_sampler=train_sampler, **common
    )
    val_loss_loader = DataLoader(eval_dataset, batch_sampler=eval_sampler, **common)
    # v08 L656 consumes augmentation randomness before model initialization.
    (example_views, _) = train_dataset[0]
    expected = (1, 3, cfg.sequence_length, 17)
    if any(tuple(view.shape) != expected for view in example_views):
        raise ValueError(f"Unexpected transformed input shape; expected {expected}")
    model = build_resgcn(cfg, upstream, graph, device)
    criterion = build_criterion(cfg, upstream, device)
    stats = {
        "found_train_clips": len(train_samples),
        "found_eval_clips": len(eval_samples),
        "missing_train_files": [str(p) for p in train_missing],
        "missing_eval_files": [str(p) for p in eval_missing],
        "synthetic_data": (cfg.data_root / "_SYNTHETIC.json").is_file(),
    }
    print(
        f"{cfg.split}: {len(train_samples)} train clips, {len(eval_samples)} {cfg.eval_label} clips; "
        f"device={device}, AMP={use_amp}, experiment={cfg.experiment}"
    )
    return TrainingRuntime(
        cfg,
        model,
        criterion,
        device,
        use_amp,
        train_loader,
        train_loss_loader,
        val_loss_loader,
        val_rank1_loader,
        train_rank1_subset_loader,
        stats,
    )


def finish_training(runtime, training, *, plots=True):
    """Select by dev policy (final forces final), then produce the end-of-run report."""
    from .models import read_checkpoint, validate_checkpoint_config
    from .report import write_evaluation_report, write_training_metadata
    from .plots import plot_training_history

    cfg = runtime.cfg
    plot_paths = plot_training_history(training["history"], cfg) if plots else []
    selected = {
        "best_val_loss": cfg.best_val_loss_checkpoint,
        "best_val_rank1": cfg.best_val_rank1_checkpoint,
        "final": cfg.final_checkpoint,
    }[cfg.selected_checkpoint]
    checkpoint = read_checkpoint(selected, device=runtime.device)
    validate_checkpoint_config(checkpoint, cfg)
    runtime.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    selected_epoch = int(checkpoint["epoch"])
    # v08 L1665–1672: evaluation-side loss, then train-side loss, then full Rank-1.
    eval_loss = runtime.loss(
        runtime.val_loss_loader, f"Selected {cfg.eval_label} SupCon"
    )
    train_loss = runtime.loss(runtime.train_loss_loader, "Selected train SupCon")
    embeddings = runtime.embeddings(
        runtime.val_rank1_loader, f"Selected {cfg.eval_label} Rank-1"
    )
    result = evaluate_casia_b_rank1(embeddings, collect_predictions=True)
    if not np.isfinite(result["rank1_by_view"]).all():
        raise ValueError(
            "Incomplete condition/view coverage; final Rank-1 report cannot be complete"
        )
    metadata = write_training_metadata(
        runtime,
        training,
        selected=selected,
        selected_epoch=selected_epoch,
        eval_loss=eval_loss,
        train_loss=train_loss,
        result=result,
        plot_paths=plot_paths,
    )
    csv_path = write_evaluation_report(
        result, cfg, epoch=selected_epoch, metadata=metadata, plots=plots
    )
    print(
        f"Selected epoch {selected_epoch}; {cfg.eval_label} NM/BG/CL = "
        f"{result['rank1_means'] * 100}; macro={result['rank1_macro_mean'] * 100:.2f}%"
    )
    return dict(
        training,
        selected_checkpoint=selected,
        selected_epoch=selected_epoch,
        rank1_csv=csv_path,
        metadata=metadata,
    )


def run_experiment(cfg, *, device, use_amp, plots=True):
    """Fresh training only; use scripts/gaitgraph1/evaluate.py for a saved checkpoint."""
    if cfg.eval_only_checkpoint is not None:
        raise ValueError(
            "Training received eval_only_checkpoint; clear GAITGRAPH_EVAL_ONLY_CHECKPOINT "
            "or use scripts/gaitgraph1/evaluate.py"
        )
    if cfg.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {cfg.output_dir}")
    runtime = prepare_runtime(cfg, device=device, use_amp=use_amp)
    cfg.output_dir.mkdir(parents=True, exist_ok=False)
    training = train_cycles(runtime)
    return finish_training(runtime, training, plots=plots)
