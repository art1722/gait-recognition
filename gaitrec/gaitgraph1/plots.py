"""Training-history plots extracted from version 08, lines 1487–1627."""

from __future__ import annotations
import numpy as np


def plot_training_history(history, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_range = (
        f"{cfg.train_rank1_subset_subjects[0]}-{cfg.train_rank1_subset_subjects[-1]}"
    )
    eval_range = f"{cfg.eval_subjects[0]}-{cfg.eval_subjects[-1]}"

    def history_float(key: str):
        return np.asarray([float(row[key]) for row in history], dtype=np.float64)

    epochs = history_float("epoch")
    train_optimization_losses = history_float("train_supcon_loss")
    train_eval_losses = history_float("train_eval_supcon_loss")
    val_losses = history_float("val_supcon_loss")
    train_retrieval = history_float("train_retrieval_accuracy")
    val_nm = history_float("val_nm_rank1_percent")
    val_bg = history_float("val_bg_rank1_percent")
    val_cl = history_float("val_cl_rank1_percent")
    val_mean = history_float("val_mean_rank1_percent")
    train_sub_nm = history_float("train_subset_nm_rank1_percent")
    train_sub_bg = history_float("train_subset_bg_rank1_percent")
    train_sub_cl = history_float("train_subset_cl_rank1_percent")
    train_sub_mean = history_float("train_subset_mean_rank1_percent")

    # 0) Train vs validation ACCURACY on one axis, same gallery/probe protocol,
    #    same number of identities (15 train identities vs 15 validation identities).
    train_val_rank1_path = None
    if cfg.per_epoch_eval:
        fig = plt.figure(figsize=(9, 5.5))
        plt.plot(
            epochs, train_sub_mean, label=f"Train Rank-1 mean (subjects {train_range})"
        )
        plt.plot(
            epochs, val_mean, label=f"Validation Rank-1 mean (subjects {eval_range})"
        )
        plt.plot(epochs, train_sub_cl, linestyle=":", label="Train Rank-1 CL")
        plt.plot(epochs, val_cl, linestyle=":", label="Validation Rank-1 CL")
        plt.plot(
            epochs,
            train_retrieval * 100.0,
            alpha=0.35,
            label="In-batch train retrieval accuracy (different metric)",
        )
        if cfg.phase2_epochs > 0:
            plt.axvline(
                cfg.phase1_epochs, linestyle="--", color="gray", label="Phase boundary"
            )
        plt.xlabel("Epoch")
        plt.ylabel("Rank-1 (%)")
        plt.title(
            f"Train vs validation Rank-1 — same gallery/probe protocol — {cfg.experiment}"
        )
        plt.legend()
        plt.tight_layout()
        train_val_rank1_path = cfg.output_dir / "train_vs_validation_rank1_by_epoch.png"
        plt.savefig(train_val_rank1_path, dpi=150)
        plt.close(fig)
        print(f"Saved train vs validation Rank-1 curve: {train_val_rank1_path}")

    # 1) Apples-to-apples train-eval vs validation-eval SupCon loss.
    # Both curves use the same fixed P x K sampler, deterministic preprocessing,
    # model.eval(), and no_grad().
    train_val_loss_path = None
    if cfg.per_epoch_eval:
        fig = plt.figure(figsize=(9, 5.5))
        plt.plot(epochs, train_eval_losses, label="Train eval SupCon loss")
        plt.plot(epochs, val_losses, label="Validation eval SupCon loss")
        if cfg.phase2_epochs > 0:
            plt.axvline(cfg.phase1_epochs, linestyle="--", label="Phase boundary")
        plt.xlabel("Epoch")
        plt.ylabel("Supervised contrastive loss")
        plt.title(f"GaitGraph comparable train vs validation loss — {cfg.experiment}")
        plt.legend()
        plt.tight_layout()
        train_val_loss_path = cfg.output_dir / "train_validation_loss.png"
        plt.savefig(train_val_loss_path, dpi=150)
        plt.close(fig)
        print(f"Saved comparable train/validation loss curve: {train_val_loss_path}")

    # Keep the stochastic optimization loss separate so it is not mistaken for the
    # directly comparable training-evaluation loss above.
    fig = plt.figure(figsize=(9, 5.5))
    plt.plot(
        epochs, train_optimization_losses, label="Training optimization SupCon loss"
    )
    if cfg.phase2_epochs > 0:
        plt.axvline(cfg.phase1_epochs, linestyle="--", label="Phase boundary")
    plt.xlabel("Epoch")
    plt.ylabel("Supervised contrastive loss")
    plt.title(f"GaitGraph stochastic optimization loss — {cfg.experiment}")
    plt.legend()
    plt.tight_layout()
    training_optimization_loss_path = cfg.output_dir / "training_optimization_loss.png"
    plt.savefig(training_optimization_loss_path, dpi=150)
    plt.close(fig)
    print(f"Saved training optimization loss curve: {training_optimization_loss_path}")

    # 1b) All three loss curves on ONE axis (requested for the meeting slide).
    # The optimization loss is the stochastic loss seen by the optimizer
    # (model.train(), random augmentation, shuffled batches).  The two eval
    # losses share the same fixed P x K batches and deterministic preprocessing.
    # Any gap between "train optimization" and "train eval" is due to
    # augmentation / batch composition / train-vs-eval mode, NOT generalization.
    # Any gap between "train eval" and "validation eval" IS the generalization gap.
    fig = plt.figure(figsize=(9, 5.5))
    plt.plot(
        epochs,
        train_optimization_losses,
        label="Train optimization loss (stochastic, model.train())",
        alpha=0.6,
    )
    plt.plot(
        epochs, train_eval_losses, label="Train eval loss (fixed P x K, model.eval())"
    )
    if cfg.per_epoch_eval:
        plt.plot(
            epochs, val_losses, label="Validation eval loss (fixed P x K, model.eval())"
        )
    if cfg.phase2_epochs > 0:
        plt.axvline(
            cfg.phase1_epochs, linestyle="--", color="gray", label="Phase boundary"
        )
    plt.xlabel("Epoch")
    plt.ylabel("Supervised contrastive loss")
    plt.title(f"GaitGraph SupCon losses — one axis — {cfg.experiment} ({cfg.split})")
    plt.legend()
    plt.tight_layout()
    all_losses_path = cfg.output_dir / "train_validation_loss_all_three.png"
    plt.savefig(all_losses_path, dpi=150)
    plt.close(fig)
    print(f"Saved three-curve loss figure: {all_losses_path}")

    # 2) Retain previous secondary training retrieval curve
    fig = plt.figure(figsize=(9, 5.5))
    plt.plot(epochs, train_retrieval * 100.0, label="Train retrieval accuracy")
    if cfg.phase2_epochs > 0:
        plt.axvline(cfg.phase1_epochs, linestyle="--", label="Phase boundary")
    plt.xlabel("Epoch")
    plt.ylabel("Retrieval accuracy (%)")
    plt.title(f"GaitGraph training retrieval accuracy — {cfg.experiment}")
    plt.legend()
    plt.tight_layout()
    retrieval_curve_path = cfg.output_dir / "training_retrieval_accuracy.png"
    plt.savefig(retrieval_curve_path, dpi=150)
    plt.close(fig)
    print(f"Saved training retrieval curve: {retrieval_curve_path}")

    # 3) Validation Rank-1 across epoch: NM, BG, CL, macro mean (dev split only)
    val_rank1_epoch_path = None
    if cfg.per_epoch_eval:
        fig = plt.figure(figsize=(9, 5.5))
        plt.plot(epochs, val_nm, label="NM")
        plt.plot(epochs, val_bg, label="BG")
        plt.plot(epochs, val_cl, label="CL")
        plt.plot(epochs, val_mean, label="Mean")
        if cfg.phase2_epochs > 0:
            plt.axvline(cfg.phase1_epochs, linestyle="--", label="Phase boundary")
        plt.xlabel("Epoch")
        plt.ylabel("Validation Rank-1 (%)")
        plt.title(f"GaitGraph validation Rank-1 across epochs — {cfg.experiment}")
        plt.legend()
        plt.tight_layout()
        val_rank1_epoch_path = cfg.output_dir / "validation_rank1_by_epoch.png"
        plt.savefig(val_rank1_epoch_path, dpi=150)
        plt.close(fig)
    return [
        p
        for p in (
            train_val_rank1_path,
            train_val_loss_path,
            training_optimization_loss_path,
            all_losses_path,
            retrieval_curve_path,
            val_rank1_epoch_path,
        )
        if p is not None
    ]
