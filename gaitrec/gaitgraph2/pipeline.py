"""End-to-end stage runner: the V3 notebook cells 3–30 in order, as one function.

    from gaitrec.gaitgraph2.config import load_config
    from gaitrec.gaitgraph2.pipeline import run
    results = run(load_config("configs/gaitgraph2/gg2_lanta.yaml"))

Colab passes ``show_figures=True, display_fn=IPython.display.display``; Slurm uses
the defaults (save files only, print tables). Numbers and file layout match V3.
"""

from __future__ import annotations

import json
import math
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import utils
from .config import GG2Config, spatial_augmentation_config, train_sequences
from .constants import (
    CASIA_B_LABEL,
    CHECKPOINTS,
    NM_SEQUENCES,
    PIPELINE_VERSION,
    RELEASE_SHA,
    RELEASE_URL,
    SOURCE_SHA,
    SOURCE_URL,
)
from .plots import export_histories, export_identity_confusion, plot_history, plot_probe_views, scope_comparison
from .utils import atomic_json, atomic_torch_save, sha256_file


def _print_table(df):
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df.to_string(index=False))


def build_base_config(
    cfg: GG2Config, train_subjects, eval_subjects, train_audit, eval_audit, actual_steps, eval_coverage
):
    """Training fingerprint source (V3 cell 13). Do not reorder or rename keys: any change
    breaks resume of existing runs and reuse of their checkpoints."""
    base_config = {
        "pipeline_version": PIPELINE_VERSION,
        "mode": cfg.mode,
        "train_subjects": train_subjects,
        "eval_subjects": eval_subjects,
        "train_data_sha256": train_audit["data_sha256"],
        "eval_data_sha256": eval_audit["data_sha256"],
        "initialization": cfg.initialization,
        "trainable_scope": cfg.trainable_scope,
        "epochs": cfg.epochs,
        "steps_per_epoch": actual_steps,
        "learning_rate": cfg.learning_rate,
        "min_learning_rate": cfg.min_learning_rate,
        "weight_decay": cfg.weight_decay,
        "optimizer": "Adam",
        "scheduler": "CosineAnnealingLR_epoch",
        "temperature": cfg.temperature,
        "loss": "SupCon_normalized_Euclidean_AvgNonZero",
        "identities_per_batch": cfg.identities_per_batch,
        "clips_per_id": cfg.clips_per_id,
        "augmented_views": cfg.augmented_views,
        "flip_time": cfg.temporal_flip_p,
        "flip_lr": cfg.left_right_flip_p,
        "gradient_clip_norm": cfg.gradient_clip_norm,
        "seed": cfg.seed,
        "eval_every_epochs": cfg.eval_every_epochs,
        "eval_batch_size": cfg.eval_batch_size,
        "tta": cfg.use_tta,
        "checkpoint_every_steps": cfg.checkpoint_every_steps,
        "precision": "float32",
        "tf32": False,
        "source_sha256": SOURCE_SHA,
        "source_tag": "v0.1",
        "backend": "resgcn-n51-r4",
        "sequence_length": cfg.sequence_length,
        "num_joints": 18,
        "num_input": 3,
        "num_channel": 5,
        "embedding_size": 128,
        "gallery": ["nm-01", "nm-02", "nm-03", "nm-04"],
        "probe": ["nm-05", "nm-06"],
        "identical_view_excluded": True,
    }
    augmentation = spatial_augmentation_config(cfg)
    if augmentation is not None:
        base_config["spatial_augmentation"] = augmentation
    if cfg.trainable_scope == "last_blocks":
        base_config["last_backbone_blocks"] = cfg.last_backbone_blocks
    if cfg.adabn_scope:  # only added when used, so earlier runs keep their fingerprints
        base_config["adabn_scope"] = cfg.adabn_scope
    if cfg.train_conditions != ["nm"]:
        base_config["train_conditions"] = list(cfg.train_conditions)
    if cfg.known_missing_train_clips:
        base_config["train_missing_clips"] = sorted(cfg.known_missing_train_clips)
    if cfg.mode == "final" and cfg.final_selected_epoch is not None:
        base_config["final_selected_epoch"] = cfg.final_selected_epoch
    if eval_coverage["missing_clips"]:
        base_config.update(
            eval_missing_clips=eval_coverage["missing_clips"], evaluation_coverage_policy=eval_coverage["policy"]
        )
    return base_config


def _setup_torch(cfg):
    import torch

    from .models import require_restricted_loader

    if cfg.needs_model:
        require_restricted_loader()
    device = "cuda:0" if cfg.needs_model and torch.cuda.is_available() else "cpu"
    if cfg.needs_model and device == "cpu" and cfg.require_gpu:
        raise RuntimeError("No GPU available. Use a GPU node/runtime, or set require_gpu: false for a CPU smoke check.")
    torch.set_num_threads(cfg.torch_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg.seed)
    return torch, device


def run(cfg: GG2Config, show_figures: bool = False, display_fn=_print_table):
    cfg.validate()
    utils.PROGRESS_BARS = cfg.progress_bars
    show = show_figures
    torch = None
    device = "cpu"
    if cfg.stage != "plots":
        torch, device = _setup_torch(cfg)
    np.random.seed(cfg.seed)
    print("Stage:", cfg.stage, "mode:", cfg.mode, "scope:", cfg.trainable_scope, "frames:", cfg.sequence_length)
    print("PyTorch:", torch.__version__ if torch is not None else "not needed for plots", "device:", device)
    if device.startswith("cuda"):
        print("GPU:", torch.cuda.get_device_name(0))

    # ---- cell 4: persistent folders ----
    if not cfg.project_dir.is_dir():
        raise FileNotFoundError(f"Project folder not found: {cfg.project_dir}")
    cfg.workspace.mkdir(parents=True, exist_ok=True)
    cfg.run_root.mkdir(parents=True, exist_ok=True)
    cfg.plot_root.mkdir(parents=True, exist_ok=True)
    print("Run folder:", cfg.run_root)
    atomic_json(cfg.run_root / f"{cfg.stage}_launch_config.json", cfg.to_dict())

    training_runs, summary_rows, rank_results, frozen_results, frozen_rows = {}, [], {}, {}, []
    persistent = cfg.project_dir if cfg.persistent_cache else None
    T = cfg.sequence_length

    if cfg.stage != "plots":
        from .adabn import adabn
        from .assets import get_official_assets, load_source
        from .augmentations import make_spatial_augmentation
        from .data import audit_nm, discover_nm, discover_train, load_skeleton, stage_nm, subject_splits
        from .evaluate import extract_casia_b_embeddings, extract_embeddings, rank1_nm, write_rank1_outputs
        from .features import input_pipeline_rows, prepare_clip, run_input_checks, training_pose
        from .models import load_official_casia_b_checkpoint, load_pretrained, load_selected, make_random_backbone
        from .train import (
            BalancedNMBatches,
            configure_trainable,
            fit_nm,
            make_loss_diagnostics,
            seed_training,
            trainable_manifest,
            training_fingerprint,
        )

        # ---- cell 13: splits, data, audit, assets, prepared caches ----
        train_subjects, eval_subjects = subject_splits(cfg.mode)
        assert not set(train_subjects) & set(eval_subjects)
        all_subjects = sorted(train_subjects + eval_subjects)
        print(f"Training: {train_subjects[0]}–{train_subjects[-1]} ({len(train_subjects)} identities)")
        print(
            f"{'Development' if cfg.mode == 'dev' else 'Final test'}: "
            f"{eval_subjects[0]}–{eval_subjects[-1]} ({len(eval_subjects)} identities)"
        )
        train_seqs = train_sequences(cfg)
        print(
            "Training conditions:",
            ", ".join(c.upper() for c in cfg.train_conditions),
            "| evaluation: NM gallery 01–04, NM probes 05–06",
        )
        local_data_root, data_source_info = stage_nm(
            cfg.project_dir,
            cfg.workspace,
            all_subjects,
            cfg.data_source,
            cfg.dataset_zip_name,
            cfg.dataset_folder_name,
            cfg.data_root,
            sequences=NM_SEQUENCES + [q for q in train_seqs if q not in NM_SEQUENCES],
        )
        train_records = discover_train(
            local_data_root, train_subjects, train_seqs, allowed_missing=cfg.known_missing_train_clips
        )
        eval_records, eval_coverage = discover_nm(
            local_data_root, eval_subjects, allowed_missing=cfg.known_missing_eval_clips, return_coverage=True
        )
        train_audit_rows, train_audit = audit_nm(train_records)
        eval_audit_rows, eval_audit = audit_nm(eval_records)
        actual_steps = cfg.steps_per_epoch or math.ceil(
            len(train_records) / (cfg.identities_per_batch * cfg.clips_per_id)
        )
        print(
            "Training clips:", len(train_records), "evaluation clips:", len(eval_records), "steps/epoch:", actual_steps
        )
        print(
            f"Evaluation gallery: {eval_coverage['gallery_available']}/{eval_coverage['gallery_expected']}; "
            f"probes: {eval_coverage['probe_available']}/{eval_coverage['probe_expected']}"
        )
        print(
            "Training confidence range:",
            train_audit["confidence_range"],
            "out-of-range values:",
            train_audit["confidence_outside_0_1"],
        )
        print(
            "Evaluation confidence range:",
            eval_audit["confidence_range"],
            "out-of-range values:",
            eval_audit["confidence_outside_0_1"],
        )
        print("Data fingerprints: train", train_audit["data_sha256"][:16], "eval", eval_audit["data_sha256"][:16])
        source, checkpoint_root = get_official_assets(
            cfg.resolved_assets_dir,
            cfg.project_dir,
            cfg.persistent_cache,
            include_weights=cfg.needs_model,
            allow_download=cfg.allow_download,
        )
        src = load_source(source)

        training_poses, eval_features = [], None
        cache_folder = (
            (cfg.project_dir / "prepared_cache") if cfg.persistent_cache else (cfg.workspace / "prepared_cache")
        )

        def prepared_cache(name, data_sha, builder):
            import hashlib

            key = hashlib.sha256(
                json.dumps(
                    {"pipeline": PIPELINE_VERSION, "frames": T, "source": SOURCE_SHA, "data": data_sha, "kind": name},
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            path = cache_folder / f"{name}_{key}.pt"
            if path.exists():
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if saved["fingerprint"] != key:
                    raise ValueError("Prepared-data cache fingerprint mismatch")
                print("Reused prepared tensors:", name)
                return saved["data"]
            data = builder()
            atomic_torch_save({"fingerprint": key, "data": data}, path, cfg.workspace / "cache_work")
            return data

        if cfg.do_train:
            training_poses = prepared_cache(
                "training_poses",
                train_audit["data_sha256"],
                lambda: [
                    training_pose(src, load_skeleton(r["path"]), T)
                    for r in utils.progress(train_records, desc="Prepare training poses")
                ],
            )
        if cfg.needs_model:
            eval_features = prepared_cache(
                "evaluation_features",
                eval_audit["data_sha256"],
                lambda: torch.stack(
                    [
                        prepare_clip(src, load_skeleton(r["path"]), T)
                        for r in utils.progress(eval_records, desc="Prepare evaluation clips")
                    ]
                ),
            )
            if (
                tuple(eval_features.shape) != (len(eval_records), T, 18, 3, 5)
                or not torch.isfinite(eval_features).all()
            ):
                raise ValueError("Prepared evaluation cache has invalid shape or values")
        if cfg.do_train and (
            len(training_poses) != len(train_records)
            or any(
                p.ndim != 3 or p.shape[1:] != (18, 3) or len(p) < T or not torch.isfinite(p).all()
                for p in training_poses
            )
        ):
            raise ValueError("Prepared training cache has invalid shape or values")
        print(
            "Training pose tensors:",
            len(training_poses),
            "evaluation features:",
            tuple(eval_features.shape) if eval_features is not None else "audit only",
        )

        base_config = build_base_config(
            cfg, train_subjects, eval_subjects, train_audit, eval_audit, actual_steps, eval_coverage
        )
        # Validate existing runs before any training starts or persisted audit files are replaced.
        for variant in cfg.model_variants if cfg.do_train else []:
            variant_config = {
                **base_config,
                "variant": variant,
                "pretrained_sha256": CHECKPOINTS[variant][1] if cfg.initialization == "oumvlp" else None,
            }
            last_path = cfg.run_root / variant / "last.pt"
            if last_path.exists():
                if not cfg.resume:
                    raise FileExistsError("This run already exists. Enable resume or choose a new run_name.")
                saved = torch.load(last_path, map_location="cpu", weights_only=True)
                if saved["fingerprint"] != training_fingerprint(variant_config):
                    raise ValueError(
                        "Saved run settings/data differ. Keep them fixed to resume, or choose a new run_name."
                    )
        rr = cfg.run_root
        atomic_json(rr / "eval_coverage.json", eval_coverage)
        pd.DataFrame(eval_coverage["view_coverage"]).to_csv(rr / "eval_view_coverage.csv", index=False)
        pd.DataFrame({"clip": eval_coverage["missing_clips"]}).to_csv(rr / "missing_eval_clips.csv", index=False)
        pd.DataFrame(train_audit_rows).to_csv(rr / "train_input_audit.csv", index=False)
        pd.DataFrame(eval_audit_rows).to_csv(rr / "eval_input_audit.csv", index=False)
        atomic_json(rr / "train_input_audit_summary.json", train_audit)
        atomic_json(rr / "eval_input_audit_summary.json", eval_audit)
        atomic_json(rr / "data_source.json", data_source_info)
        atomic_json(
            rr / "runtime.json",
            {
                "torch": str(torch.__version__),
                "python": platform.python_version(),
                "device": device,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "cuda": torch.version.cuda,
                "numpy": np.__version__,
                "mode": cfg.mode,
                "host": platform.node(),
            },
        )
        runtime_history_path = rr / "runtime_history.json"
        runtime_history = json.loads(runtime_history_path.read_text()) if runtime_history_path.exists() else []
        runtime_history.append(
            {
                "time_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                "torch": str(torch.__version__),
                "device": device,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "host": platform.node(),
            }
        )
        atomic_json(runtime_history_path, runtime_history)
        atomic_json(
            rr / "official_assets.json",
            {
                "release_url": RELEASE_URL,
                "release_sha256": RELEASE_SHA,
                "source_url": SOURCE_URL,
                "source_sha256": SOURCE_SHA,
            },
        )

        # ---- cell 15: deterministic input checks ----
        run_input_checks(src, T)
        pipeline_table = pd.DataFrame(
            input_pipeline_rows(T, cfg.mode, train_subjects, eval_subjects, cfg.train_conditions)
        )
        display_fn(pipeline_table)
        pipeline_table.to_csv(rr / "input_pipeline.csv", index=False)
        atomic_json(
            rr / "input_checks.json",
            {
                "passed": True,
                "sequence_length": T,
                "source_sha256": SOURCE_SHA,
                "pipeline_version": PIPELINE_VERSION,
                "checks": [
                    "neck midpoint/confidence/missing shoulders",
                    "short/equal/long temporal inputs",
                    "finite output",
                    "actual release velocity/bone packing",
                    "disjoint identity splits",
                ],
                "feature_packing": "exact release; known slot overwrite retained for checkpoint compatibility",
            },
        )
        print("Input checks passed. Confidence slot packing is documented, not changed.")

    # ---- cell 17: existing loss graphs ----
    export_histories(cfg.existing_history_paths, cfg.plot_root / "existing_runs", show)

    if cfg.stage != "plots":
        # ---- cell 19: frozen baseline ----
        if cfg.do_frozen:
            for variant in cfg.model_variants:
                baseline_dir = cfg.run_root / variant / "frozen_baseline"
                baseline_dir.mkdir(parents=True, exist_ok=True)
                model, provenance = load_pretrained(src, checkpoint_root, variant, device)
                embeddings, extraction = extract_embeddings(
                    src,
                    model,
                    eval_features,
                    eval_records,
                    variant,
                    provenance,
                    eval_audit,
                    baseline_dir,
                    T,
                    persistent,
                    cfg.eval_batch_size,
                    cfg.use_tta,
                )
                result = rank1_nm(embeddings, eval_records)
                frozen_results[variant] = result
                rank_results[f"{variant}_frozen"] = result
                write_rank1_outputs(baseline_dir, f"{variant}_frozen", result)
                atomic_json(baseline_dir / "extraction.json", extraction)
                frozen_rows.append(
                    {
                        "model": variant,
                        "mode": cfg.mode,
                        "sequence_length": T,
                        "num_joints": 18,
                        "eval_identities": len(eval_subjects),
                        "eval_clips": len(eval_records),
                        "nm_rank1_percent": result["mean"],
                        "tta": cfg.use_tta,
                    }
                )
                print(f"{variant} frozen / {cfg.mode} / {T} frames: {result['mean']:.2f}%")
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            pd.DataFrame(frozen_rows).to_csv(cfg.run_root / "frozen_summary.csv", index=False)
            display_fn(pd.DataFrame(frozen_rows))
        elif cfg.do_train and cfg.mode == "final":
            print("Final test baseline is deferred until fixed-budget training completes.")
        else:
            print("Frozen inference skipped for this stage.")

        # ---- cell 21: training ----
        if cfg.do_train:
            for variant in cfg.model_variants:
                variant_dir = cfg.run_root / variant
                variant_dir.mkdir(parents=True, exist_ok=True)
                config = {
                    **base_config,
                    "variant": variant,
                    "pretrained_sha256": CHECKPOINTS[variant][1] if cfg.initialization == "oumvlp" else None,
                }
                seed_training(cfg.seed)
                if cfg.initialization == "oumvlp":
                    model, provenance = load_pretrained(src, checkpoint_root, variant, device)
                    if cfg.adabn_scope:
                        provenance["adabn"] = adabn(src, model, train_records, T, cfg.adabn_scope)
                        print(
                            f"AdaBN ({cfg.adabn_scope}) on {len(train_records)} training clips: "
                            f"{provenance['adabn']['layers']} BatchNorm layers"
                        )
                else:
                    model = make_random_backbone(src, device)
                    provenance = {
                        "initialization": "random",
                        "backend": "resgcn-n51-r4",
                        "variant": variant,
                        "sha256": None,
                        "parameters": sum(p.numel() for p in model.parameters()),
                    }
                initial_path = variant_dir / "initial.pt"
                fingerprint = training_fingerprint(config)
                if initial_path.exists():
                    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
                    if initial.get("fingerprint") != fingerprint:
                        raise ValueError("Initial checkpoint settings differ. Choose a new run_name.")
                    model.load_state_dict(initial["model_state"], strict=True)
                else:
                    atomic_torch_save(
                        {
                            "format_version": 1,
                            "fingerprint": fingerprint,
                            "config": config,
                            "epoch": 0,
                            "provenance": provenance,
                            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        },
                        initial_path,
                        cfg.workspace / "checkpoint_work",
                    )
                atomic_json(variant_dir / "initialization.json", provenance)
                seed_training(cfg.seed)  # Align augmentation/sampling RNG across checkpoint comparisons.
                sampler = BalancedNMBatches(
                    src,
                    train_records,
                    training_poses,
                    cfg.identities_per_batch,
                    cfg.clips_per_id,
                    cfg.augmented_views,
                    cfg.seed,
                    cfg.temporal_flip_p,
                    cfg.left_right_flip_p,
                    T,
                    spatial_augmentation=make_spatial_augmentation(src, cfg),
                )
                trainable = configure_trainable(model, cfg.trainable_scope, config.get("last_backbone_blocks"))
                manifest = trainable_manifest(model, cfg.trainable_scope, config.get("last_backbone_blocks"))
                atomic_json(variant_dir / "trainable_parameters.json", manifest)
                print("Trainable main-stream indices (0-based):", manifest["trainable_main_stream_indices"])
                print("BatchNorm policy:", manifest["batchnorm_policy"])
                print(f"{variant}/{cfg.initialization}: {sum(p.numel() for p in trainable):,} trainable parameters")
                loss_diagnostics = (
                    make_loss_diagnostics(
                        sampler,
                        eval_features,
                        eval_records,
                        config,
                        variant_dir,
                        loss_diagnostic_seed=cfg.loss_diagnostic_seed,
                        loss_diagnostic_batches=cfg.loss_diagnostic_batches,
                        loss_eval_every_epochs=cfg.loss_eval_every_epochs,
                    )
                    if cfg.mode == "dev" and cfg.plot_train_val_loss
                    else None
                )
                state, selected_path = fit_nm(
                    src,
                    model,
                    sampler,
                    config,
                    variant_dir,
                    eval_features=eval_features if cfg.mode == "dev" else None,
                    eval_records=eval_records if cfg.mode == "dev" else None,
                    resume=cfg.resume,
                    local_dir=cfg.workspace / "checkpoint_work",
                    stop_after_epochs=cfg.stop_after_epoch,
                    stop_after_steps=cfg.session_max_steps,
                    initial_dev_score=(
                        frozen_results[variant]["mean"]
                        if cfg.mode == "dev" and variant in frozen_results and not cfg.adabn_scope
                        else None
                    ),  # AdaBN start is evaluated, not the original frozen score
                    loss_diagnostics=loss_diagnostics,
                    loss_eval_every_epochs=cfg.loss_eval_every_epochs,
                )
                training_runs[variant] = {
                    "state": state,
                    "selected_path": str(selected_path) if selected_path else None,
                    "initial_path": str(initial_path),
                    "provenance": provenance,
                    "config": config,
                }
                atomic_json(
                    variant_dir / "training_status.json",
                    {
                        "complete": state["complete"],
                        "mode": cfg.mode,
                        "next_epoch": state["next_epoch"],
                        "next_step": state["next_step"],
                        "global_step": state["global_step"],
                        "selected_checkpoint": str(selected_path) if selected_path else None,
                        "checkpoint_selection": (
                            "best development Rank-1, including epoch 0"
                            if cfg.mode == "dev"
                            else f"predeclared epoch {cfg.final_selected_epoch} of {cfg.epochs}"
                            if cfg.final_selected_epoch
                            else "fixed-budget last epoch"
                        ),
                        "best_dev_epoch": state["best_epoch"],
                        "best_dev_rank1_percent": state["best_dev_rank1"],
                        "history": state["history"],
                        "test_used_for_checkpoint_selection": False,
                    },
                )
                del model, sampler
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                plot_history(
                    state["history"], variant_dir, f"{variant}: {cfg.mode}, {cfg.trainable_scope}, {T} frames", show
                )

        # ---- cell 25: selected-checkpoint evaluation ----
        if cfg.do_train:
            for variant, run_info in training_runs.items():
                stopped = run_info["state"].get("final_stop_reached", False)
                if not (run_info["state"]["complete"] or stopped):
                    print(f"{variant}: training paused; selected-model evaluation awaits completion.")
                    continue
                variant_dir = cfg.run_root / variant
                result_dir = variant_dir / "results"
                result_dir.mkdir(exist_ok=True)
                model = make_random_backbone(src, device)
                chosen = load_selected(model, run_info["selected_path"])
                chosen_epoch = (
                    chosen["best_epoch"] if cfg.mode == "dev" else (cfg.final_selected_epoch if stopped else cfg.epochs)
                )
                trained_sha = sha256_file(run_info["selected_path"])
                label = (
                    f"{variant}_{'finetuned' if cfg.initialization == 'oumvlp' else 'from_scratch'}"
                    if chosen_epoch > 0
                    else f"{variant}_initial_selected_epoch0"
                )
                embeddings, extraction = extract_embeddings(
                    src,
                    model,
                    eval_features,
                    eval_records,
                    label,
                    {"sha256": trained_sha},
                    eval_audit,
                    result_dir,
                    T,
                    persistent,
                    cfg.eval_batch_size,
                    cfg.use_tta,
                )
                result = rank1_nm(embeddings, eval_records)
                write_rank1_outputs(result_dir, label, result)
                atomic_json(result_dir / "selected_extraction.json", extraction)
                atomic_json(
                    result_dir / "selected_checkpoint.json",
                    {
                        "path": run_info["selected_path"],
                        "sha256": trained_sha,
                        "epoch": chosen_epoch,
                        "initialization": cfg.initialization,
                        "mode": cfg.mode,
                        "selected_using_test": False,
                    },
                )
                rank_results[label] = result
                trained_mean = result["mean"]
                row = {
                    "model": variant,
                    "initialization": cfg.initialization,
                    "mode": cfg.mode,
                    "train_conditions": ",".join(cfg.train_conditions),
                    "train_identities": len(train_subjects),
                    "eval_identities": len(eval_subjects),
                    "train_clips": len(train_records),
                    "eval_clips": len(eval_records),
                    "expected_eval_clips": eval_coverage["expected_clips"],
                    "missing_eval_clips": eval_coverage["missing_count"],
                    "gallery_clips": eval_coverage["gallery_available"],
                    "probe_clips": eval_coverage["probe_available"],
                    "selected_epoch": chosen_epoch,
                    "selected_nm_rank1_percent": trained_mean,
                    "initial_nm_rank1_percent": None,
                    "difference_percentage_points": None,
                    "sequence_length": T,
                    "trainable_scope": cfg.trainable_scope,
                    "tta": cfg.use_tta,
                    "adabn_scope": cfg.adabn_scope,
                    "adabn_initial_nm_rank1_percent": (
                        run_info["state"]["history"][0].get("dev_rank1_percent")
                        if cfg.adabn_scope and cfg.mode == "dev" and run_info["state"]["history"]
                        else None
                    ),
                    "status": "completed" if chosen_epoch > 0 else "initial epoch 0 selected by dev score",
                }
                del model
                if cfg.compare_frozen_baseline and variant not in frozen_results:
                    baseline_model = make_random_backbone(src, device)
                    load_selected(baseline_model, run_info["initial_path"])
                    # AdaBN changes BN statistics, so the original checkpoint hash must not reuse old frozen caches.
                    initial_sha = (
                        run_info["config"]["pretrained_sha256"]
                        if cfg.initialization == "oumvlp" and not cfg.adabn_scope
                        else sha256_file(run_info["initial_path"])
                    )
                    baseline_dir = result_dir / "initial_baseline"
                    baseline_dir.mkdir(exist_ok=True)
                    baseline_label = (
                        (f"{variant}_frozen_adabn_{cfg.adabn_scope}" if cfg.adabn_scope else f"{variant}_frozen")
                        if cfg.initialization == "oumvlp"
                        else "random_initial"
                    )
                    initial_embeddings, initial_extraction = extract_embeddings(
                        src,
                        baseline_model,
                        eval_features,
                        eval_records,
                        variant if cfg.initialization == "oumvlp" and not cfg.adabn_scope else baseline_label,
                        {"sha256": initial_sha},
                        eval_audit,
                        baseline_dir,
                        T,
                        persistent,
                        cfg.eval_batch_size,
                        cfg.use_tta,
                    )
                    initial_result = rank1_nm(initial_embeddings, eval_records)
                    write_rank1_outputs(baseline_dir, baseline_label, initial_result)
                    atomic_json(baseline_dir / "extraction.json", initial_extraction)
                    rank_results[baseline_label] = initial_result
                    frozen_results[variant] = initial_result
                    del baseline_model
                if cfg.compare_frozen_baseline and variant in frozen_results:
                    initial_result = frozen_results[variant]
                    row.update(
                        initial_nm_rank1_percent=initial_result["mean"],
                        difference_percentage_points=trained_mean - initial_result["mean"],
                    )
                summary_rows.append(row)
                atomic_json(cfg.run_root / "summary.json", summary_rows)
                pd.DataFrame(summary_rows).to_csv(cfg.run_root / "summary.csv", index=False)
                print(f"{variant}: selected epoch {chosen_epoch}, {cfg.mode} NM Rank-1={trained_mean:.2f}%")
                if row["initial_nm_rank1_percent"] is not None:
                    print(
                        f"Matched initial baseline={row['initial_nm_rank1_percent']:.2f}%, "
                        f"change={row['difference_percentage_points']:+.2f} percentage points"
                    )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if summary_rows:
                display_fn(pd.DataFrame(summary_rows))
            else:
                print("No completed training run yet. Resume training before reporting a trained-model score.")

        # ---- cell 27: optional official CASIA-B reference (final only) ----
        if cfg.run_official_casia_b and (
            cfg.stage == "frozen" or (cfg.do_train and len(summary_rows) == len(cfg.model_variants))
        ):
            if cfg.mode != "final":
                raise RuntimeError(
                    "Do not evaluate the official CASIA-B checkpoint on dev identities 060–074: "
                    "it was trained on identities 001–074. Use mode='final'."
                )
            casia_result_dir = cfg.run_root / "official_casia_b_frozen"
            casia_model, casia_provenance = load_official_casia_b_checkpoint(src, cfg.resolved_assets_dir, device)
            casia_embeddings, casia_extraction = extract_casia_b_embeddings(
                src,
                casia_model,
                eval_records,
                casia_provenance,
                casia_result_dir,
                eval_audit,
                T,
                cfg.eval_batch_size,
                cfg.use_tta,
            )
            casia_result = rank1_nm(casia_embeddings, eval_records)
            write_rank1_outputs(casia_result_dir, CASIA_B_LABEL, casia_result)
            atomic_json(casia_result_dir / "checkpoint.json", casia_provenance)
            atomic_json(casia_result_dir / "extraction.json", casia_extraction)
            rank_results[CASIA_B_LABEL] = casia_result
            comparison_rows = []
            for variant, result in frozen_results.items():
                comparison_rows.append(
                    {
                        "model": f"OUMVLP {variant} frozen"
                        + (f" + AdaBN({cfg.adabn_scope})" if cfg.adabn_scope and cfg.mode == "final" else ""),
                        "sequence_length": T,
                        "num_joints": 18,
                        "nm_rank1_percent": result["mean"],
                    }
                )
            for row in summary_rows:
                comparison_rows.append(
                    {
                        "model": f"OUMVLP {row['model']} {cfg.trainable_scope} selected epoch {row['selected_epoch']}",
                        "sequence_length": T,
                        "num_joints": 18,
                        "nm_rank1_percent": row["selected_nm_rank1_percent"],
                    }
                )
            comparison_rows.append(
                {
                    "model": "Official CASIA-B frozen",
                    "sequence_length": T,
                    "num_joints": 17,
                    "nm_rank1_percent": casia_result["mean"],
                }
            )
            comparison = pd.DataFrame(comparison_rows)
            comparison.to_csv(cfg.run_root / "checkpoint_comparison.csv", index=False)
            display_fn(comparison)
            print("All comparisons use 60 frames; official CASIA-B still differs in joint graph and backbone.")
            del casia_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- cell 29: curves, per-view, heatmaps, optional scope comparison, identity confusion ----
    for variant in cfg.model_variants:
        history_path = cfg.run_root / variant / "training_history.csv"
        title = f"{variant}: {cfg.mode}, {cfg.trainable_scope}, {T} frames"
        if history_path.is_file():
            plot_history(pd.read_csv(history_path), cfg.run_root / variant, title, show)
        elif variant in training_runs:
            plot_history(training_runs[variant]["state"]["history"], cfg.run_root / variant, title, show)
        else:
            print("No current training history yet:", variant)
    if rank_results:
        plot_probe_views(rank_results, cfg.plot_root, cfg.mode, T, show)
    for variant in cfg.model_variants:
        scope_comparison(cfg, variant, show, display_fn)
    if cfg.export_identity_confusion:
        prediction_paths = list(cfg.run_root.rglob("*_nm_predictions.csv")) + list(cfg.confusion_prediction_paths)
        for path in dict.fromkeys(prediction_paths):
            export_identity_confusion(path, show)
        if not prediction_paths:
            print(
                "No saved Rank-1 predictions yet. Confusion export is available after frozen/selected-model evaluation."
            )

    # ---- cell 30: status file and optional result zip ----
    status = None
    if cfg.stage != "plots":
        trained_complete = (
            cfg.do_train
            and len(training_runs) == len(cfg.model_variants)
            and all(r["state"]["complete"] for r in training_runs.values())
        )
        status = {
            "stage": cfg.stage,
            "mode": cfg.mode,
            "sequence_length": T,
            "trainable_scope": cfg.trainable_scope,
            "variants": cfg.model_variants,
            "training_complete": trained_complete,
            "selected_evaluation_complete": len(summary_rows) == len(cfg.model_variants),
            "frozen_results": frozen_rows,
            "results": summary_rows,
            "test_used_for_checkpoint_selection": False,
        }
        atomic_json(cfg.run_root / f"{cfg.stage}_status.json", status)
    zip_path = None
    if cfg.export_result_zip:
        zip_base = cfg.workspace / cfg.run_root.name
        zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=cfg.run_root))
        stored = cfg.run_root.with_suffix(".zip")
        shutil.copyfile(zip_path, stored)
        print("Result ZIP:", stored)
    print("Run folder:", cfg.run_root)
    print("Loss / development curves:", cfg.run_root / cfg.model_variants[0])
    return {
        "status": status,
        "summary_rows": summary_rows,
        "frozen_rows": frozen_rows,
        "rank_results": {
            k: {"mean": v["mean"], "by_probe": [float(x) for x in v["by_probe"]]} for k, v in rank_results.items()
        },
        "run_root": str(cfg.run_root),
        "zip_path": str(zip_path) if zip_path else None,
    }


def inspect_last_checkpoint(cfg: GG2Config, variant="alphapose", display_fn=_print_table):
    """Print resume position and recent history of ``last.pt`` (V3 cell 23). CPU only."""
    import torch

    checkpoint_path = cfg.run_root / variant / "last.pt"
    print("Checkpoint:", checkpoint_path)
    if not checkpoint_path.exists():
        print("No last.pt here; check run_name/mode/scope point to the interrupted run folder.")
        return None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    print("Saved epoch budget:", checkpoint["config"]["epochs"])
    print("Next epoch:", checkpoint["next_epoch"])
    print("Completed batches in that epoch:", checkpoint["next_step"])
    print("Best dev epoch:", checkpoint["best_epoch"])
    print("Best dev Rank-1 (%):", checkpoint["best_dev_rank1"])
    display_fn(pd.DataFrame(checkpoint["history"]).tail())
    return {
        k: checkpoint[k] for k in ["next_epoch", "next_step", "global_step", "best_epoch", "best_dev_rank1", "complete"]
    }
