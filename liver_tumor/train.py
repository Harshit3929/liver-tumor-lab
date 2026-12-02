from __future__ import annotations

import json
import math
import os
import platform
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import SliceDataset, open_manifest
from .inference import TimeBudgetExceeded, device_for, evaluate_model
from .model import SegmentationLoss, SegmentationModel
from .utils import json_write, object_hash


def atomic_checkpoint(path, state):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def rng_state():
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def train(manifest_path, output, encoder="resnet34", pretrained=True, base=24, epochs=60,
          steps_per_epoch=200, batch_size=8, lr=2e-4, weight_decay=1e-5, seed=42,
          context_mm=2.5, workers=2, device="auto", max_hours=7.0, resume=None,
          val_every=2, checkpoint_every=100, augment=True, initial_checkpoint=None,
          pipeline_metadata=None, dataset_factory=None, validation_fn=None, score_fn=None):
    if min(epochs, steps_per_epoch, batch_size, val_every, checkpoint_every) < 1 or max_hours <= 0:
        raise ValueError("Training counts and time budget must be positive")
    manifest, root = open_manifest(manifest_path)
    dev = device_for(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    config = {"encoder": encoder, "pretrained_initialization": pretrained, "base": base,
              "epochs": epochs, "steps_per_epoch": steps_per_epoch, "batch_size": batch_size,
              "lr": lr, "weight_decay": weight_decay, "seed": seed, "context_mm": context_mm,
              "augment": augment, "loss": "regional_dice + 0.5 weighted_CE + 0.25 focal(gamma=2)",
              "class_weights": [0.15, 1.0, 3.0], "manifest_identity": manifest["identity"]}
    if initial_checkpoint is not None:
        from .utils import sha256_file
        config["initial_checkpoint_sha256"] = sha256_file(initial_checkpoint)
    if pipeline_metadata is not None:
        config["pipeline_metadata"] = pipeline_metadata
    identity = object_hash(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not resume and (output / "latest.pt").exists():
        raise ValueError("Output already contains a run. Resume it explicitly or choose a new output directory.")
    model = SegmentationModel(encoder=encoder, base=base,
        pretrained=pretrained and not resume and initial_checkpoint is None).to(dev)
    if initial_checkpoint is not None and not resume:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(initial["model"], strict=True)
        print(f"Fine-tuning initialized from step {initial.get('step')} of {initial_checkpoint}", flush=True)
        del initial
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    criterion = SegmentationLoss().to(dev)
    step, best = 0, -1.0
    best_step, best_summary = None, None
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state.get("run_identity") != identity:
            raise ValueError("Resume configuration/dataset mismatch. Keep the same training configuration and split manifest.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        # Optimizer state tensors need to follow the model after CPU checkpoint loading.
        for value in optimizer.state.values():
            for key, item in value.items():
                if torch.is_tensor(item):
                    value[key] = item.to(dev)
        step, best = state["step"], state["best_score"]
        best_step, best_summary = state.get("best_step"), state.get("best_summary")
        if best_step is not None and not (output / "best.pt").exists() and Path(resume).name != "best.pt":
            raise ValueError("Resume bundle is missing best.pt. Copy the whole run directory, not only latest.pt.")
        if Path(resume).resolve() != (output / "latest.pt").resolve() and Path(resume).name == "best.pt":
            atomic_checkpoint(output / "best.pt", state)
        restore_rng(state["rng"])
    json_write(output / "training_config.json", config)
    environment = {"python": platform.python_version(), "torch": str(torch.__version__), "platform": platform.platform(),
                   "device": str(dev), "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
                   "max_hours_this_session": max_hours, "resume": str(resume) if resume else None}
    json_write(output / "environment.json", environment)
    print(environment, flush=True)
    dataset = (dataset_factory or SliceDataset)(manifest, root, steps_per_epoch * batch_size, seed, context_mm, augment)
    max_steps = epochs * steps_per_epoch
    started, last_saved = time.monotonic(), time.monotonic()
    deadline = started + max_hours * 3600
    stop = {"requested": False}
    previous_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, lambda *_: stop.update(requested=True))

    def save(path):
        state = {"format_version": 1, "model": model.state_dict(), "model_config": model.config,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step,
            "best_score": best, "best_step": best_step, "best_summary": best_summary,
            "run_identity": identity, "manifest_identity": manifest["identity"], "size": manifest["size"],
            "training_config": config, "rng": rng_state()}
        if pipeline_metadata is not None:
            state["pipeline_metadata"] = pipeline_metadata
        atomic_checkpoint(path, state)

    try:
        while step < max_steps and time.monotonic() < deadline and not stop["requested"]:
            epoch = step // steps_per_epoch
            completed_in_epoch = step % steps_per_epoch
            dataset.set_epoch(epoch)
            subset = Subset(dataset, range(completed_in_epoch * batch_size, len(dataset)))
            # Isolate DataLoader worker-seed draws from the model RNG, including after resume.
            generator = torch.Generator().manual_seed(seed + epoch)
            loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=workers,
                                pin_memory=dev.type == "cuda", generator=generator)
            model.train()
            for x, y in loader:
                if time.monotonic() >= deadline or stop["requested"]:
                    break
                rate = lr * (0.05 + 0.95 * (1 + math.cos(math.pi * step / max_steps)) / 2)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                optimizer.zero_grad(set_to_none=True)
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                    loss = criterion(model(x), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss; latest checkpoint preserves the prior valid step")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 12)
                scaler.step(optimizer)
                scaler.update()
                step += 1
                if step % 10 == 0 or step == 1:
                    row = {"step": step, "epoch": epoch + 1, "loss": float(loss.detach()), "lr": rate,
                           "elapsed_seconds": time.monotonic() - started}
                    with (output / "training.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    print(row, flush=True)
                if step % checkpoint_every == 0 or time.monotonic() - last_saved >= 300:
                    save(output / "latest.pt")
                    last_saved = time.monotonic()
                    json_write(output / "progress.json", {"step": step, "planned_steps": max_steps,
                        "best_validation_score": best if best >= 0 else None,
                        "elapsed_seconds": time.monotonic() - started, "status": "training"})
            # Only validate after an entire epoch; never rank a partial cohort.
            finished_epoch = step > 0 and step % steps_per_epoch == 0
            epoch_number = step // steps_per_epoch
            if finished_epoch and (epoch_number == 1 or epoch_number % val_every == 0 or step == max_steps):
                save(output / "latest.pt")
                try:
                    summary = (validation_fn or evaluate_model)(model, manifest, root, "validation", dev, batch_size,
                        context_mm=context_mm, deadline=deadline - 30, output=output / "validation_latest")
                except TimeBudgetExceeded:
                    break
                tumor = summary["tumor_positive_case_dice"]["mean"]
                liver = summary["liver_positive_case_dice"]["mean"]
                if tumor is None or liver is None:
                    raise ValueError("Validation must contain liver and tumor-positive patients")
                score = score_fn(summary) if score_fn is not None else tumor + 0.1 * liver
                json_write(output / "validation_latest" / "checkpoint_identity.json", {"step": step, "score": score})
                if score > best:
                    best, best_step, best_summary = score, step, summary
                    save(output / "best.pt")
                    json_write(output / "best_validation.json", {"step": step, "score": score, "summary": summary})
                    if pipeline_metadata is not None:
                        import shutil
                        shutil.copytree(output / "validation_latest", output / "validation_best", dirs_exist_ok=True)
                save(output / "latest.pt")
        save(output / "latest.pt")
        status = "completed_planned_steps" if step >= max_steps else "interrupted" if stop["requested"] else "session_budget_reached"
        json_write(output / "progress.json", {"step": step, "planned_steps": max_steps, "status": status,
            "best_step": best_step, "has_selected_checkpoint": (output / "best.pt").exists(),
            "elapsed_seconds": time.monotonic() - started})
        print(f"Saved {step} steps; {status}. Selected checkpoint: {(output / 'best.pt').exists()}", flush=True)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    return output
