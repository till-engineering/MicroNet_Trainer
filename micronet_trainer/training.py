"""Langes Training mit festen Parametern (train.py): Durchläufe -> bester auf val -> Export.

Begrenzt nur durch Epochen (max_epochs, early_stopping), nie durch Zeit. state.yaml im Laufordner hält die Phase
und die fertigen Durchläufe; ein unterbrochener Durchlauf läuft ab seinem letzten Checkpoint weiter.
"""

import math
from pathlib import Path

import numpy as np

from . import engine, study


def describe(settings: dict) -> str:
    """Alle Werte, mit denen wirklich trainiert wird (fürs Log)."""
    o = settings["objective"]
    lines = ["Trainingsparameter:"] + [f"  {name:<20}{value}" for name, value in settings["training"].items()]
    active = [name for name, entry in settings["augment"].items() if isinstance(entry, dict) and entry["enabled"]]
    lines += [f"  {'Augmentierung':<20}{', '.join(active) or 'keine'}",
              f"  {'Zielmaß':<20}λ={o['phantom_lambdas'][0]:g}, {o['aggregate']}, Schwellen {o['thresholds']}"]
    return "\n".join(lines)


def seconds_per_epoch(settings: dict, estimate: dict) -> float:
    t = settings["training"]
    return t["steps_per_epoch"] * estimate["step_s"] + estimate["val_s"] / t["val_every"]


def _folder(run, number: int) -> Path:
    return run.folder / "training" / f"{number:02d}"


def run_training(run, state) -> None:
    """Alle Durchläufe (repeats), jeder mit eigenem Zufallsstart; best_so_far/ ist immer das beste Modell bisher."""
    t = run.settings["training"]
    lam, repeats, epochs = run.lambdas[0], int(t["repeats"]), int(t["max_epochs"])
    tag = engine.lambda_tag(lam)
    results = state.setdefault("runs", {})
    for number in range(1, repeats + 1):
        run.epochs_before, run.epoch = (number - 1) * epochs, 0
        if str(number) in results:
            continue
        label = "Training" if repeats == 1 else f"Lauf {number}/{repeats}"
        run.status = label

        def on_best(info, weights, number=number):
            best = state.get("best_so_far")
            if best and best["score"] >= info["score"]:
                return
            meta = {**study._meta(lam, number, info, t, "Training, Zwischenstand"), "epoch": int(info["epoch"])}
            study.export_model(run, run.folder / "best_so_far", weights, info["threshold"], meta)
            state["best_so_far"] = {"run": number, "epoch": int(info["epoch"]), "score": float(info["score"])}
            state.save(run.clock)

        seed = int(run.settings["split"]["seed"]) * 1000 + number - 1
        result = engine.train_trial(run, t, _folder(run, number), epochs, seed, math.inf, label=label, on_best=on_best)
        if tag not in result["best"]:
            raise RuntimeError(f"{label}: keine Validierung mit gültigem Ergebnis (Loss nicht endlich?)")
        best = result["best"][tag]
        results[str(number)] = {"status": result["status"], "epochs": result["epochs"],
                                "minutes": round(result["minutes"], 1), "best": {k: float(v) for k, v in best.items()}}
        state.save(run.clock)
        (_folder(run, number) / "checkpoint.pt").unlink(missing_ok=True)
        reason = "early stopping" if result["status"] == "early_stop" else "alle Epochen"
        run.console.log(f"{label} fertig ({reason}, {result['epochs']} Epochen, {result['minutes'] / 60:.1f} h): "
                        f"bestes Ziel {best['score']:.4f} in Epoche {best['epoch']}")
    run.epochs_before, run.epoch = repeats * epochs, 0
    if repeats > 1:
        values = [r["best"]["score"] for r in results.values()]
        run.console.log(f"{len(values)} Durchläufe: Ziel {np.mean(values):.4f} ± {np.std(values):.4f} "
                        f"(min {min(values):.4f}, max {max(values):.4f})")


def run_export(run, state) -> Path:
    """Bester Durchlauf auf val -> final/model/ mit fein gesuchter Schwelle."""
    lam, results = run.lambdas[0], state["runs"]
    number = max(results, key=lambda n: results[n]["best"]["score"])
    winner = results[number]
    run.status = "Export"
    weights = _folder(run, int(number)) / f"best_{engine.lambda_tag(lam)}.pt"
    folder, best = study.export_final(run, run.folder / "final" / "model", weights, lam, int(number),
                                      run.settings["training"], "Training", {"epoch": int(winner["best"]["epoch"])})
    state["final"] = str(folder)
    run.console.log(f"finales Modell: Durchlauf {number}, Epoche {winner['best']['epoch']:.0f}, Schwelle "
                    f"{best['threshold']:.3f}, val Ziel {best['score']:.4f} (Pixel-F1 {best['pixel_f1']:.3f}, "
                    f"Objekt-F1 {best['object_f1']:.3f}, Phantome {best['phantoms_per_mpx']:.1f}/Mpx) -> {folder}")
    return folder
