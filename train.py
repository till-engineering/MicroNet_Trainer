"""MicroNet_Trainer: langes Training mit festen Parametern (configs/train.yaml), begrenzt nur durch Epochen.

    python train.py                        letztes unfertiges Training fortsetzen, sonst neues starten
    python train.py --new                  immer neues Training starten
    python train.py --smoke                Testlauf (wenige Bilder, alle Schritte) – VOR dem langen Training
    python train.py --name versuch1        Training mit festem Namen (fortsetzen, falls vorhanden)
    python train.py --evaluate <Modell>    ein Modell (z. B. runs/<name>/best_so_far) auf test auswerten
    python train.py --config andere.yaml   andere Einstellungen (Standard: configs/train.yaml)

Ablauf: Daten prüfen + Cache -> Split -> Batch-Größe -> Training (max_epochs / early_stopping) -> beste Schwelle
auf val -> final/model/ -> Evaluation auf test (mit Referenzmodell). Ergebnisse: runs/train_<Datum>_<Uhrzeit>/.
Strg+C bricht ab; derselbe Befehl setzt ab der letzten Validierung fort. Die Parametersuche ist run.py.
"""

import argparse
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DEFAULT_CONFIG = HERE / "configs" / "train.yaml"


def choose_folder(settings: dict, args) -> Path:
    import yaml
    root = settings["output"]
    root.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        return root / f"smoke_train_{datetime.now():%Y-%m-%d_%H%M%S}"
    name = args.name or settings["name"]
    if name:
        return root / name
    if not args.new:
        found = [p for p in root.iterdir() if (p / "state.yaml").is_file()]
        for folder in sorted(found, key=lambda p: (p / "state.yaml").stat().st_mtime, reverse=True):
            state = yaml.safe_load((folder / "state.yaml").read_text(encoding="utf-8")) or {}
            if state.get("kind") == "train" and not state.get("smoke") and state.get("phase") != "done":
                return folder
    return root / f"train_{datetime.now():%Y-%m-%d_%H%M%S}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Einstellungen")
    parser.add_argument("--new", action="store_true", help="neues Training starten statt fortzusetzen")
    parser.add_argument("--smoke", action="store_true", help="kurzer Testlauf aller Schritte")
    parser.add_argument("--name", help="Name des Laufordners")
    parser.add_argument("--evaluate", type=Path, help="nur dieses Modell auf test auswerten")
    args = parser.parse_args()

    import yaml

    from micronet_trainer import config
    try:
        settings = config.load_training(args.config)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        sys.exit(f"Fehler in {args.config}: {error}")

    from run import build_run, evaluate_only
    if args.evaluate:
        return evaluate_only(settings, args.evaluate)
    if args.smoke:
        config.apply_smoke(settings)

    from micronet_trainer import engine, hardware, progress, study, training

    folder = choose_folder(settings, args)
    folder.mkdir(parents=True, exist_ok=True)
    state = study.State(folder / "state.yaml")
    if state.data and state.get("kind") != "train":
        sys.exit(f"{folder} ist ein Lauf der Studie (run.py) – anderen Namen wählen")
    if args.new and state.data:
        sys.exit(f"{folder} gibt es schon – anderen Namen wählen oder ohne --new fortsetzen")
    console = progress.Console(folder / "log.txt")
    if state.get("phase") == "done":
        console.log(f"{folder} ist fertig. Neues Training: python train.py --new")
        return 0

    config_used = folder / "config_used.yaml"
    if state.get("phase", "start") == "start":
        # Noch keine Epoche trainiert (neu, oder vorher z. B. an einem falschen Pfad gescheitert): aktuelle Config
        for name in ("split.yaml", "augment_examples.png"):
            (folder / name).unlink(missing_ok=True)
        state.data = {"kind": "train", "created": f"{datetime.now():%Y-%m-%d %H:%M}", "phase": "start",
                      "used_s": 0.0, "smoke": bool(args.smoke)}
        config_used.write_text(yaml.safe_dump(json.loads(json.dumps(settings, default=str)), sort_keys=False,
                                              allow_unicode=True), encoding="utf-8")
        console.log(f"=== neues Training: {folder} ===")
    else:
        current, settings = settings, config.load_training(config_used)     # ein Lauf behält seine Einstellungen
        console.log(f"=== setze Training fort: {folder} (Phase {state['phase']}, {state['used_s'] / 3600:.1f} h bisher)"
                    f" – neues Training: python train.py --new ===")
        changed = [part for part in ("training", "augment", "objective", "data", "split", "model")
                   if current[part] != settings[part]]
        if changed:
            console.log(f"HINWEIS: {args.config.name} wurde seit dem Start geändert ({', '.join(changed)}). Dieses "
                        f"Training läuft mit den ALTEN Werten weiter; neue Werte gelten erst mit --new.")
    state.save()
    console.log(training.describe(settings))

    t = settings["training"]
    clock = study.Clock(state["used_s"])
    with hardware.prevent_sleep(settings["hardware"]["prevent_sleep"]) as awake:
        console.open_bars(t["max_epochs"] * t["repeats"])           # Gesamt-Balken zählt Epochen
        try:
            run = build_run(settings, folder, console, state, clock, awake)
            run.epochs_total = t["max_epochs"] * t["repeats"]
            if not state.get("estimate"):
                run.status = "Zeitmessung"
                state["estimate"] = engine.estimate(run)
                state.save(clock)
            run.epoch_s = training.seconds_per_epoch(settings, state["estimate"])
            console.log(f"Messung: ~{run.epoch_s / 60:.1f} min je Epoche -> {run.epochs_total} Epochen höchstens "
                        f"~{progress.hm(run.epoch_s * run.epochs_total)} (nur zur Info, es gibt kein Zeitlimit)")
            if state["phase"] == "start":
                state["phase"] = "training"
                state.save(clock)
            if state["phase"] == "training":
                training.run_training(run, state)
                state["phase"] = "export"
                state.save(clock)
            run.epochs_before, run.epoch = run.epochs_total, 0
            if state["phase"] == "export":
                training.run_export(run, state)
                state["phase"] = "evaluation"
                state.save(clock)
            if state["phase"] == "evaluation":
                run.status = "Evaluation"
                study.run_evaluation(run, [("neu", Path(state["final"]))], folder / "final" / "evaluation")
                state["phase"] = "done"
                state.save(clock)
            run.status = "fertig"
            run.tick(force=True)
            console.log(f"=== fertig nach {clock.used() / 3600:.1f} h: {state['final']} ===")
        except KeyboardInterrupt:
            state.save(clock)
            console.log("\nabgebrochen (Strg+C). Derselbe Befehl setzt ab der letzten Validierung fort. "
                        "Bestes Modell bisher: best_so_far/")
            return 130
        except Exception as error:      # noqa: BLE001 – die Ursache soll auch in log.txt stehen
            state.save(clock)
            console.log(f"FEHLER: {type(error).__name__}: {error}\n{traceback.format_exc()}"
                        f"Nach dem Beheben setzt derselbe Befehl fort.")
            return 1
        finally:
            console.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
