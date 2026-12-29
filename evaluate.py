"""MicroNet_Trainer: alle Modelle in evaluate_models/ auf den Testbildern vergleichen.

    python evaluate.py                        Einstellungen: configs/evaluate.yaml
    python evaluate.py --config andere.yaml

Ergebnisse in evaluations/<Datum>_<Uhrzeit>/:
    ranking.xlsx                 Rangliste mit globalem Score, bestes Modell oben; Werte je Bild; Hinweise
    overview.png                 alle Modelle: Pixel-F1 und Phantom-Poren
    porosity.xlsx                wahre und erkannte Porosität je Bild, Fehler, Ausgleichsgerade
    pixel_f1.xlsx                Pixel-F1 je Bild, Median, Histogramm
    recall_precision_size.xlsx   Recall und Precision über der Porengröße
    area_error/<Modell>.png      Flächenfehler der gefundenen Poren über der Größe
    worst_images/<Modell>/       Bilder mit dem niedrigsten Score, alle falschen Pixel rot
    worst_phantoms/<Modell>/     Bilder mit den meisten Phantom-Poren, nur diese rot
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "configs" / "evaluate.yaml", help="Einstellungen")
    args = parser.parse_args()
    from micronet_trainer import compare
    try:
        settings = compare.load_settings(args.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Fehler in {args.config}: {type(error).__name__}: {error}")
    return compare.run(settings)


if __name__ == "__main__":
    sys.exit(main())
