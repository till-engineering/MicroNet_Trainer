"""Modellvergleich (evaluate.py): alle Modelle eines Ordners auf denselben Testbildern, globaler Score, Rangliste.

Die vier Auswertungen (Porosität, Pixel-F1, Recall / Precision nach Größe, Flächenfehler) rechnen wie
Pore_Detection dataset_eval/final_eval.py. Dazu kommt der Score:

    Score = 0.5 x Pixel-F1 + 0.5 x Objekt-F1 - phantom_lambda x Phantome/Mpx

    Pixel-F1    Mittel über die Bilder mit Poren
    Objekt-F1   ebenso; Pore gefunden ab score.match_iou, höchstens ein Partner je Pore, Poren ab min_diameter_px
    Phantome    erkannte Poren ab min_diameter_px ohne gemeinsames Pixel mit einer GT-Pore; im Score nur Bilder
                ohne Poren
Ein Modell, das nicht läuft, wird notiert und fehlt im Vergleich; alle anderen haben dieselben Bilder.
"""

import hashlib
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from . import compare_report, compat, data, hardware, imageio, metrics
from .progress import Console

CONNECTIVITY = 8
RED = (255, 0, 0)


@dataclass
class Score:
    """Vergleich eines Modells mit der GT-Maske eines Bilds."""

    image_px: int
    gt_px: int
    det_px: int
    tp: int
    pixel_f1: float             # keine GT-Pore und nichts erkannt = 1
    object_f1: float            # für den Score (lockere IoU, Mindestgröße)
    object_f1_strict: float     # match_iou, alle Poren
    phantoms: int
    gt_pores: pd.DataFrame      # diameter_px, matched (match_iou)
    det_pores: pd.DataFrame
    pairs: pd.DataFrame         # gt_diameter_px, area_error

    @property
    def image_score(self) -> float:
        return 0.5 * self.pixel_f1 + 0.5 * self.object_f1


# ---------------------------------------------------------------- Einstellungen, Modelle

def load_settings(path: Path) -> dict:
    path = Path(path).resolve()
    s = yaml.safe_load(path.read_text(encoding="utf-8"))

    def resolve(value):
        return (path.parent / Path(value)).resolve()        # absolute Pfade bleiben, wie sie sind
    s["config_path"] = path
    s["models"], s["output"] = resolve(s["models"]), resolve(s["output"])
    for key in ("images", "masks", "cache"):
        s["data"][key] = resolve(s["data"][key])
    if not 0.5 <= s["match_iou"] <= 1:
        raise ValueError("match_iou muss zwischen 0.5 und 1 liegen")
    if not 0 < s["score"]["match_iou"] <= 1:
        raise ValueError("score.match_iou muss zwischen 0 und 1 liegen")
    for key in ("min_diameter_px", "phantom_lambda", "bootstrap"):
        if not isinstance(s["score"][key], (int, float)) or s["score"][key] < 0:
            raise ValueError(f"score.{key}: Zahl ab 0 erwartet")
    if not isinstance(s["worst_images"], int) or s["worst_images"] < 0:
        raise ValueError("worst_images: ganze Zahl ab 0 erwartet")
    edges = s["size_classes_px"]
    if list(edges) != sorted(set(edges)) or edges[0] != 0:
        raise ValueError("size_classes_px muss bei 0 beginnen und ansteigen")
    if s["device"] not in ("auto", "cuda", "cpu"):
        raise ValueError("device: auto | cuda | cpu")
    return s


def note(model: str, message: str) -> dict:
    return {"model": model, "message": message}


def find_models(root: Path, notes: list[dict]) -> dict[str, Path]:
    """Jeder Ordner mit weights.pt + model.yaml; Name = Pfad unter root. Gleiche Modelle nur einmal."""
    models, seen = {}, {}
    folders = {p.parent for name in (compat.MODEL_FILE, compat.WEIGHTS_FILE) for p in root.rglob(name)}
    for folder in sorted(folders):
        name = "_".join(folder.relative_to(root).parts) or root.name
        while name in models:
            name += "_2"
        missing = [f for f in (compat.MODEL_FILE, compat.WEIGHTS_FILE) if not (folder / f).is_file()]
        if missing:
            notes.append(note(name, f"nicht ausgewertet: {', '.join(missing)} fehlt"))
            continue
        try:
            threshold = float(compat.read_recipe(folder)["threshold"])
            digest = hashlib.sha1()
            with open(folder / compat.WEIGHTS_FILE, "rb") as file:
                while block := file.read(1 << 22):
                    digest.update(block)
            key = (digest.hexdigest(), threshold)
        except Exception as error:      # noqa: BLE001 – ein kaputtes Modell hält die anderen nicht auf
            notes.append(note(name, f"nicht ausgewertet: {type(error).__name__}: {error}"))
            continue
        if key in seen:
            notes.append(note(name, f"nicht ausgewertet: gleiche Gewichte und Schwelle wie {seen[key]}"))
            continue
        seen[key] = name
        models[name] = folder
    return models


def find_leak(folder: Path, test: list, rules: list[str]) -> tuple[str, str]:
    """(ja | nein | unbekannt, Erklärung): waren heutige Testbilder in train / val dieses Modells?"""
    path = folder / "split.yaml"
    if not path.is_file():
        return "unbekannt", "split.yaml fehlt: nicht prüfbar, ob Testbilder im Training waren"
    try:
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        used = [data.Record(str(n), "", "", "") for part in ("train", "val") for n in saved[part]]
        old_test = {str(n).split("/")[-1] for n in saved.get("test") or []}
    except Exception as error:      # noqa: BLE001
        return "unbekannt", f"split.yaml nicht lesbar: {type(error).__name__}: {error}"
    data.assign_groups(used, rules)
    groups = {r.group for r in used if r.group.startswith("Regel")}
    stems = {r.stem for r in used}
    recordings = [r.name for r in test if r.group in groups]
    same = [r.name for r in test if r.group not in groups and r.stem in stems]
    # Name schon damals in train UND test: wahrscheinlich zwei verschiedene Bilder mit gleicher Nummer
    unclear = [n for n in same if n.split("/")[-1] in old_test]
    certain = recordings + [n for n in same if n not in unclear]
    if certain:
        return "ja", (f"LECK: {len(certain)} von {len(test)} Testbildern (oder ihre Aufnahme) waren in train / val, "
                      f"z. B. {', '.join(certain[:3])}. Werte zu gut")
    if unclear:
        return "unbekannt", (f"{len(unclear)} Testbilder heißen wie Trainingsbilder, z. B. {', '.join(unclear[:3])}: "
                             f"bitte prüfen, ob es dieselben Bilder sind")
    return "nein", ""


# ---------------------------------------------------------------- ein Bild

def _one_to_one(g: np.ndarray, p: np.ndarray, iou: np.ndarray, limit: float):
    """Paare ab limit, beste IoU zuerst, jede Pore höchstens einmal."""
    used_g, used_p = set(), set()
    for i in np.argsort(-iou, kind="stable"):
        if iou[i] < limit:
            break
        if g[i] not in used_g and p[i] not in used_p:
            used_g.add(int(g[i]))
            used_p.add(int(p[i]))
    return sorted(used_g), sorted(used_p)


def compare(det: np.ndarray, gt: np.ndarray, match_iou: float, score: dict) -> tuple[Score, np.ndarray]:
    """(Werte, Maske der Phantom-Poren)."""
    n_gt, gt_labels, gt_area = metrics.components(gt, CONNECTIVITY)
    n_det, det_labels, det_area = metrics.components(det, CONNECTIVITY)
    gt_px, det_px = int(gt_area[1:].sum()), int(det_area[1:].sum())
    g, p, shared, iou = metrics._pairs(gt_labels, gt_area, det_labels, det_area, n_det)
    tp = int(shared.sum())
    gt_d, det_d = metrics.diameter(gt_area), metrics.diameter(det_area)

    good = iou >= match_iou                                 # ab 0.5: höchstens ein Partner
    strict_gt, strict_det = np.zeros(n_gt + 1, bool), np.zeros(n_det + 1, bool)
    strict_gt[g[good]] = strict_det[p[good]] = True

    loose_gt, loose_det = np.zeros(n_gt + 1, bool), np.zeros(n_det + 1, bool)
    found_gt, found_det = _one_to_one(g, p, iou, score["match_iou"])
    loose_gt[found_gt] = loose_det[found_det] = True
    big_gt, big_det = gt_d >= score["min_diameter_px"], det_d >= score["min_diameter_px"]
    big_gt[0] = big_det[0] = False
    # je Seite zählt die Größe der eigenen Pore, der Partner darf kleiner sein
    counted = int(big_gt.sum() + big_det.sum())
    hits = int((loose_gt & big_gt).sum() + (loose_det & big_det).sum())

    phantom = big_det.copy()
    phantom[p] = False
    values = Score(
        image_px=int(gt.size), gt_px=gt_px, det_px=det_px, tp=tp,
        pixel_f1=2 * tp / (gt_px + det_px) if gt_px + det_px else 1.0,
        object_f1=hits / counted if counted else 1.0,
        object_f1_strict=2 * int(good.sum()) / (n_gt + n_det) if n_gt + n_det else 1.0,
        phantoms=int(phantom.sum()),
        gt_pores=pd.DataFrame({"diameter_px": gt_d[1:], "matched": strict_gt[1:]}),
        det_pores=pd.DataFrame({"diameter_px": det_d[1:], "matched": strict_det[1:]}),
        pairs=pd.DataFrame({"gt_diameter_px": gt_d[g[good]], "area_error": det_area[p[good]] / gt_area[g[good]] - 1}))
    return values, phantom[det_labels]


# ---------------------------------------------------------------- ein Modell

def _write_marked(path: Path, record, marked: np.ndarray) -> None:
    image = np.array(data.load_image(record))
    if image.dtype != np.uint8:
        image = (image // 257).astype(np.uint8)
    image[marked] = RED
    imageio.write_png(path, image)


def _safe(name: str) -> str:
    return name.replace("/", "_")[-100:]


def write_worst(out: Path, model: str, test: list, scores: list[Score], packed: list, count: int) -> None:
    """packed: je Bild (falsche Pixel, Phantom-Pixel) als Bitfelder."""
    def mask(i, kind):
        shape = (test[i].height, test[i].width)
        return np.unpackbits(packed[i][kind], count=shape[0] * shape[1]).reshape(shape).astype(bool)

    worst = sorted((i for i, s in enumerate(scores) if s.gt_px and s.tp < max(s.gt_px, s.det_px)),
                   key=lambda i: scores[i].image_score)[:count]
    phantoms = sorted((i for i, s in enumerate(scores) if s.phantoms), key=lambda i: -scores[i].phantoms)[:count]
    for kind, name, chosen in ((0, "worst_images", worst), (1, "worst_phantoms", phantoms)):
        folder = out / name / model
        folder.mkdir(parents=True, exist_ok=True)
        for rank, i in enumerate(chosen, 1):
            value = f"score{scores[i].image_score:.3f}" if kind == 0 else f"{scores[i].phantoms}phantome"
            _write_marked(folder / f"{rank:02d}_{value}_{_safe(test[i].name)}.png", test[i], mask(i, kind))


def evaluate_model(name: str, folder: Path, test: list, device: str, settings: dict, out: Path) -> tuple[list, float]:
    recipe, net = compat.load(folder, device)
    threshold = float(recipe["threshold"])
    scores, packed = [], []
    for record in tqdm(test, desc=name, unit="Bild", leave=False, dynamic_ncols=True):
        gt = data.load_mask(record)
        prob = compat.predict(net, recipe, np.array(data.load_image(record)), device, 8 if device == "cuda" else 2)
        det = prob >= threshold
        values, phantom = compare(det, gt, settings["match_iou"], settings["score"])
        scores.append(values)
        packed.append((np.packbits(det != gt), np.packbits(phantom)))
    write_worst(out, name, test, scores, packed, settings["worst_images"])
    return scores, threshold


# ---------------------------------------------------------------- Rangliste

def score_parts(scores: list[Score]) -> np.ndarray:
    """Je Bild: Porenbild (0/1), Pixel-F1, Objekt-F1, Phantome und Fläche [Mpx] der Bilder ohne Poren."""
    return np.array([[1, s.pixel_f1, s.object_f1, 0, 0] if s.gt_px else [0, 0, 0, s.phantoms, s.image_px / 1e6]
                     for s in scores], dtype=float)


def total_score(sums: np.ndarray, lam: float) -> np.ndarray:
    """Score aus den Summen von score_parts (letzte Achse)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = 0.5 * (sums[..., 1] + sums[..., 2]) / sums[..., 0]
        phantoms = np.where(sums[..., 4] > 0, sums[..., 3] / sums[..., 4], 0.0)
    return f1 - lam * phantoms


def ranking(scores: dict[str, list[Score]], thresholds: dict, leak: dict, groups: list[str], cfg: dict) -> pd.DataFrame:
    lam = cfg["phantom_lambda"]
    parts = {m: score_parts(s) for m, s in scores.items()}
    rows = []
    for model, s in scores.items():
        pores = [v for v in s if v.gt_px]
        negative = [v for v in s if not v.gt_px]
        error = np.array([100 * (v.det_px - v.gt_px) / v.image_px for v in s])
        rows.append({
            "Modell": model, "Score": float(total_score(parts[model].sum(axis=0), lam)),
            "Pixel-F1": np.mean([v.pixel_f1 for v in pores]), "Objekt-F1": np.mean([v.object_f1 for v in pores]),
            "Objekt-F1 streng": np.mean([v.object_f1_strict for v in pores]),
            "Phantome/Mpx (Bilder ohne Poren)":
                sum(v.phantoms for v in negative) / sum(v.image_px for v in negative) * 1e6 if negative else np.nan,
            "Phantome/Mpx (alle Bilder)": sum(v.phantoms for v in s) / sum(v.image_px for v in s) * 1e6,
            "Phantome (alle Bilder)": sum(v.phantoms for v in s),
            "Porositätsfehler Mittel [pp]": error.mean(), "Porositätsfehler Betrag [pp]": np.abs(error).mean(),
            "Bilder mit Poren": len(pores), "Bilder ohne Poren": len(negative), "Schwelle": thresholds[model],
            "Leck": leak[model][0]})
    table = pd.DataFrame(rows).sort_values("Score", ascending=False, kind="stable").reset_index(drop=True)
    table.insert(0, "Platz", np.arange(1, len(table) + 1))
    for column in ("Pixel-F1", "Objekt-F1", "Objekt-F1 streng"):
        table.insert(table.columns.get_loc(column) + 1, f"Platz {column}",
                     table[column].rank(ascending=False, method="min").astype(int))

    # Abstand zum besten Modell ohne Leck; Bootstrap über Aufnahmen (Ausschnitte einer Aufnahme ähneln sich)
    fair = table[table["Leck"] != "ja"]
    best = (fair if len(fair) else table)["Modell"].iloc[0]
    codes, names = pd.factorize(np.array(groups))
    rng = np.random.default_rng(0)
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=int(cfg["bootstrap"]))

    def resampled(model):
        by_group = np.zeros((len(names), parts[model].shape[1]))
        np.add.at(by_group, codes, parts[model])
        return total_score(draws @ by_group, lam)

    reference = resampled(best)
    gap, low, high, equal = [], [], [], []
    for _, row in table.iterrows():
        gap.append(row["Score"] - table.loc[table["Modell"] == best, "Score"].iloc[0])
        difference = resampled(row["Modell"]) - reference
        difference = difference[np.isfinite(difference)]
        lo, hi = np.percentile(difference, [2.5, 97.5]) if len(difference) else (np.nan, np.nan)
        low.append(lo)
        high.append(hi)
        equal.append("Bezug" if row["Modell"] == best else "nein" if hi < 0 or lo > 0 else "ja")
    at = table.columns.get_loc("Score") + 1
    for offset, (name, values) in enumerate((("Abstand zum besten", gap), ("Abstand von (95 %)", low),
                                             ("Abstand bis (95 %)", high), ("Abstand kann Zufall sein", equal))):
        table.insert(at + offset, name, values)
    phantoms = "Phantome/Mpx (Bilder ohne Poren)"
    if table[phantoms].isna().all():
        phantoms = "Phantome/Mpx (alle Bilder)"
    candidates = table[table["Abstand kann Zufall sein"].isin(["Bezug", "ja"])
                       & ((table["Leck"] != "ja") | (table["Modell"] == best))]
    choice = candidates.loc[candidates[phantoms].idxmin(), "Modell"]
    table.insert(2, "Empfehlung", np.where(table["Modell"] == choice, "x", ""))
    return table


# ---------------------------------------------------------------- Ablauf

def _new_folder(parent: Path) -> Path:
    stamp = f"{datetime.now():%Y-%m-%d_%H%M}"
    folder, number = parent / stamp, 2
    while folder.exists():
        folder, number = parent / f"{stamp}_{number}", number + 1
    folder.mkdir(parents=True)
    return folder


def run(settings: dict) -> int:
    if not settings["models"].is_dir():
        raise SystemExit(f"Modellordner fehlt: {settings['models']}")
    notes: list[dict] = []
    models = find_models(settings["models"], notes)
    if not models:
        reasons = "".join(f"\n  {n['model']}: {n['message']}" for n in notes)
        raise SystemExit(f"kein Modell in {settings['models']} (je Modell ein Ordner mit weights.pt + model.yaml)"
                         f"{reasons}")
    d = settings["data"]
    records, skipped = data.pair(d["images"], d["masks"])
    out = _new_folder(settings["output"])
    shutil.copyfile(settings["config_path"], out / "evaluate_config_used.yaml")
    console = Console(out / "log.txt")
    with hardware.prevent_sleep(True):
        return _run(settings, models, records, skipped, notes, out, console)


def _run(settings, models, records, skipped, notes, out, console) -> int:
    d = settings["data"]
    console.log(f"{len(records)} Testbilder werden geladen …")
    test, broken = data.build_cache(records, d["cache"], d["mask_threshold"], console, "test")
    notes += [note("-", f"Bild übersprungen: {s['file']}: {s['reason']}") for s in skipped + broken]
    if not any(r.pore_px for r in test):
        raise SystemExit("keine Testbilder mit Poren")
    data.assign_groups(test, d["group_rules"])
    if not any(r.negative for r in test):
        notes.append(note("-", "keine Testbilder ohne Poren: Phantome zählen nicht im Score"))
    device = hardware.resolve_device(settings["device"])
    console.log(f"{len(models)} Modelle, {len(test)} Bilder ({sum(r.negative for r in test)} ohne Poren), {device}")

    scores, thresholds, leak = {}, {}, {}
    for number, (name, folder) in enumerate(models.items(), 1):
        try:
            scores[name], thresholds[name] = evaluate_model(name, folder, test, device, settings, out)
        except Exception as error:      # noqa: BLE001 – die anderen Modelle laufen weiter
            reason = f"{type(error).__name__}: {(str(error).splitlines() or [''])[0][:200]}"
            if "Unpickling" in reason:
                reason = f"{compat.WEIGHTS_FILE} ist beschädigt oder keine Gewichtsdatei"
            notes.append(note(name, f"nicht ausgewertet: {reason}"))
            console.log(f"[{number}/{len(models)}] {name}: FEHLER {reason}")
            continue
        finally:
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()
        leak[name] = find_leak(folder, test, d["group_rules"])
        if leak[name][1]:
            notes.append(note(name, leak[name][1]))
        console.log(f"[{number}/{len(models)}] {name}: fertig")
    if not scores:
        raise SystemExit(f"kein Modell konnte ausgewertet werden, siehe {out / 'log.txt'}")

    table = ranking(scores, thresholds, leak, [r.group for r in test], settings["score"])
    order = list(table["Modell"])
    scores = {m: scores[m] for m in order}
    compare_report.write_all(out, table, [r.name for r in test], scores, notes, settings)

    show = table[["Platz", "Modell", "Empfehlung", "Score", "Abstand kann Zufall sein", "Pixel-F1", "Objekt-F1",
                  "Phantome/Mpx (Bilder ohne Poren)", "Leck"]]
    console.log("\n" + show.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n")
    for entry in notes:
        console.log(f"Hinweis {entry['model']}: {entry['message']}")
    console.log(f"-> {out}")
    return 0
