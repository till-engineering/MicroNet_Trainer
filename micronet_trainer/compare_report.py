"""Dateien des Modellvergleichs (compare.py): ranking.xlsx, overview.png und die vier Auswertungen aus
Pore_Detection dataset_eval/final_eval.py (gleiche Tabellen, Formeln und Diagramme, eine Spalte je Modell)."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .report import _plt

SHEET = "test"
NOTES = "notes"
F1_STEP = 0.05                  # Klassen des F1-Histogramms
MEDIAN_GROUPS = 10              # Flächenfehler: Median in so vielen Größengruppen
PALETTE = ["#0f6d8c", "#d9480f", "#5c940d", "#7c5cd6", "#e8590c", "#1971c2", "#c2255c", "#2b8a3e",
           "#f08c00", "#5f3dc4", "#0c8599", "#868e96"]
MARKERS = ["circle", "square", "triangle", "diamond"]       # nach 12 Modellen: gleiche Farbe, andere Form
COLORS = ("#0f6d8c", "#d9480f")
STYLE = {                       # Pore_Detection core/plotting.py
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "normal", "axes.labelsize": 9,
    "axes.edgecolor": "black", "axes.linewidth": 0.8, "axes.grid": False,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.color": "black", "ytick.color": "black", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.fontsize": 8, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black",
    "legend.framealpha": 1.0, "figure.facecolor": "white", "savefig.facecolor": "white",
}


# ---------------------------------------------------------------- Tabellen (scores: Modell -> Liste je Bild)

def porosity_tables(images: list[str], scores: dict):
    first = next(iter(scores.values()))
    x = np.array([100 * s.gt_px / s.image_px for s in first])
    table = pd.DataFrame({"image": images, "true_porosity_percent": x})
    rows = []
    for model, values in scores.items():
        y = np.array([100 * s.det_px / s.image_px for s in values])
        table[model] = y
        slope = intercept = r2 = np.nan
        if len(x) >= 2 and np.ptp(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            total = np.sum((y - y.mean()) ** 2)
            r2 = 1 - np.sum((y - slope * x - intercept) ** 2) / total if total > 0 else np.nan
        error = y - x
        rows.append({"model": model, "n": len(x), "mean_error_pp": error.mean(),
                     "std_error_pp": error.std(ddof=1) if len(x) >= 2 else np.nan,
                     "slope": slope, "intercept_pp": intercept, "r2": r2})
    return table, pd.DataFrame(rows)


def f1_tables(images: list[str], scores: dict):
    table = pd.DataFrame({"image": images, **{m: [s.pixel_f1 for s in v] for m, v in scores.items()}})
    medians = pd.DataFrame([{"model": m, "n": len(table), "median_f1": table[m].median()} for m in scores])
    n = round(1 / F1_STEP)
    hist = pd.DataFrame({"f1_class": [f"{i * F1_STEP:.2f}-{(i + 1) * F1_STEP:.2f}" for i in range(n)]})
    for model in scores:
        index = np.minimum(np.floor(np.round(table[model].to_numpy() / F1_STEP, 9)).astype(int), n - 1)
        hist[model] = np.bincount(index, minlength=n)
    return table, medians, hist


def size_tables(scores: dict, edges: list[float]):
    """Recall (Größe der GT-Pore) und Precision (Größe der erkannten Pore) je Klasse, Poren aller Bilder zusammen."""
    labels = [f"{lo:g}-{hi:g} px" for lo, hi in zip(edges, edges[1:])] + [f">={edges[-1]:g} px"]
    bins = list(edges) + [math.inf]
    rows = []
    for model, values in scores.items():
        gt = pd.concat([s.gt_pores for s in values], ignore_index=True)
        det = pd.concat([s.det_pores for s in values], ignore_index=True)
        gt_class = pd.cut(gt["diameter_px"].astype(float), bins, right=False, labels=labels)
        det_class = pd.cut(det["diameter_px"].astype(float), bins, right=False, labels=labels)
        for label in labels:
            g, d = gt.loc[gt_class == label, "matched"], det.loc[det_class == label, "matched"]
            found, correct = int(g.sum()), int(d.sum())
            rows.append({"model": model, "size_class": label, "images": len(values), "gt_pores": len(g),
                         "gt_found": found, "recall": found / len(g) if len(g) else np.nan,
                         "det_pores": len(d), "det_correct": correct,
                         "precision": correct / len(d) if len(d) else np.nan})
    long = pd.DataFrame(rows)
    recall, precision = (long.pivot(index="size_class", columns="model", values=kind).reindex(labels)[list(scores)]
                         .rename_axis(None, axis=1).reset_index() for kind in ("recall", "precision"))
    return long, recall, precision


# ---------------------------------------------------------------- Excel

class Workbook:
    def __init__(self, path: Path):
        import xlsxwriter
        self.book = xlsxwriter.Workbook(str(path))
        self.bold = self.book.add_format({"bold": True})
        self.number = self.book.add_format({"num_format": "0.0000"})
        self.mark = self.book.add_format({"bold": True, "bg_color": "#d8f0dc"})
        self.mark_number = self.book.add_format({"bold": True, "bg_color": "#d8f0dc", "num_format": "0.0000"})

    def table(self, ws, top: int, left: int, frame: pd.DataFrame, title: str | None = None, marked=()) -> int:
        """Schreibt die Tabelle und gibt die Zeile der Überschriften zurück; NaN = leere Zelle."""
        if title:
            ws.write(top, left, title, self.bold)
            top += 1
        for j, column in enumerate(frame.columns):
            ws.write_string(top, left + j, str(column), self.bold)
        for i, row in enumerate(frame.itertuples(index=False), 1):
            text, number = (self.mark, self.mark_number) if i - 1 in marked else (None, self.number)
            for j, value in enumerate(row):
                if isinstance(value, (float, np.floating)):
                    if np.isfinite(value):
                        ws.write_number(top + i, left + j, float(value), number)
                elif isinstance(value, (int, np.integer)):
                    ws.write_number(top + i, left + j, int(value), text)
                else:
                    ws.write_string(top + i, left + j, str(value), text)
        ws.set_column(left, left, max(12, min(40, max((len(str(v)) for v in frame.iloc[:, 0]), default=0) + 2)))
        return top

    def finish(self, notes: list[dict]) -> None:
        ws = self.book.add_worksheet(NOTES)
        if notes:
            self.table(ws, 0, 0, pd.DataFrame(notes))
            ws.set_column(1, 1, 120)
        else:
            ws.write(0, 0, "keine Hinweise")
        self.book.close()


def _marker(k: int) -> dict:
    c = PALETTE[k % len(PALETTE)]
    return {"type": MARKERS[k // len(PALETTE) % len(MARKERS)], "size": 5, "fill": {"color": c}, "border": {"color": c}}


def write_porosity(path: Path, table: pd.DataFrame, stats: pd.DataFrame, notes: list[dict]) -> None:
    wb = Workbook(path)
    ws = wb.book.add_worksheet(SHEET)
    head, n = wb.table(ws, 0, 0, table), len(table)
    left = len(table.columns) + 1
    stats_head = wb.table(ws, 0, left, stats, "per model: error = detected - true [percentage points]")
    top = stats_head + len(stats) + 2
    high = float(table.iloc[:, 1:].to_numpy(dtype=float).max()) * 1.05 or 1.0
    line = wb.table(ws, top, left, pd.DataFrame({"x": [0.0, high], "y = x": [0.0, high]}), "line y = x")
    chart = wb.book.add_chart({"type": "scatter", "subtype": "straight_with_markers"})
    for k in range(len(table.columns) - 2):
        chart.add_series({"name": [SHEET, head, 2 + k], "categories": [SHEET, head + 1, 1, head + n, 1],
                          "values": [SHEET, head + 1, 2 + k, head + n, 2 + k], "line": {"none": True},
                          "marker": _marker(k),
                          "trendline": {"type": "linear",
                                        "line": {"color": PALETTE[k % len(PALETTE)], "width": 1.25}}})
    chart.add_series({"name": "y = x", "categories": [SHEET, line + 1, left, line + 2, left],
                      "values": [SHEET, line + 1, left + 1, line + 2, left + 1],
                      "line": {"color": "black", "width": 1, "dash_type": "dash"}, "marker": {"type": "none"}})
    chart.set_title({"name": "Porosity"})
    chart.set_x_axis({"name": "true porosity [%]", "min": 0, "max": high, "major_gridlines": {"visible": False}})
    chart.set_y_axis({"name": "detected porosity [%]", "min": 0, "max": high, "major_gridlines": {"visible": False}})
    chart.set_legend({"position": "right"})
    chart.set_size({"width": 820, "height": 520})
    ws.insert_chart(top + 6, left, chart)
    wb.finish(notes)


def write_f1(path: Path, table: pd.DataFrame, medians: pd.DataFrame, hist: pd.DataFrame, notes: list[dict]) -> None:
    wb = Workbook(path)
    ws = wb.book.add_worksheet(SHEET)
    wb.table(ws, 0, 0, table)
    left = len(table.columns) + 1
    top = wb.table(ws, 0, left, medians, "pixel F1 per image: median") + len(medians) + 2
    head = wb.table(ws, top, left, hist, f"histogram: images per F1 class (classes of {F1_STEP})")
    chart, n = wb.book.add_chart({"type": "column"}), len(hist)
    for k in range(len(hist.columns) - 1):
        chart.add_series({"name": [SHEET, head, left + 1 + k], "categories": [SHEET, head + 1, left, head + n, left],
                          "values": [SHEET, head + 1, left + 1 + k, head + n, left + 1 + k],
                          "fill": {"color": PALETTE[k % len(PALETTE)]}, "border": {"none": True}})
    chart.set_title({"name": "Pixel F1 per image"})
    chart.set_x_axis({"name": "pixel F1"})
    chart.set_y_axis({"name": "images", "min": 0, "major_gridlines": {"visible": False}})
    chart.set_legend({"position": "right"})
    chart.set_size({"width": 1000, "height": 480})
    ws.insert_chart(head + n + 2, left, chart)
    wb.finish(notes)


def write_sizes(path: Path, long, recall, precision, notes: list[dict], match_iou: float) -> None:
    wb = Workbook(path)
    ws = wb.book.add_worksheet(SHEET)
    n, top, left = len(recall), 0, len(recall.columns) + 1
    for row, kind, frame, text in (
            (0, "recall", recall, "recall = GT pores found / GT pores (size of the GT pore)"),
            (27, "precision", precision,
             "precision = detected pores correct / detected pores (size of the detected pore)")):
        head = wb.table(ws, top, 0, frame, f"{text}; match IoU >= {match_iou:g}, pores of all images")
        top = head + n + 2
        chart = wb.book.add_chart({"type": "line"})
        for k in range(len(frame.columns) - 1):
            chart.add_series({"name": [SHEET, head, 1 + k], "categories": [SHEET, head + 1, 0, head + n, 0],
                              "values": [SHEET, head + 1, 1 + k, head + n, 1 + k],
                              "line": {"color": PALETTE[k % len(PALETTE)], "width": 2}, "marker": _marker(k)})
        chart.set_title({"name": f"{kind.capitalize()} over pore size"})
        chart.set_x_axis({"name": "equivalent diameter [px]"})
        chart.set_y_axis({"name": kind, "min": 0, "max": 1, "major_gridlines": {"visible": False}})
        chart.show_blanks_as("gap")
        chart.set_legend({"position": "right"})
        chart.set_size({"width": 820, "height": 500})
        ws.insert_chart(row, left, chart)
    wb.table(ws, top, 0, long, "counts per model and size class")
    wb.finish(notes)


def write_ranking(path: Path, table: pd.DataFrame, images: list[str], scores: dict, notes: list[dict],
                  cfg: dict) -> None:
    wb = Workbook(path)
    ws = wb.book.add_worksheet("Rangliste")
    marked = set(np.flatnonzero(table["Empfehlung"] == "x"))
    wb.table(ws, 0, 0, table, marked=marked)
    for j, column in enumerate(table.columns):
        width = max(len(str(column)), *(len(str(v)) if isinstance(v, str) else 8 for v in table[column])) + 2
        ws.set_column(j, j, min(width, 45))
    ws.freeze_panes(1, 2)
    text = [f"Score = 0,5 x Pixel-F1 + 0,5 x Objekt-F1 - {cfg['phantom_lambda']:g} x Phantome/Mpx (Bilder ohne Poren)",
            "Pixel-F1 und Objekt-F1: Mittel über die Bilder mit Poren",
            f"Objekt-F1: Pore gefunden ab IoU {cfg['match_iou']:g}, nur Poren ab {cfg['min_diameter_px']:g} px; "
            f"streng: match_iou der Größenauswertung, alle Poren",
            f"Phantom: erkannte Pore ab {cfg['min_diameter_px']:g} px, die keine echte Pore berührt",
            "Abstand: Score minus Score des besten Modells ohne Leck, mit 95-%-Bereich (zufällig gezogene Aufnahmen)",
            "Der Bereich enthält nicht den Zufall des Trainings (gleiche Einstellungen, anderer Startwert)",
            "Empfehlung (grün): unter allen Modellen, deren Abstand Zufall sein kann, das mit den wenigsten Phantomen",
            "Leck = ja: Testbilder waren im Training dieses Modells, die Werte sind zu gut; nie empfohlen, "
            "außer alle haben ein Leck"]
    for i, line in enumerate(text):
        ws.write_string(len(table) + 3 + i, 1, line)
    long = pd.DataFrame([{"Modell": m, "Bild": name, "mit Poren": "ja" if s.gt_px else "nein",
                          "Pixel-F1": s.pixel_f1, "Objekt-F1": s.object_f1, "Objekt-F1 streng": s.object_f1_strict,
                          "Phantome": s.phantoms, "Porosität wahr [%]": 100 * s.gt_px / s.image_px,
                          "Porosität erkannt [%]": 100 * s.det_px / s.image_px}
                         for m, values in scores.items() for name, s in zip(images, values)])
    ws = wb.book.add_worksheet("Bilder")
    wb.table(ws, 0, 0, long)
    ws.set_column(1, 1, 40)
    ws.set_column(2, 8, 18)
    ws.freeze_panes(1, 0)
    ws.autofilter(0, 0, len(long), len(long.columns) - 1)
    wb.finish(notes)


# ---------------------------------------------------------------- Bilder

def write_area_error(path: Path, pairs: pd.DataFrame, model: str) -> None:
    plt = _plt()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
        if not len(pairs):
            ax.text(0.5, 0.5, "no matched pores", ha="center", va="center", transform=ax.transAxes, color="#495057")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            error = 100 * pairs["area_error"]
            ax.scatter(pairs["gt_diameter_px"], error, s=6, color=COLORS[0], alpha=0.35, lw=0)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xscale("log")
            low, high = np.percentile(error, [1, 99])
            ax.set_ylim(min(low, -10) * 1.1, max(high, 10) * 1.1)
            groups = pd.qcut(np.log(pairs["gt_diameter_px"]), min(MEDIAN_GROUPS, len(pairs)), duplicates="drop")
            median = pairs.groupby(groups, observed=True).agg(d=("gt_diameter_px", "median"), e=("area_error", "median"))
            ax.plot(median["d"], 100 * median["e"], color=COLORS[1], lw=2, marker="o", ms=4,
                    label=f"median ({MEDIAN_GROUPS} groups)")
            ax.legend(loc="upper right")
        ax.set(xlabel="equivalent diameter GT [px]", ylabel="area detected / GT - 1 [%]",
               title=f"Area error of matched pores – {model} (n = {len(pairs)})")
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def write_overview(path: Path, table: pd.DataFrame) -> None:
    """Alle Modelle in der Reihenfolge der Rangliste: links Pixel-F1, rechts Phantom-Poren je Mpx."""
    phantoms, where = "Phantome/Mpx (Bilder ohne Poren)", "Bilder ohne Poren"
    if table[phantoms].isna().all():
        phantoms, where = "Phantome/Mpx (alle Bilder)", "alle Bilder"
    plt = _plt()
    rows = np.arange(len(table))
    names = [f"{p}. {m}{'  ★' if e else ''}{'  (Leck)' if leak == 'ja' else ''}" for p, m, e, leak in
             zip(table["Platz"], table["Modell"], table["Empfehlung"], table["Leck"])]
    with plt.rc_context({"font.size": 9, "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 1.7 + 0.34 * len(table)), sharey=True, layout="constrained")
        for ax, column, title, digits in (
                (axes[0], "Pixel-F1", "Pixel-F1 (Bilder mit Poren)\nhöher ist besser", 3),
                (axes[1], phantoms, f"Phantom-Poren je Megapixel ({where})\nniedriger ist besser", 2)):
            values = table[column].to_numpy(dtype=float)
            ax.barh(rows, values, height=0.55, color=COLORS[0])
            for y, value in zip(rows, values):
                ax.annotate(f"{value:.{digits}f}", (value, y), xytext=(4, 0), textcoords="offset points",
                            va="center", color="#333333")
            ax.set_xlim(0, max(float(np.nanmax(values)) * 1.15, 0.1))
            ax.set_title(title, loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#999999")
            ax.tick_params(length=0, colors="#333333")
            ax.xaxis.grid(True, color="#e6e6e6", lw=0.7)
            ax.set_axisbelow(True)
        axes[0].set_yticks(rows, names)
        axes[0].set_ylim(len(table) - 0.4, -0.6)
        fig.suptitle("Modellvergleich, sortiert nach Score (★ = Empfehlung)", x=0.01, ha="left", fontsize=12)
        fig.savefig(path, dpi=150)
        plt.close(fig)


def write_all(out: Path, table: pd.DataFrame, images: list[str], scores: dict, notes: list[dict],
              settings: dict) -> None:
    write_ranking(out / "ranking.xlsx", table, images, scores, notes, settings["score"])
    write_overview(out / "overview.png", table)
    write_porosity(out / "porosity.xlsx", *porosity_tables(images, scores), notes)
    write_f1(out / "pixel_f1.xlsx", *f1_tables(images, scores), notes)
    write_sizes(out / "recall_precision_size.xlsx", *size_tables(scores, settings["size_classes_px"]), notes,
                settings["match_iou"])
    (out / "area_error").mkdir(exist_ok=True)
    for model, values in scores.items():
        write_area_error(out / "area_error" / f"{model}.png",
                         pd.concat([s.pairs for s in values], ignore_index=True), model)
