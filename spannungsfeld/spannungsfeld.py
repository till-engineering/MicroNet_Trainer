"""Farbbild einer FEM-Spannung (feste Farbstufen, freigestellt) -> Spannungsfeld für Pore_Detection.

    python spannungsfeld.py farben  input/bild.png     Farben finden, input/bild.yaml anlegen
    python spannungsfeld.py rechnen input/bild.yaml    interpolieren, Plot + output/bild/bild.yaml

Eigenständig: benutzt nichts aus dem MicroNet_Trainer, der Ordner kann einfach gelöscht werden.
Bekannt ist je Pixel nur die Stufe (von ... bis). Gesucht wird das glatteste Feld (kleinste Krümmung), das
überall in seiner Stufe bleibt; an der Grenze zweier Nachbarstufen ergibt sich so deren gemeinsamer Wert.
"""

import argparse
import colorsys
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTSIDE, UNKNOWN = -2, -1       # Stufenkarte: außerhalb / Bohrung, im Bauteil ohne sichere Farbe

TEMPLATE = """# Einstellungen für {image} – grenzen eintragen, dann: python spannungsfeld.py rechnen {yaml}
bild: {image}
name: {stem}
einheit: MPa                    # nur für den Plot; die Ausgabe für Pore_Detection ist relativ (0..1)

# Farben von der NIEDRIGSTEN zur HÖCHSTEN Spannung (Vorschlag: blau -> rot, bitte mit der Legende prüfen).
farben:
{colors}
# Grenzen der Stufen aus der Legende, aufsteigend, eine mehr als Farben ({count} Werte).
grenzen: null                   # z. B. [0, 50, 100, 150, 200, 250, 300]

farbtoleranz: 20                # erlaubte Abweichung von der Farbe (Delta E, Lab): 10 streng, 20 normal, 35 locker
                                # weiter weg = unsicher, wird interpoliert (Kontrolle: kontrolle.png, magenta)
luecke_max_px: 50               # transparente Flecken bis zu dieser Fläche werden gefüllt, größere = Bohrung

bezug: null                     # Spannung, die 1.0 entspricht; null = höchster Betrag der Grenzen
betrag: false                   # true = Betrag der Spannung (nötig, wenn Grenzen negativ sind)
ausschnitt: null                # [links, oben, rechts, unten] in Bildpixeln; null = ganzes Bauteil
drehen: 0                       # 0 | 90 | 180 | 270 Grad gegen den Uhrzeigersinn; danach: oben = Außenseite (zeta 1)
rechen_px: 400                  # Auflösung der Rechnung (längere Seite)
raster_px: 120                  # Stützpunkte der Ausgabe (längere Seite)
"""


# ---------------------------------------------------------------- Bild, Bauteil, Stufen

def to_lab(rgb) -> np.ndarray:
    return cv2.cvtColor(np.asarray(rgb, np.float32) / 255, cv2.COLOR_RGB2LAB)


def read_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as image:
        rgba = np.array(image.convert("RGBA"))
    if rgba[..., 3].min() == 255:
        raise SystemExit(f"{path.name} hat keine transparenten Pixel – als freigestelltes PNG speichern")
    return rgba[..., :3], rgba[..., 3]


def part_mask(alpha: np.ndarray, max_gap: int) -> tuple[np.ndarray, int, int]:
    """Bauteil: 1 px transparenter Rand, von der Ecke füllen (4er-Nachbarschaft, läuft nicht durch
    diagonale Ritzen). Nicht erreichte transparente Flecken: klein = Lücke, groß = Bohrung."""
    empty = np.pad((alpha < 128).astype(np.uint8), 1, constant_values=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
    area = stats[:, cv2.CC_STAT_AREA].copy()
    outside = labels[0, 0]
    ids = [i for i in range(1, n) if i != outside]
    gaps = [i for i in ids if area[i] <= max_gap]
    part = (empty == 0) | np.isin(labels, gaps)
    return part[1:-1, 1:-1], len(gaps), len(ids) - len(gaps)


def classify(rgb, alpha, part, colors, tolerance):
    """Stufe je Pixel (nächste Farbe innerhalb der Toleranz) und Abstand zur Farbe."""
    lab, targets = to_lab(rgb), to_lab(np.array([colors], np.uint8))[0]
    distance = np.stack([np.linalg.norm(lab - t, axis=2) for t in targets])
    band, nearest = distance.argmin(0), distance.min(0)
    known = part & (alpha >= 250) & (nearest <= tolerance)
    # Einzelpixel und 1 px breite Säume (Mischfarben an Farbkanten) sind keine echten Stufen
    count = np.stack([cv2.boxFilter((known & (band == k)).astype(np.float32), -1, (3, 3), normalize=False,
                                    borderType=cv2.BORDER_CONSTANT) for k in range(len(colors))])
    known &= np.take_along_axis(count, band[None], 0)[0] >= 3.5
    return np.where(known, band, np.where(part, UNKNOWN, OUTSIDE)), nearest


# ---------------------------------------------------------------- Interpolation

def fill_nearest(values, known):
    """Unbekannte Zellen bekommen den Wert der nächsten bekannten."""
    _, index = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    table = np.zeros(index.max() + 1, values.dtype)
    table[index[known]] = values[known]
    return table[index]


def shrink(band, size, n_bands):
    """Stufenkarte auf size = (Höhe, Breite): je Zelle die häufigste Stufe."""
    def area(x):
        return cv2.resize(x.astype(np.float32), size[::-1], interpolation=cv2.INTER_AREA)
    inside = area(band != OUTSIDE)
    shares = np.stack([area(band == k) for k in range(n_bands)])
    best = shares.argmax(0)
    out = np.where(shares.max(0) >= 0.5 * np.maximum(inside, 1e-6), best, UNKNOWN)
    return np.where(inside >= 0.5, out, OUTSIDE)


def smooth_field(start, inside, low, high, penalty=0.01, outer=12, inner=80):
    """Kleinste Krümmung im Bauteil (nie über Bohrungen hinweg); Verlassen der Stufe kostet (CG)."""
    wxx = inside[:, :-2] & inside[:, 1:-1] & inside[:, 2:]
    wyy = inside[:-2] & inside[1:-1] & inside[2:]
    wxy = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
    wx, wy = inside[:, :-1] & inside[:, 1:], inside[:-1] & inside[1:]

    def curvature(u):
        out = 1e-9 * u
        d = (u[:, :-2] - 2 * u[:, 1:-1] + u[:, 2:]) * wxx
        out[:, :-2] += d; out[:, 1:-1] -= 2 * d; out[:, 2:] += d
        d = (u[:-2] - 2 * u[1:-1] + u[2:]) * wyy
        out[:-2] += d; out[1:-1] -= 2 * d; out[2:] += d
        d = 2 * (u[:-1, :-1] - u[1:, :-1] - u[:-1, 1:] + u[1:, 1:]) * wxy
        out[:-1, :-1] += d; out[1:, :-1] -= d; out[:-1, 1:] -= d; out[1:, 1:] += d
        d = 1e-6 * (u[:, 1:] - u[:, :-1]) * wx          # hält dünne Stege zusammen
        out[:, 1:] += d; out[:, :-1] -= d
        d = 1e-6 * (u[1:] - u[:-1]) * wy
        out[1:] += d; out[:-1] -= d
        return out

    u, active = np.where(inside, start, 0.0), None
    for _ in range(outer):
        under, over = inside & (u < low), inside & (u > high)
        now = under | over
        if active is not None and np.array_equal(now, active):
            break
        active = now
        target = np.where(under, low, np.where(over, high, 0.0))
        r = (penalty * active * (target - u) - curvature(u)) * inside
        p, rr = r.copy(), float((r * r).sum())
        stop = max(rr * 1e-7, 1e-24)
        for _ in range(inner):
            if rr <= stop:
                break
            ap = (curvature(p) + penalty * active * p) * inside
            step = rr / float((p * ap).sum())
            u, r = u + step * p, r - step * ap
            new = float((r * r).sum())
            p, rr = r + new / rr * p, new
    return u


def interpolate(band, limits, work_px):
    """Vom Groben zum Feinen. Rückgabe: Feld (Werte 0..1 zwischen den äußeren Grenzen), Stufenkarte."""
    limits = np.asarray(limits, np.float64)
    unit = (limits - limits[0]) / (limits[-1] - limits[0])
    n = len(unit) - 1
    height, width = band.shape
    scale = min(1.0, work_px / max(height, width))
    sizes = [(max(round(height * scale), 3), max(round(width * scale), 3))]
    while min(sizes[-1]) >= 40:
        sizes.append((sizes[-1][0] // 2, sizes[-1][1] // 2))
    field = None
    for size in reversed(sizes):
        small = shrink(band, size, n)
        known, inside = small >= 0, small != OUTSIDE
        if not known.any():
            continue
        low = np.where(known, unit[np.maximum(small, 0)], 0.0)
        high = np.where(known, unit[np.maximum(small, 0) + 1], 1.0)
        if field is None:
            field = fill_nearest((low + high) / 2, known)
        else:
            field = cv2.resize(field, size[::-1], interpolation=cv2.INTER_LINEAR)
        field = smooth_field(field, inside, low, high)
        raw = field
        field = fill_nearest(np.clip(field, low, high), inside)
    moved = float(np.mean(np.abs(raw - field)[known] > 0.02))
    return field, small, moved


# ---------------------------------------------------------------- Ausgabe

def sample_grid(field, count):
    """Stützpunkte xi (links -> rechts) und zeta (unten -> oben) von 0 bis 1, bilinear."""
    height, width = field.shape
    long = max(height, width)
    nx, nz = max(round(count * width / long), 2), max(round(count * height / long), 2)
    xi, zeta = np.linspace(0, 1, nx), np.linspace(0, 1, nz)
    x, y = np.meshgrid(xi * width - 0.5, (1 - zeta) * height - 0.5)
    sigma = cv2.remap(field.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    return xi, zeta, sigma


def write_field(path, name, xi, zeta, sigma, note):
    def row(values):
        return "[" + ", ".join(f"{v:.4f}" for v in values) + "]"
    lines = [f"# {note}", f"name: {yaml.safe_dump(name, allow_unicode=True, width=1000).splitlines()[0]}",
             'unit: "-"', "grid:", f"  xi: {row(xi)}", f"  zeta: {row(zeta)}",
             "  sigma:            # Zeilen = zeta (unten -> oben), Spalten = xi"]
    path.write_text("\n".join(lines + [f"    - {row(r)}" for r in sigma]) + "\n", encoding="utf-8")


def plot_field(path, field, inside, levels, name, unit, reference):
    """Feld im Bauteil mit den Stufengrenzen als Linien, daneben Verläufe über die Höhe."""
    height, width = field.shape
    shown = np.ma.masked_array(field, ~inside)
    low, high = min(levels), max(levels)
    fig, (ax, side) = plt.subplots(1, 2, figsize=(13, 5.5), width_ratios=[2.6, 1], layout="constrained")
    ax.set_facecolor("#f0efec")
    picture = ax.imshow(shown, cmap="Blues", vmin=low, vmax=high, extent=(0, width, 0, height),
                        interpolation="nearest")
    x, y = np.arange(width) + 0.5, height - np.arange(height) - 0.5
    inner = [v for v in levels if low < v < high]
    if inner:
        lines = ax.contour(x, y, shown, levels=inner, colors="#0b0b0b", linewidths=0.7)
        ax.clabel(lines, fmt="%g", fontsize=8)
    ax.set_xticks(np.linspace(0, width, 6), [f"{v:.1f}" for v in np.linspace(0, 1, 6)])
    ax.set_yticks(np.linspace(0, height, 6), [f"{v:.1f}" for v in np.linspace(0, 1, 6)])
    ax.set(xlabel="ξ (links → rechts)", ylabel="ζ (innen / unten → außen / oben)",
           title=f"{name}: interpolierte Spannung")
    bar = fig.colorbar(picture, ax=ax, shrink=0.85, label=f"Spannung in {unit}")
    bar.ax.axhline(field[inside].max(), color="#e34948", lw=1.5)
    for xi, color in zip((0.25, 0.5, 0.75), ("#2a78d6", "#eb6834", "#1baf7a")):
        column = min(int(xi * width), width - 1)
        side.plot(shown[:, column], y / height, lw=2, color=color, label=f"ξ = {xi:g}")
    for level in levels:
        side.axvline(level, color="#c3c2b7", lw=0.7, zorder=0)
    side.set(ylim=(0, 1), xlabel=f"Spannung in {unit}", ylabel="ζ", title="Verlauf über die Höhe")
    side.legend(frameon=False)
    side.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, -0.03, f"1,0 in der Ausgabe = {reference:g} {unit} · rote Linie in der Skala = höchster Wert im Feld",
             fontsize=9, color="#52514e")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_check(path, rgb, part, band, colors, limits, unit):
    """Original | erkannte Stufen; magenta = unsicher (außerhalb der Toleranz), wird interpoliert."""
    original = np.where(part[..., None], rgb, 255)
    stages = np.full_like(rgb, 255)
    for k, color in enumerate(colors):
        stages[band == k] = color
    stages[band == UNKNOWN] = (255, 0, 255)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, picture, title in zip(axes, (original, stages), ("Original", "erkannte Stufen")):
        ax.imshow(picture, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    names = [f"{a:g} – {b:g} {unit}" for a, b in zip(limits, limits[1:])] + ["unsicher"]
    handles = [plt.Rectangle((0, 0), 1, 1, fc=np.array(c) / 255, ec="#898781")
               for c in [*colors, (255, 0, 255)]]
    fig.legend(handles, names, loc="outside lower center", ncols=len(names), frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- Befehle

def find_colors(image_path: Path, count: int, overwrite: bool) -> None:
    config = image_path.with_suffix(".yaml")
    if config.exists() and not overwrite:
        raise SystemExit(f"{config} gibt es schon – mit --neu überschreiben")
    rgb, alpha = read_image(image_path)
    pixels = rgb[alpha >= 250]
    bins, inverse, amount = np.unique(pixels // 8, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mean = np.stack([np.bincount(inverse, pixels[:, c]) for c in range(3)], 1) / amount[:, None]
    lab, free, found = to_lab(mean[None])[0], np.ones(len(bins), bool), []
    while len(found) < count and free.any():
        # Kern: die Stelle im Farbraum mit den meisten Pixeln in der Nähe
        candidates = np.flatnonzero(free)[np.argsort(-amount[free])[:200]]
        weight = [amount[free & (np.linalg.norm(lab - lab[i], axis=1) < 8)].sum() for i in candidates]
        centre = candidates[int(np.argmax(weight))]
        near = free & (np.linalg.norm(lab - lab[centre], axis=1) < 8)
        taken = free & (np.linalg.norm(lab - lab[centre], axis=1) < 22)
        color = np.average(mean[near], axis=0, weights=amount[near]).round().astype(int)
        found.append((color.tolist(), amount[taken].sum() / len(pixels)))
        free &= ~taken

    def order(entry):               # blau (240°) -> rot (0°); Violett / Magenta vor Blau
        hue = colorsys.rgb_to_hsv(*(v / 255 for v in entry[0]))[0] * 360
        return -(hue if hue < 330 else hue - 360)
    found.sort(key=order)
    lines = "".join(f"  - {color}".ljust(32) + f"# {100 * share:.1f} % der Fläche\n" for color, share in found)
    config.write_text(TEMPLATE.format(image=image_path.name, yaml=config.name, stem=image_path.stem, colors=lines,
                                      count=len(found) + 1), encoding="utf-8")
    print("Gefundene Farben (niedrig -> hoch, bitte prüfen):")
    for i, (color, share) in enumerate(found, 1):
        print(f"  {i}. RGB {color}  {100 * share:.1f} %")
        if share < 0.005:
            print("     ^ sehr selten: kleine Spannungsspitze oder nur Mischfarbe an Kanten? Mit der Legende vergleichen!\n"
                  "       Mischfarbe: Zeile durch die fehlende Farbe der Legende ersetzen (RGB, an der richtigen Stelle)")
    print(f"-> {config}\nJetzt dort 'grenzen' eintragen ({len(found) + 1} Werte).")


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    colors, limits = cfg["farben"], cfg["grenzen"]
    if not limits:
        raise SystemExit(f"{path.name}: 'grenzen' eintragen ({len(colors) + 1} Werte aus der Legende)")
    if len(limits) != len(colors) + 1:
        raise SystemExit(f"{path.name}: {len(colors)} Farben brauchen {len(colors) + 1} grenzen, nicht {len(limits)}")
    if np.any(np.diff(np.asarray(limits, float)) <= 0):
        raise SystemExit(f"{path.name}: grenzen müssen aufsteigend sein (Farben: niedrig -> hoch)")
    if min(limits) < 0 and not cfg["betrag"]:
        raise SystemExit(f"{path.name}: negative Spannungen – Pore_Detection braucht 0..1, also betrag: true setzen")
    if cfg["drehen"] not in (0, 90, 180, 270):
        raise SystemExit(f"{path.name}: drehen muss 0, 90, 180 oder 270 sein")
    return cfg


def compute(config_path: Path) -> None:
    cfg = load_config(config_path)
    colors, limits, unit = cfg["farben"], [float(v) for v in cfg["grenzen"]], cfg["einheit"]
    rgb, alpha = read_image(config_path.parent / cfg["bild"])
    part, gaps, holes = part_mask(alpha, int(cfg["luecke_max_px"]))
    band, distance = classify(rgb, alpha, part, colors, float(cfg["farbtoleranz"]))

    print(f"Bauteil: {part.sum()} px, {gaps} kleine Lücken gefüllt, {holes} Bohrungen offen gelassen")
    print("Stufe                      Anteil   Abweichung (Median / 95 %)")
    for k, (a, b) in enumerate(zip(limits, limits[1:])):
        sel = band == k
        spread = "%.1f / %.1f" % tuple(np.percentile(distance[sel], [50, 95])) if sel.any() else "kommt nicht vor"
        print(f"  {f'{a:g} - {b:g} {unit}':<24}{100 * sel.sum() / part.sum():6.1f} %   {spread}")
    unsure = (band == UNKNOWN).sum() / part.sum()
    print(f"  unsicher                {100 * unsure:6.1f} %")
    if unsure > 0.1:
        print("WARNUNG: viele unsichere Pixel – farbtoleranz erhöhen oder Farben prüfen (kontrolle.png, magenta)")
    if not (band >= 0).any():
        raise SystemExit("keine Farbe erkannt – farben / farbtoleranz prüfen")

    out = HERE / "output" / config_path.stem
    out.mkdir(parents=True, exist_ok=True)
    plot_check(out / "kontrolle.png", rgb, part, band, colors, limits, unit)

    if cfg["ausschnitt"]:
        x0, y0, x1, y1 = (int(v) for v in cfg["ausschnitt"])
        band = band[y0:y1, x0:x1]
        if not (band >= 0).any():
            raise SystemExit("im ausschnitt liegt kein Bauteil")
    else:
        ys, xs = np.nonzero(band != OUTSIDE)
        band = band[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    band = np.ascontiguousarray(np.rot90(band, cfg["drehen"] // 90))

    field, small, moved = interpolate(band, limits, int(cfg["rechen_px"]))
    field = limits[0] + field * (limits[-1] - limits[0])
    levels = limits
    if cfg["betrag"]:
        field, levels = np.abs(field), sorted({abs(v) for v in limits} | ({0.0} if limits[0] < 0 < limits[-1] else set()))
    reference = float(cfg["bezug"] or max(levels))
    inside = small != OUTSIDE
    if moved > 0.05:
        print(f"Hinweis: {100 * moved:.0f} % der Zellen mussten in ihre Stufe zurückgeholt werden "
              f"(Farbsprünge oder falsche Reihenfolge der Farben?)")

    xi, zeta, sigma = sample_grid(field / reference, int(cfg["raster_px"]))
    if sigma.max() > 1.0001:
        print("WARNUNG: Werte über 1 – bezug ist kleiner als die höchste Spannung")
    target = out / f"{config_path.stem}.yaml"
    write_field(target, f"{cfg['name']} (relative)", xi, zeta, sigma,
                f"Aus {cfg['bild']} interpoliert; relative Spannung, 1 = {reference:g} {unit}")
    np.save(out / "spannung.npy", np.where(inside, field, np.nan).astype(np.float32))
    plot_field(out / "plot.png", field, inside, levels, cfg["name"], unit, reference)

    empty = 1 - inside.mean()
    print(f"Feld im Bauteil: {field[inside].min():.4g} bis {field[inside].max():.4g} {unit}; 1,0 = {reference:g} {unit}")
    if empty > 0.02:
        print(f"Hinweis: {100 * empty:.0f} % des Rechtecks liegen außerhalb des Bauteils und tragen dort den Wert "
              f"der nächsten Bauteilstelle (Pore_Detection braucht ein volles Rechteck)")
    print(f"-> {target}\n-> {out / 'plot.png'}\n-> {out / 'kontrolle.png'}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("farben", help="Farben finden und Einstellungsdatei anlegen")
    p.add_argument("bild", type=Path)
    p.add_argument("--anzahl", type=int, default=6)
    p.add_argument("--neu", action="store_true", help="vorhandene Einstellungsdatei überschreiben")
    p = commands.add_parser("rechnen", help="interpolieren, Plot und Feld schreiben")
    p.add_argument("einstellungen", type=Path)
    args = parser.parse_args()
    path = args.bild if args.command == "farben" else args.einstellungen
    if not path.is_file():
        raise SystemExit(f"Datei fehlt: {path}")
    if args.command == "farben":
        find_colors(path, args.anzahl, args.neu)
    else:
        compute(path)


if __name__ == "__main__":
    main()
