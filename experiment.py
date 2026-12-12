import csv
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = {
    "rows": "task_1_matvec", "cols": "task_1_matvec", "blocks": "task_1_matvec",
    "cannon": "task_2_cannon", "dirichlet": "task_3_dirichlet",
}
CASES = [
    ("rows", [512, 2048], [1, 2, 4]),
    ("cols", [512, 2048], [1, 2, 4]),
    ("blocks", [512, 2048], [1, 2, 4]),
    ("cannon", [128, 256, 384], [1, 4]),
    ("dirichlet", [64, 128], [1, 2, 4]),
]


def run(method, n, processes):
    executable = ROOT / ("task_1_matvec/matvec" if method in {"rows", "cols", "blocks"} else
                         "task_2_cannon/cannon" if method == "cannon" else "task_3_dirichlet/dirichlet")
    args = ["/opt/homebrew/bin/mpirun", "-np", str(processes), str(executable)]
    args += [method, str(n)] if method in {"rows", "cols", "blocks"} else [str(n)]
    if method == "dirichlet":
        args += ["0.000001", "100000"]
    output = subprocess.check_output(args, text=True, cwd=ROOT).strip().splitlines()[-1]
    fields = output.split(",")
    return float(fields[3]), float(fields[4]), fields[5:]


def svg_plot(path, title, series, ylabel, ideal=False):
    width, height = 720, 440
    left, top, right, bottom = 75, 55, 25, 65
    all_points = [point for values in series.values() for point in values]
    xmax = max(point[0] for point in all_points)
    ymax = max(point[1] for point in all_points) * 1.12
    if ideal:
        ymax = max(ymax, xmax * 1.12)
    sx = lambda v: left + (width - left - right) * v / xmax
    sy = lambda v: height - bottom - (height - top - bottom) * v / ymax
    colors = ["#155e75", "#be123c", "#6d28d9", "#15803d", "#c2410c"]
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18">{title}</text>',
             f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#444"/>',
             f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#444"/>',
             f'<text x="{width/2}" y="{height-15}" text-anchor="middle" font-family="Arial" font-size="13">Число процессов</text>',
             f'<text x="18" y="{height/2}" transform="rotate(-90 18 {height/2})" text-anchor="middle" font-family="Arial" font-size="13">{ylabel}</text>']
    for tick in range(5):
        value = ymax * tick / 4
        yy = sy(value)
        lines += [f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e5e7eb"/>',
                  f'<text x="{left-8}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{value:.3g}</text>']
    for p in sorted({point[0] for point in all_points}):
        lines.append(f'<text x="{sx(p):.1f}" y="{height-bottom+20}" text-anchor="middle" font-family="Arial" font-size="11">{p}</text>')
    if ideal:
        lines.append(f'<path d="M {sx(1):.1f} {sy(1):.1f} L {sx(xmax):.1f} {sy(xmax):.1f}" fill="none" stroke="#9ca3af" stroke-dasharray="5 5"/>')
    for k, (label, points) in enumerate(series.items()):
        color = colors[k % len(colors)]
        coords = " ".join(f"{sx(p):.1f},{sy(v):.1f}" for p, v in points)
        lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for p, v in points:
            lines.append(f'<circle cx="{sx(p):.1f}" cy="{sy(v):.1f}" r="4" fill="{color}"/>')
        lines.append(f'<text x="{width-right-10}" y="{top+18*k}" text-anchor="end" font-family="Arial" font-size="12" fill="{color}">{label}</text>')
    path.write_text("\n".join(lines + ["</svg>"]), encoding="utf-8")


def main():
    results = []
    for method, sizes, counts in CASES:
        for n in sizes:
            for processes in counts:
                samples = [run(method, n, processes) for _ in range(3)]
                median = statistics.median(sample[0] for sample in samples)
                error = max(sample[1] for sample in samples)
                if error > (0.01 if method == "dirichlet" else 1e-8):
                    raise RuntimeError(f"Ошибка проверки: {method}, N={n}, p={processes}: {error}")
                results.append(dict(method=method, n=n, processes=processes, seconds=median, error=error,
                                    iterations=samples[0][2][0] if method == "dirichlet" else ""))
                print(method, n, processes, median, error, flush=True)
    for row in results:
        baseline = next(r["seconds"] for r in results if r["method"] == row["method"] and r["n"] == row["n"] and r["processes"] == 1)
        row["speedup"] = baseline / row["seconds"]
        row["efficiency"] = row["speedup"] / row["processes"]
    for folder in set(FOLDERS.values()):
        output = ROOT / folder / "results"
        output.mkdir(exist_ok=True)
        with (output / "timings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(r for r in results if FOLDERS[r["method"]] == folder)
    for method, sizes, _ in CASES:
        subset = [r for r in results if r["method"] == method]
        output = ROOT / FOLDERS[method] / "results"
        for key, title, unit in [("seconds", "Время выполнения", "Время, с"),
                                 ("speedup", "Ускорение", "Ускорение"),
                                 ("efficiency", "Эффективность", "Эффективность")]:
            series = {f"N = {n}": [(r["processes"], r[key]) for r in subset if r["n"] == n] for n in sizes}
            svg_plot(output / f"{method}_{key}.svg", f"{method}: {title}", series, unit, key == "speedup")


if __name__ == "__main__":
    main()
