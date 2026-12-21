"""Draws the pictures of README.md from the saved BetterBench runs, prints its tables and fills in the one that compares versions:
python tools/readme_art.py. Pyroclast's numbers are those of the newest version in docs/bench-results/vX.Y.Z (tools/version_bench.py)."""
import json, random, re, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "docs/bench-results/2026-12-20-betterbench-same-pc"  # NemoChonk: Avalon-TP, on the same PC
QWEN = ROOT / "docs/bench-results/2026-12-21-betterbench-qwen4-4bit-8bit"  # Qwen4: Avalon with both files, on the same PC
VERSIONS = sorted((d for d in (ROOT / "docs/bench-results").iterdir() if re.fullmatch(r"v\d+\.\d+\.\d+", d.name)), key=lambda d: [int(x) for x in d.name[1:].split(".")])
NEW = VERSIONS[-1]
NAMES = {"nemochonk": "NemoChonk 95B", "qwen4-4bit": "Qwen4 4-bit", "qwen4-8bit": "Qwen4 8-bit"}
number = lambda d: d.name[1:]
OUT = ROOT / "docs/img"
FONT = "font-family=\"'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif\""
TASKS = {"json": "JSON", "file_edit": "File edit", "math": "Math", "code": "Code", "summarization": "Summary", "prose": "Prose", "reasoning": "Reasoning", "chat": "Chat"}
MODES = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", line="#e3e3e3", c=("#f47230", "#257de0", "#00b894")),
         "dark": dict(bg="#191919", ink="#efefef", soft="#9c9c9c", line="#383838", c=("#e76624", "#338ced", "#00a888"))}


BOARD = {"light": dict(page="#f3f3f3", card="#ffffff", ink="#191919", soft="#666666", line="#dedede", c=("#257de0", "#f47230", "#00a583"), old="#8a8a8a"),
         "dark": dict(page="#0a0a0a", card="#191919", ink="#f2f2f2", soft="#9c9c9c", line="#2e2e2e", c=("#338ced", "#e76624", "#00a888"), old="#858585")}


def change(new, old):
    """In whole percent, with a real minus sign."""
    c = round((new / old - 1) * 100)
    return f"+{c}%" if c > 0 else f"\u2212{-c}%" if c < 0 else "0%"


class Board:
    """Cards and grouped bars; the first series is the one that counts."""
    def __init__(s, w, mode): s.w, s.m, s.o = w, BOARD[mode], []

    def text(s, x, y, text, size=13, soft=False, weight=400, end=False, halo=False):
        s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{s.m["soft" if soft else "ink"]}"' + (' text-anchor="end"' if end else "")
                   + (f' stroke="{s.m["card"]}" stroke-width="4" stroke-linejoin="round" paint-order="stroke"' if halo else "") + f'>{text}</text>')

    def box(s, x, y, w, h): s.o.append(f'<rect x="{x + .5}" y="{y + .5}" width="{w - 1}" height="{h - 1}" rx="12" fill="{s.m["card"]}" stroke="{s.m["line"]}"/>')

    def head(s, x, title, note):
        s.text(x, 52, title, 30, weight=600)
        s.text(x, 78, note, 14, True)

    def stat(s, x, y, w, h, label, value, note, beside):
        s.box(x, y, w, h)
        s.text(x + 20, y + 29, label, 13, True, 500)
        s.text(x + 20, y + 62, value, 27, weight=600)
        s.text(*((x + w - 20, y + 61) if beside else (x + 20, y + 86)), note, 12.5, True, end=beside)

    def panel(s, x, y, w, title, note, series, rows, top, step, names, room, last=False, versions=0):
        """Bars with their values and the speedup over the faster rival; `last`: the last row is a summary. `versions`: the second series is
        the version before, and a line follows every so many rows. Returns the height."""
        bar, gap, n = 14, 2, len(series)
        colours = (s.m["c"][0], s.m["old"]) if versions else s.m["c"]
        row, x0, right = 62 if n > 2 else 52, x + 24 + names, x + w - 24
        scale = (right - 58 - room - x0) / top
        y0 = y + 128
        ys = [y0 + i * row + (16 if last and i == len(rows) - 1 else 16 * (i // versions) if versions else 0) for i in range(len(rows))]
        bottom = ys[-1] + row - 6
        s.box(x, y, w, bottom + 38 - y)
        s.text(x + 24, y + 40, title, 21, weight=600)
        s.text(x + 24, y + 64, note, 13, True)
        lx = x + 24
        for i, which in enumerate(series):
            s.o.append(f'<rect x="{lx}" y="{y + 88}" width="12" height="12" rx="3" fill="{colours[i]}"/>')
            s.text(lx + 18, y + 98.5, which, 13, True)
            lx += 42 + len(which) * 6.4
        s.text(right, y + 98.5, "Change" if versions else "Speedup", 12.5, True, 500, True)
        for v in range(0, top + 1, step):
            s.o.append(f'<path d="M{x0 + v * scale:.1f} {y0 - 8}V{bottom}" stroke="{s.m["line"]}"/>')
            s.o.append(f'<text x="{x0 + v * scale:.1f}" y="{bottom + 19}" font-size="12" fill="{s.m["soft"]}" text-anchor="middle">{v:,}</text>')
        for r, (name, *vals) in enumerate(rows):
            summary = last and r == len(rows) - 1
            if summary or (versions and r and r % versions == 0): s.o.append(f'<path d="M{x + 24} {ys[r] - 15.5}H{right}" stroke="{s.m["soft"]}" stroke-opacity=".5"/>')
            mid = ys[r] + (n * bar + (n - 1) * gap) / 2 + 4.5
            s.text(x + 24, mid, name, 14, weight=600 if summary else 400)
            s.text(right, mid + 1, change(vals[0], vals[1]) if versions else f"{vals[0] / max(vals[1:]):.2f}x", 17, weight=600, end=True)
            for i, v in enumerate(vals):
                yb, l, shown = ys[r] + i * (bar + gap), v * scale, f"{v:,.1f}" if top < 1000 else f"{v:,}"
                s.o.append(f'<path d="M{x0:.1f} {yb}h{l - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}a4 4 0 0 1 -4 4h-{l - 4:.1f}z" fill="{colours[i]}"/>')
                s.text(x0 + l + 8, yb + 11.5, shown, 13, i > 0, 400 if i else 600, halo=True)
                if r == 0: s.text(x0 + l + 16 + len(shown) * 7.2, yb + 11.5, series[i], 12, True, halo=True)
        return bottom + 38 - y

    def ratios(s, x, y, w, names, rows, top):
        """How many times as fast each model is, with a line at 1x. Returns the height."""
        bar, gap, n = 16, 3, len(names)
        row, x0, right = n * (bar + gap) + 15, x + 134, x + w - 24
        scale, y0 = (right - 44 - x0) / top, y + 72
        bottom = y0 + len(rows) * row - 8
        s.box(x, y, w, bottom + 42 - y)
        lx = x + 24
        for i, name in enumerate(names):
            s.o.append(f'<rect x="{lx}" y="{y + 24}" width="12" height="12" rx="3" fill="{s.m["c"][i]}"/>')
            s.text(lx + 18, y + 34.5, name, 13, True)
            lx += 42 + len(name) * 6.4
        for v in range(top + 1):
            s.o.append(f'<path d="M{x0 + v * scale:.1f} {y0 - 8}V{bottom}" stroke="{s.m["line"]}"/>')
            s.o.append(f'<text x="{x0 + v * scale:.1f}" y="{bottom + 20}" font-size="12" fill="{s.m["soft"]}" text-anchor="middle">{v}x</text>')
        for r, (name, *vals) in enumerate(rows):
            top_y = y0 + r * row
            s.text(x + 24, top_y + (n * (bar + gap) - gap) / 2 + 4.5, name, 14)
            for i, v in enumerate(vals):
                yb, l = top_y + i * (bar + gap), v * scale
                s.o.append(f'<path d="M{x0:.1f} {yb}h{l - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}a4 4 0 0 1 -4 4h-{l - 4:.1f}z" fill="{s.m["c"][i]}"/>')
                s.text(x0 + l + 8, yb + 13, f"{v:.2f}x", 13.5, weight=600, halo=True)
        s.o.append(f'<path d="M{x0 + scale:.1f} {y0 - 8}V{bottom}" stroke="{s.m["ink"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
        return bottom + 42 - y

    def foot(s, x, y, right, split, note):
        s.text(x, y, note, 12.5, True)
        s.text(right if not split else x, y if not split else y + 19, "github.com/AlienTekOrigin/Pyroclast", 12.5, True, end=not split)

    def save(s, name, h, label):
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {h}" {FONT} role="img" aria-label="{label}">', f'<rect width="{s.w}" height="{h}" rx="14" fill="{s.m["page"]}"/>']
        (OUT / f"{name}.svg").write_text("\n".join(o + s.o + ["</svg>\n"]), encoding="utf8", newline="\n")


def board(name, head, stats, write, read, foot, label):
    """One model's comparison: stacked for the page (as wide as GitHub shows it), and side by side to open or share."""
    for mode in BOARD:
        b, x, w = Board(880, mode), 20, 840
        b.head(x + 4, *head)
        cw = (w - 28) / 3
        for i, (a, v, n) in enumerate(stats): b.stat(x + i * (cw + 14), 100, cw, 102, a, v, n, False)
        y = 218 + b.panel(x, 218, w, *write, names=134, room=84, last=True)
        y += 16 + b.panel(x, y + 16, w, *read, names=134, room=84)
        b.foot(x + 4, y + 26, 0, True, foot)
        b.save(f"{name}-{mode}", y + 62, label)

        b, x, lw, rw = Board(1680, mode), 40, 900, 684
        b.head(x, *head)
        left = b.panel(x, 104, lw, *write, names=150, room=96, last=True)
        rx = x + lw + 16
        step = (left - Board(1680, mode).panel(rx, 0, rw, *read, names=100, room=84)) // 3  # so that both columns end together
        for i, (a, v, n) in enumerate(stats): b.stat(rx, 104 + i * step, rw, step - 14, a, v, n, True)
        end = 104 + left
        b.panel(rx, 104 + 3 * step, rw, *read, names=100, room=84)
        b.foot(x, end + 34, x + lw + 16 + rw, False, foot)
        b.save(f"{name}-wide-{mode}", end + 56, label)


def overview(models, label):
    """All models on one scale: how many times as fast as the other engine."""
    rows = [(first[0], *(speeds[i][1] for _, speeds in models)) for i, first in enumerate(models[0][1])]
    for mode in BOARD:
        b = Board(880, mode)
        b.head(24, "How many times as fast?", "Pyroclast against a llama.cpp-based engine · same PC, same model file · 1x = same speed")
        h = b.ratios(20, 100, 840, [name for name, _ in models], rows, 6)
        b.save(f"overview-{mode}", 100 + h + 20, label)


def progress(old, new, cells):
    """The newest version against the one before it: `cells[version][model]` = writing speeds, average, first token; reading speeds."""
    pair = lambda m, d: (cells[new][m][1][d], cells[old][m][1][d])
    depths = sorted(cells[new]["nemochonk"][1])
    read = [(f"{NAMES[m]} \u00b7 {d // 1000}K", *map(round, pair(m, d))) for m in NAMES for d in depths]
    write = [(NAMES[m], cells[new][m][0][1], cells[old][m][0][1]) for m in NAMES]
    gain = lambda m: statistics.mean(a / b for a, b in (pair(m, d) for d in depths))
    first = lambda m: (cells[new][m][0][2], cells[old][m][0][2])
    label = f"Pyroclast {number(new)} against {number(old)}. Reading, average of four prompt lengths: " + ", ".join(f"{NAMES[m]} {change(gain(m), 1)}" for m in NAMES) + ". Writing: " + ", ".join(f"{n} {change(a, b)}" for n, a, b in write) + "."
    top = lambda rows, step: int(-(-max(max(r[1:]) for r in rows) * 1.02 // step) * step)
    for mode in BOARD:
        b, x, w = Board(880, mode), 20, 840
        b.head(x + 4, f"What version {number(new)} improved", f"Pyroclast {number(new)} vs {number(old)} \u00b7 same RX 7900 XTX, same model files \u00b7 results from BetterBench")
        cw = (w - 28) / 3
        for i, m in enumerate(NAMES): b.stat(x + i * (cw + 14), 100, cw, 102, f"{NAMES[m]}: reading", change(gain(m), 1), "First token after {:.0f} ms, before {:.0f} ms".format(*first(m)), False)
        names = [f"Version {number(new)}", f"Version {number(old)}"]
        y = 218 + b.panel(x, 218, w, "Reading", "Prompt tokens per second, by length of the prompt \u00b7 median of 8 prompts \u00b7 higher is better", names, read, top(read, 1000), 1000, 158, 84, versions=len(depths))
        y += 16 + b.panel(x, y + 16, w, "Writing", "Tokens per second \u00b7 weighted average of 8 tasks, 5 passes each \u00b7 higher is better", names, write, top(write, 50), 50, 158, 84, versions=len(write))
        b.foot(x + 4, y + 26, 0, True, "One quick run per version. The texts written differ from run to run, so a few percent in writing mean nothing.")
        b.save(f"versions-{mode}", y + 62, label)
    return label


def version_tables(cells):
    """For README.md: every version, newest first, with its change against the one before."""
    o = []
    for m, name in NAMES.items():
        o += [f"**{name}**", "", "| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for i, v in reversed(list(enumerate(VERSIONS))):
            if m not in cells[v]: continue
            now = [cells[v][m][0][1], *(cells[v][m][1][d] for d in sorted(cells[v][m][1]))]
            old = cells[VERSIONS[i - 1]].get(m) if i else None
            was = [old[0][1], *(old[1][d] for d in sorted(old[1]))] if old else [None] * len(now)
            shown = [(f"{a:.1f}" if j == 0 else f"{a:,.0f}") + (f" ({change(a, b)})" if b else "") for j, (a, b) in enumerate(zip(now, was))]
            o.append(f"| {'**' + number(v) + '**' if v == NEW else number(v)} | " + " | ".join(shown) + f" | {cells[v][m][0][2]:.0f} ms |")
        o.append("")
    return "\n".join(o)


def hero(models):
    """Name, both models' numbers and the idea: a field of experts, some of them glowing on the graphics card (an illustration, not data)."""
    W, H, rnd = 880, 242 + 86 * len(models), random.Random(7)
    told = "; ".join(f"{name}: " + ", ".join(f"{a} {b}" for a, b in stats) for name, _, stats in models)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. {told}">',
         f'<rect width="{W}" height="{H}" rx="14" fill="#17110e"/>']
    paths = {c: [] for c in ("#2e231d", "#8a3b16", "#d9581c", "#ffa04d")}
    for c in range(64):
        for r in range(14):  # hotter towards the lower right
            heat = (c / 63) * 0.75 + (r / 13) * 0.25 + rnd.gauss(0, 0.16)
            k = "#ffa04d" if heat > 0.93 else "#d9581c" if heat > 0.76 else "#8a3b16" if heat > 0.62 else "#2e231d"
            paths[k].append(f"M{370 + c * 7.6:.1f} {28 + r * 11.5:.1f}h4v4h-4z")
    o += [f'<path fill="{k}" d="{"".join(v)}"/>' for k, v in paths.items()]
    o += ['<text x="36" y="92" font-size="62" font-weight="700" fill="#fff4ec" letter-spacing="-1.5">Pyroclast</text>',
          '<text x="39" y="130" font-size="20" fill="#e2cdbf">Large AI models</text>', '<text x="39" y="157" font-size="20" fill="#e2cdbf">on one Radeon graphics card</text>']
    for r, (name, note, stats) in enumerate(models):
        y = 212 + r * 86
        o += [f'<line x1="36" x2="{W - 36}" y1="{y}" y2="{y}" stroke="#4a382e"/>',
              f'<text x="37" y="{y + 41}" font-size="22" font-weight="600" fill="#ffb87a">{name}</text>', f'<text x="37" y="{y + 65}" font-size="14" fill="#c9b3a5">{note}</text>']
        for i, (a, b) in enumerate(stats):
            o += [f'<text x="{306 + i * 196}" y="{y + 41}" font-size="28" font-weight="600" fill="#ffffff">{a}</text>', f'<text x="{307 + i * 196}" y="{y + 65}" font-size="14" fill="#c9b3a5">{b}</text>']
    o.append(f'<text x="37" y="{H - 18}" font-size="12" fill="#a08c80">Version {number(NEW)} \u00b7 measured with BetterBench on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D</text>')
    (OUT / "hero.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")

def flow():
    """How one answer comes about."""
    W, H = 880, 300
    for mode, m in MODES.items():
        fill, (hot, cool, _) = {"light": "#f5f5f5", "dark": "#262626"}[mode], m["c"]
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Your text and pictures are read in blocks. For every layer the graphics card and the processor work at the same time. The result is the next tokens, which go into the answer; a draft head guesses what follows, and the guesses are checked in the next pass.">',
             f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8z" fill="{m["soft"]}"/></marker></defs>', f'<rect width="{W}" height="{H}" rx="10" fill="{m["bg"]}"/>']
        def text(x, y, s, size=14, colour=m["ink"], weight=400): o.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{colour}" text-anchor="middle">{s}</text>')
        def box(x, y, w, h, head, *rest, edge=m["line"]):
            o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{edge}" stroke-width="1.5"/>')
            top = y + h / 2 + 5 - 9 * len(rest)
            text(x + w / 2, top, head, 15, weight=600)
            for i, r in enumerate(rest): text(x + w / 2, top + 19 * (i + 1), r, 13, m["soft"])
        def arrow(path): o.append(f'<path d="{path}" fill="none" stroke="{m["soft"]}" stroke-width="1.5" marker-end="url(#a)"/>')
        box(20, 76, 120, 74, "Your chat", "text, pictures")
        box(172, 76, 134, 74, "Read", "in blocks of up to", "16,384 tokens")
        o.append(f'<rect x="338" y="18" width="244" height="190" rx="10" fill="none" stroke="{m["line"]}" stroke-width="1.5"/>')
        text(460, 42, "For every layer, at the same time", 13, m["soft"])
        box(354, 54, 212, 64, "Graphics card", "attention, popular experts", edge=hot)
        box(354, 130, 212, 64, "Processor", "the other experts, from RAM", edge=cool)
        box(614, 76, 110, 74, "Next", "tokens")
        box(756, 76, 104, 74, "Answer")
        box(580, 232, 178, 52, "Draft head", "guesses what follows")
        for p in ("M140 113H170", "M306 113H336", "M582 113H612", "M724 113H754", "M669 150V230", "M580 258H460V210"): arrow(p)
        text(508, 251, "checked in", 13, m["soft"]); text(508, 276, "the next pass", 13, m["soft"])
        (OUT / f"flow-{mode}.svg").write_text("\n".join(o + ["</svg>\n"]), encoding="utf8", newline="\n")


OUT.mkdir(exist_ok=True)
flow()
median = statistics.median


def writing(files):
    """Median speed per task, the weighted average and the weighted time to the first token."""
    ds = [json.load(open(f, encoding="utf8")) for f in files]
    med = lambda key: {k: median(r[key] for d in ds for r in d["single_stream"][k] if r["ok"]) for k in TASKS}
    mean = lambda m: sum(m[k] * w for k, w in ds[0]["config"]["weights"].items()) / sum(ds[0]["config"]["weights"].values())
    speed = med("decode_tps")
    return speed, mean(speed), mean(med("ttft_ms"))


def reading(files):
    ds = [json.load(open(f, encoding="utf8")) for f in files]
    return {p["target_depth"]: median(x for d in ds for q in d["prefill"] if q["target_depth"] == p["target_depth"] for x in q["pp_tps"]) for p in ds[0]["prefill"]}


rate = lambda r: r[1] / max(r[2:])


def compare(title, W, R):
    """Rows for the charts of one model, Pyroclast first; prints them as tables."""
    rows = sorted(((n, *(w[0][k] for w in W)) for k, n in TASKS.items()), key=lambda r: -r[1])
    total = ("Weighted average", *(w[1] for w in W))
    depths = [(f"{d // 1000}K tokens", *(round(r[d]) for r in R)) for d in sorted(R[0])]
    print(f"\n{title}")
    for r in rows: print(f"| {r[0]} | " + " | ".join(f"{v:.1f}" for v in r[1:]) + f" | {rate(r):.2f}x |")
    print("| **Weighted average** | " + " | ".join(f"**{v:.1f}**" for v in total[1:]) + f" | **{rate(total):.2f}x** |\nfirst token (ms): " + ", ".join(f"{w[2]:.0f}" for w in W))
    for r in depths: print(f"| {r[0]} | " + " | ".join(f"{v:,}" for v in r[1:]) + f" | {rate(r):.2f}x |")
    best = max(R[0], key=R[0].get)
    peak = f"{R[0][best]:,.0f} tok/s"
    speedups = [("Writing", rate(total))] + [(f"Reading {n.split()[0]}", rate(r)) for r in depths for n in (r[0],)]
    span = lambda rs: f"{min(map(rate, rs)):.2f}x to {max(map(rate, rs)):.2f}x"
    stats = lambda rivals: [("Writing speed, weighted average", f"{total[1]:.1f} tok/s", rivals),
                            ("Writing speedup", f"{rate(total):.2f}x", f"{span(rows)} across the 8 tasks"),
                            ("Reading speedup", span(depths), f"Peak {peak} at {best // 1000}K tokens")]
    top = [(f"{total[1]:.0f} tok/s", "writing"), (peak, f"reading, {best // 1000}K prompt"), (f"{W[0][2]:.0f} ms", "to the first token")]
    return rows + [total], depths, stats, speedups, top


# every version's own runs
cells = {v: {m: (writing([v / f"{m}-writing.json"]), reading([v / f"{m}-reading.json"])) for m in NAMES if (v / f"{m}-reading.json").exists()} for v in VERSIONS}

# NemoChonk against two setups of Avalon-TP
rows, depths, stats, n_speed, n_top = compare("NemoChonk", [cells[NEW]["nemochonk"][0], *(writing([RUNS / f"avalon-tp-{s}-writing.json"]) for s in ("dflash2", "mtp"))],
                                              [cells[NEW]["nemochonk"][1], *(reading([RUNS / f"avalon-tp-{s}-reading.json"]) for s in ("dflash2-ub16384", "dflash2"))])
stats = stats(f"Avalon-TP: {rows[-1][2]:.1f} and {rows[-1][3]:.1f} tok/s")
board("nemochonk", ("NemoChonk Nano 95B: Pyroclast vs Avalon-TP", "MXFP4 · one RX 7900 XTX · results from BetterBench"), stats,
      ("Writing", "Tokens per second · median of 5 passes · temperature 0.7 · higher is better", ["Pyroclast", "Avalon-TP · DFlash2 drafts", "Avalon-TP · MTP drafts"], rows, 250, 50),
      ("Reading", "Prompt tokens per second · median of 8 prompts · nothing reused · higher is better", ["Pyroclast", "Avalon-TP · 16,384-token blocks", "Avalon-TP · 4,096-token blocks"], depths, 5000, 1000),
      "Speedup = Pyroclast divided by the faster of the two Avalon-TP setups in that row.",
      f"NemoChonk Nano 95B, Pyroclast against Avalon-TP: {stats[0][1]} writing, {stats[1][1]} as fast; reading {stats[2][1]} as fast. All numbers are in the tables of the README.")

# Qwen4 against Avalon, with both files
def qwen(name, bits, quant, top):
    mine = cells[NEW][f"qwen4-{bits}bit"]
    rows, depths, stats, speed, best = compare(f"Qwen4 {bits}-bit", [mine[0], writing([QWEN / f"avalon-{bits}bit-writing.json"])], [mine[1], reading([QWEN / f"avalon-{bits}bit-reading.json"])])
    stats = stats(f"Avalon: {rows[-1][2]:.1f} tok/s")
    board(name, (f"Qwen4 35B-A3B, {bits}-bit: Pyroclast vs Avalon", f"{quant} · one RX 7900 XTX · results from BetterBench"), stats,
          ("Writing", "Tokens per second · median of 5 passes · temperature 0.7 · higher is better", ["Pyroclast", "Avalon"], rows, top, 50),
          ("Reading", "Prompt tokens per second · median of 8 prompts · nothing reused · higher is better", ["Pyroclast", "Avalon"], depths, 7000, 1000),
          "Speedup = Pyroclast divided by Avalon. Below 1x, Avalon is faster.",
          f"Qwen4 35B-A3B {bits}-bit, Pyroclast against Avalon: {stats[0][1]} writing, {stats[1][1]} as fast; reading {stats[2][1]} as fast. All numbers are in the tables of the README.")
    return speed, best


q4_speed, q4_top = qwen("qwen4-4bit", 4, "UD-Q4_K_XL", 350)
q8_speed, q8_top = qwen("qwen4", 8, "UD-Q8_K_XL", 250)

overview([("NemoChonk Nano 95B against Avalon-TP", n_speed), ("Qwen4 35B-A3B, 4-bit, against Avalon", q4_speed), ("Qwen4 35B-A3B, 8-bit, against Avalon", q8_speed)],
         "How many times as fast Pyroclast is. " + ". ".join(f"{m}: " + ", ".join(f"{a} {v:.2f}x" for a, v in s) for m, s in (("NemoChonk against Avalon-TP", n_speed), ("Qwen4 4-bit against Avalon", q4_speed), ("Qwen4 8-bit against Avalon", q8_speed))) + ".")
hero([("NemoChonk Nano 95B", "95 billion parameters, 4-bit, 53 GB", n_top), ("Qwen4 35B-A3B", "35 billion parameters, 4-bit, 36 GB", q4_top)])

if len(VERSIONS) > 1:
    print("\n" + progress(VERSIONS[-2], NEW, cells))
    page = (ROOT / "README.md").read_text(encoding="utf8")
    a, z = "<!-- versions: filled in by tools/readme_art.py -->\n", "<!-- end of versions -->"
    if a in page:
        page = page[:page.index(a) + len(a)] + "\n" + version_tables(cells) + "\n" + page[page.index(z):]
        (ROOT / "README.md").write_text(page, encoding="utf8", newline="\n")
