"""Draws the charts of README.md and docs/ from the saved BetterBench runs and fills in the tables between the "filled in by" marks:
python tools/readme_art.py. Pyroclast's numbers are those of the newest version in docs/bench-results/vX.Y.Z that was measured with the model (tools/version_bench.py).
A new model is one more entry in MODELS, a page in docs/benchmarks and a row in the tables of README.md and docs/MODELS.md."""
import json, random, re, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs/bench-results"
VERSIONS = sorted((d for d in RESULTS.iterdir() if re.fullmatch(r"v\d+\.\d+\.\d+", d.name)), key=lambda d: [int(x) for x in d.name[1:].split(".")])
QWEN, QWEN3, MUSE, NEXT, MUSE3 = (RESULTS / d for d in ("2026-12-21-betterbench-qwen4-4bit-8bit", "2026-12-22-qwen4-3bit", "2026-12-22-betterbench-muse", "2026-12-24-flash-next-avalon", "2026-12-25-muse-3bit-avalon"))
VALINOR = RESULTS / "2026-12-25-nemochonk-valinor"
# name: as short as possible; image and page: docs/img/IMAGE-*.svg, docs/benchmarks/PAGE.md; writing, reading: the other engine's setups, name and saved
# run; banner: what the banner says, or None; first: Pyroclast's runs until a version has its own
MODELS = {
    "nemochonk": dict(name="NemoChonk 95B", title="NemoChonk Nano 95B", quant="MXFP4", image="nemochonk", page="nemochonk", rival="Valinor", banner="NemoChonk Nano 95B",
                      writing=[("DFlash2 drafts", VALINOR / "nemochonk-dflash2-writing.json"), ("MTP drafts", VALINOR / "nemochonk-mtp-writing.json")],
                      reading=[("DFlash2 drafts", VALINOR / "nemochonk-dflash2-reading.json"), ("MTP drafts", VALINOR / "nemochonk-mtp-reading.json")]),
    "qwen4-4bit": dict(name="Qwen4 4-bit", title="Qwen4 35B-A3B, 4-bit", quant="UD-Q4_K_XL", image="qwen4-4bit", page="qwen4", rival="Avalon", banner="Qwen4 35B-A3B",
                       writing=[("", QWEN / "avalon-4bit-writing.json")], reading=[("", QWEN / "avalon-4bit-reading.json")]),
    "qwen4-8bit": dict(name="Qwen4 8-bit", title="Qwen4 35B-A3B, 8-bit", quant="UD-Q8_K_XL", image="qwen4", page="qwen4", rival="Avalon", banner=None,
                       writing=[("", QWEN / "avalon-8bit-writing.json")], reading=[("", QWEN / "avalon-8bit-reading.json")]),
    "qwen4-3bit": dict(name="Qwen4 3-bit", title="Qwen4 35B-A3B, 3-bit", quant="UD-Q3_K_XL", image="qwen4-3bit", page="qwen4", rival="Avalon", banner=None,
                       writing=[("", QWEN3 / "avalon-writing.json")], reading=[("", QWEN3 / "avalon-reading.json")], first=QWEN3 / "pyroclast"),
    "muse": dict(name="Muse Glimmer 4-bit", title="Muse Glimmer 1.5 30B, 4-bit", quant="Q4_K_M", image="muse", page="muse", rival="Avalon", banner="Muse Glimmer 1.5 30B",
                 writing=[("", MUSE / "avalon-writing.json")], reading=[("", MUSE / "avalon-reading.json")], first=MUSE / "pyroclast"),
    "muse-3bit": dict(name="Muse Glimmer 3-bit", title="Muse Glimmer 1.5 30B, 3-bit", quant="GSQ-RCO IQ3_XXS", image="muse-3bit", page="muse", rival="Avalon", banner=None,
                      writing=[("", MUSE3 / "avalon-writing.json")], reading=[("", MUSE3 / "avalon-reading.json")]),
    "flash-next": dict(name="Qwen3.8-Flash-Next", title="Qwen3.8-Flash-Next, 4-bit", quant="UD-Q4_K_XL", image="flash-next", page="flash-next", rival="Avalon", banner="Qwen3.8-Flash-Next",
                       writing=[("not pinned", NEXT / "avalon-nopin-writing.json"), ("defaults", NEXT / "avalon-writing.json")], reading=[("not pinned", NEXT / "avalon-nopin-reading.json"), ("defaults", NEXT / "avalon-reading.json")]),
}
# models that were not compared with another engine: only in the tables of the versions page
ALSO = {"qwen4-unbound": "Qwen4 35B-A3B Unbound", "muse-int4": "Muse Glimmer 30B, INT4"}
# models without a comparison with another engine on this PC: a page of their own, and a row in the charts without a speedup
SOLO = {"deepseek": dict(name="DeepSeek V4.1 Flash", title="DeepSeek V4.1 Flash, 2-bit", page="deepseek", banner="DeepSeek V4.1 Flash", why="Avalon cannot run it")}
NEW = max((v for v in VERSIONS if (v / "nemochonk-reading.json").exists()), key=VERSIONS.index)  # the newest that ran with the older models; one that only adds models has no such runs
number = lambda d: d.name[1:]
CODING = RESULTS / "2026-12-23-copies"  # MODEL-VERSION.json: six requests of a coding tool (coding.py), for versions that change how fast code is written
AGAINST = {"0.5.5": "0.5.3", "0.5.12": "0.5.5"}  # the version the newest one is compared with, if not the measured one before it
STANDS_IN = {"0.5.3": "0.5.2"}  # versions without a BetterBench run, and the version as fast as them whose run is shown instead; chart and tables say so
OUT = ROOT / "docs/img"
FONT = "font-family=\"'Segoe UI',system-ui,-apple-system,'Helvetica Neue',Arial,sans-serif\""
TASKS = {"json": "JSON", "file_edit": "File edit", "math": "Math", "code": "Code", "summarization": "Summary", "prose": "Prose", "reasoning": "Reasoning", "chat": "Chat"}
MODES = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", line="#e3e3e3", c=("#f47230", "#257de0", "#00b894")),
         "dark": dict(bg="#191919", ink="#efefef", soft="#9c9c9c", line="#383838", c=("#e76624", "#338ced", "#00a888"))}


# Pyroclast is a gradient from red to amber, the other engine blue, its second setup or a third engine green; `old`: an older version of Pyroclast
BOARD = {"light": dict(page="#f3f3f3", card="#ffffff", ink="#191919", soft="#666666", line="#dedede", c=("url(#fire)", "#257de0", "#00a583"), fire=("#dd3f12", "#f9a03c"), old="#8a8a8a"),
         "dark": dict(page="#0a0a0a", card="#191919", ink="#f2f2f2", soft="#9c9c9c", line="#2e2e2e", c=("url(#fire)", "#338ced", "#00a888"), fire=("#d8420f", "#f99a3a"), old="#858585")}


def change(new, old):
    """In whole percent, with a real minus sign."""
    c = round((new / old - 1) * 100)
    return f"+{c}%" if c > 0 else f"\u2212{-c}%" if c < 0 else "0%"


def top(rows, step):
    """Where the axis ends: at the first line beyond the longest bar."""
    return int(-(-max(max(r[1:]) for r in rows) * 1.005 // step) * step)


ROW = 56  # of the chart with one row per model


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
        # the names beside the first bars repeat the legend: only if all of them end before the last column
        shows = lambda v: f"{v:,.1f}" if top < 1000 else f"{v:,}"
        beside = lambda v: x0 + v * scale + 16 + len(shows(v)) * 7.2
        named = all(beside(v) + len(series[i]) * 6.4 < right - 62 for i, v in enumerate(rows[0][1:]))
        for r, (name, *vals) in enumerate(rows):
            summary = last and r == len(rows) - 1
            if summary or (versions and r and r % versions == 0): s.o.append(f'<path d="M{x + 24} {ys[r] - 15.5}H{right}" stroke="{s.m["soft"]}" stroke-opacity=".5"/>')
            mid = ys[r] + (n * bar + (n - 1) * gap) / 2 + 4.5
            s.text(x + 24, mid, name, 14, weight=600 if summary else 400)
            s.text(right, mid + 1, change(vals[0], vals[1]) if versions else f"{vals[0] / max(vals[1:]):.2f}x", 17, weight=600, end=True)
            for i, v in enumerate(vals):
                yb, l = ys[r] + i * (bar + gap), v * scale
                s.o.append(f'<path d="M{x0:.1f} {yb}h{l - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}a4 4 0 0 1 -4 4h-{l - 4:.1f}z" fill="{colours[i]}"/>')
                s.text(x0 + l + 8, yb + 11.5, shows(v), 13, i > 0, 400 if i else 600, halo=True)
                if r == 0 and named: s.text(beside(v), yb + 11.5, series[i], 12, True, halo=True)
        return bottom + 38 - y

    def pairs(s, x, y, w, title, note, rows, top):
        """One row per model: Pyroclast's bar, the other engine's bar, how many times as fast."""
        s.text(x, y, title, 17, weight=600)
        s.text(x, y + 20, note, 12.5, True)
        scale, y0 = (w - 108) / top, y + 42
        s.o.append(f'<path d="M{x + .5} {y0 - 4}V{y0 + len(rows) * ROW - 18}" stroke="{s.m["line"]}"/>')
        for r, vals in enumerate(rows):
            for i, v in enumerate(vals):
                yb, l = y0 + r * ROW + (i * 17 if len(vals) > 1 else 8), v * scale
                s.o.append(f'<path d="M{x:.1f} {yb}h{l - 4:.1f}a4 4 0 0 1 4 4v7a4 4 0 0 1 -4 4h-{l - 4:.1f}z" fill="{s.m["c"][i]}"/>')
                s.text(x + l + 7, yb + 12, f"{v:,.0f}", 13, i > 0, 400 if i else 600)
            if len(vals) > 1: s.text(x + w, y0 + r * ROW + 22, f"{vals[0] / vals[1]:.2f}x", 18, weight=600, end=True)

    def foot(s, x, y, right, split, note):
        s.text(x, y, note, 12.5, True)
        s.text(right if not split else x, y if not split else y + 19, "github.com/AlienTekOrigin/Pyroclast", 12.5, True, end=not split)

    def save(s, name, h, label):
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {h}" {FONT} role="img" aria-label="{label}">', f'<rect width="{s.w}" height="{h}" rx="14" fill="{s.m["page"]}"/>',
             '<defs><linearGradient id="fire">' + "".join(f'<stop offset="{i}" stop-color="{c}"/>' for i, c in enumerate(s.m["fire"])) + "</linearGradient></defs>"]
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


def overview(done):
    """Every model in one row, against the fastest setup of the other engine."""
    H = 156 + len(done) * ROW
    label = "Pyroclast against another engine. " + " ".join(f"{MODELS[m]['title']} against {MODELS[m]['rival']}: writes {d['write'][0]:.0f} instead of {d['write'][1]:.0f} tokens per second, reads {d['read'][0]:,.0f} instead of {d['read'][1]:,.0f}." for m, d in done.items() if m in MODELS) + "".join(f" {SOLO[m]['title']}, not compared: writes {d['write'][0]:.0f} tokens per second, reads {d['read'][0]:,.0f}." for m, d in done.items() if m in SOLO)
    for mode in BOARD:
        b = Board(880, mode)
        b.box(0, 0, 880, H)
        lx = 24
        for i, which in enumerate(("Pyroclast", "The other engine, named under each model")):
            b.o.append(f'<rect x="{lx}" y="22" width="12" height="12" rx="3" fill="{b.m["c"][i]}"/>')
            b.text(lx + 18, 32.5, which, 13, True)
            lx += 42 + len(which) * 6.6
        for r, m in enumerate(done):
            y = 118 + r * ROW
            if r: b.o.append(f'<path d="M24 {y - 11.5}H856" stroke="{b.m["line"]}"/>')
            b.text(24, y + 13, (MODELS | SOLO)[m]["name"], 15, weight=600)
            b.text(24, y + 32, "against " + MODELS[m]["rival"] if m in MODELS else SOLO[m]["why"], 12.5, True)
        for x, w, title, note, key in ((186, 316, "Writing", "tokens per second, average of 8 tasks", "write"), (540, 316, "Reading", "tokens per second, average of 2K to 32K prompts", "read")):
            b.pairs(x, 76, w, title, note, [d[key] for d in done.values()], max(max(d[key]) for d in done.values()))
        b.text(24, H - 18, "Same PC and same model file for both engines \u00b7 Radeon RX 7900 XTX \u00b7 measured with BetterBench \u00b7 longer is better", 12.5, True)
        b.save(f"models-{mode}", H, label)


def coding(new):
    """The version before that was measured too, and per model the speed of all six coding answers together: new, old. Nothing if `new` was not measured."""
    def speed(f):
        a = json.loads(f.read_text(encoding="utf8"))
        return sum(r["usage"]["completion_tokens"] for r in a) / sum(r["usage"]["completion_tokens"] / r["timings"]["predicted_per_second"] for r in a)
    names = {m: d["name"] for m, d in MODELS.items()} | {m: n.replace(" 30B,", "") for m, n in ALSO.items()}
    old = AGAINST.get(number(new)) or max((f.stem.split("-")[-1] for f in CODING.glob("*-*.json") if f.stem.split("-")[-1] != number(new)), key=lambda v: [int(x) for x in v.split(".")], default=None)
    files = {m: [CODING / f"{m}-{v}.json" for v in (number(new), old)] for m in names}
    return old, [(names[m], *map(speed, f)) for m, f in files.items() if all(x.exists() for x in f)]


def rival(new):
    """The version `new` is compared with, and the folder with the BetterBench run that is shown for it."""
    old = AGAINST.get(number(new)) or number(VERSIONS[VERSIONS.index(new) - 1])
    return old, RESULTS / f"v{STANDS_IN.get(old, old)}"


def progress(new, cells):
    """The newest version against an older one: `cells[version][model]` = writing speeds, average, first token; reading speeds."""
    told, old = rival(new)
    lent = told != number(old)
    pair = lambda m, d: (cells[new][m][1][d], cells[old][m][1][d])
    NAMES = {m: d["name"] for m, d in MODELS.items() if m in cells[new] and m in cells[old]}
    depths = sorted(cells[new]["nemochonk"][1])
    read = [(f"{NAMES[m]} \u00b7 {d // 1000}K", *map(round, pair(m, d))) for m in NAMES for d in depths]
    write = [(NAMES[m], cells[new][m][0][1], cells[old][m][0][1]) for m in NAMES]
    gain = lambda m: statistics.mean(pair(m, d)[0] for d in depths) / statistics.mean(pair(m, d)[1] for d in depths)
    first = lambda m: (cells[new][m][0][2], cells[old][m][0][2])
    before, code = coding(new)
    label = f"Pyroclast {number(new)} against {told}. " + (f"Coding answers, against {before}: " + ", ".join(f"{n} {change(a, b)}" for n, a, b in code) + ". " if code else "") + (f"Reading and writing in BetterBench, against the run of {number(old)}, which is as fast as {told}. " if lent else "") + "Reading, average of four prompt lengths: " + ", ".join(f"{NAMES[m]} {change(gain(m), 1)}" for m in NAMES) + ". Writing: " + ", ".join(f"{n} {change(a, b)}" for n, a, b in write) + "."
    for mode in BOARD:
        b, x, w = Board(880, mode), 20, 840
        against = f"{before} when writing code, vs {told} otherwise" if code and before != told else told
        b.head(x + 4, f"How fast is version {number(new)}?", f"Pyroclast {number(new)} vs {against} \u00b7 same RX 7900 XTX, same model files" + ("" if code else " \u00b7 results from BetterBench"))
        cw, down = (w - 28) / 3, 0 if code else 116 * ((len(NAMES) - 1) // 3)
        if code:
            cw = (w - 14 * (len(code) - 1)) / len(code)
            for i, (n, a, c) in enumerate(code): b.stat(x + i * (cw + 14), 100, cw, 102, f"{n}: code", change(a, c), f"{a:.0f} tokens/s, before {c:.0f}", False)
            down = 16 + b.panel(x, 218, w, "Writing code", "Tokens per second \u00b7 six requests of a coding tool that shows files with line numbers \u00b7 one run each \u00b7 higher is better",
                                [f"Version {number(new)}", f"Version {before}"], code, top(code, 50), 50, 158, 84, versions=len(code))
        elif len(NAMES) == 1:
            m, (_, a, c) = next(iter(NAMES)), write[0]
            for i, s in enumerate((("Writing", change(a, c), f"{a:.1f} tokens/s, before {c:.1f}"), ("Reading, average of 2K to 32K", change(gain(m), 1), "{:,.0f} tokens/s, before {:,.0f}".format(*(statistics.mean(pair(m, d)[k] for d in depths) for k in (0, 1)))),
                                   ("First token", f"{first(m)[0]:.0f} ms", f"before {first(m)[1]:.0f} ms"))): b.stat(x + i * (cw + 14), 100, cw, 102, *s, False)
        else:
            for i, m in enumerate(NAMES): b.stat(x + i % 3 * (cw + 14), 100 + i // 3 * 116, cw, 102, f"{NAMES[m]}: reading", change(gain(m), 1), "First token after {:.0f} ms, before {:.0f} ms".format(*first(m)), False)
        names = [f"Version {number(new)}", f"Version {told}" + (f" (run of {number(old)})" if lent else "")]
        y = 218 + down + b.panel(x, 218 + down, w, "Reading", "Prompt tokens per second, by length of the prompt \u00b7 BetterBench, median of 8 prompts \u00b7 higher is better", names, read, top(read, 1000), 1000, 158, 84, versions=len(depths))
        y += 16 + b.panel(x, y + 16, w, "Writing", "Tokens per second \u00b7 BetterBench, weighted average of 8 tasks, 5 passes each \u00b7 higher is better", names, write, top(write, 50), 50, 158, 84, versions=len(write))
        if lent: b.text(x + 4, y + 26, f"BetterBench was not run with {told}. The run of {number(old)}, which is as fast, is shown for it.", 12.5, True)
        b.foot(x + 4, y + (45 if lent else 26), 0, True, "One quick run per version. The texts written differ from run to run, so a few percent mean nothing.")
        b.save(f"versions-{mode}", y + (81 if lent else 62), label)
    return label


def version_tables(cells):
    """The newest version against the one it is compared with, then every version, newest first, with its change against the one before."""
    o = []
    if number(NEW) in AGAINST:
        (told, old), code = rival(NEW), {n: v for n, *v in coding(NEW)[1]}
        step = lambda a, b, f: f"{b:{f}} \u2192 {a:{f}} ({change(a, b)})"
        o += [f"**{number(NEW)} against {told}**", "", "| Model |" + " Six coding tasks |" * bool(code) + " Writes | Reads, average of 2K to 32K | First token |", "| --- |" + " ---: |" * (4 if code else 3)]
        for m, name in [(m, d["name"]) for m, d in MODELS.items()] + list(ALSO.items()):
            if m not in cells[NEW] or m not in cells[old]: continue
            (_, w, f), r = cells[NEW][m]
            (_, w0, f0), r0 = cells[old][m]
            o.append(f"| {name} | " + (f"{step(*code[name], '.0f') if name in code else 'not measured'} | " if code else "") + f"{step(w, w0, '.1f')} | {step(statistics.mean(r.values()), statistics.mean(r0.values()), ',.0f')} | {f0:.0f} \u2192 {f:.0f} ms |")
        o += ["", f"BetterBench was not run with {told}: writing, reading and first token are those of {number(old)}, which is as fast." if told != number(old) else "", ""]
    for m, name in [(m, d["name"]) for m, d in (MODELS | SOLO).items()] + list(ALSO.items()):
        if not any(m in c for c in cells.values()): continue
        o += [f"**{name}**", "", "| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for i, v in reversed(list(enumerate(VERSIONS))):
            if m not in cells[v]: continue
            now = [cells[v][m][0][1], *(cells[v][m][1][d] for d in sorted(cells[v][m][1]))]
            old = next((cells[x][m] for x in reversed(VERSIONS[:i]) if m in cells[x]), None)
            was = [old[0][1], *(old[1][d] for d in sorted(old[1]))] if old else [None] * len(now)
            shown = [(f"{a:.1f}" if j == 0 else f"{a:,.0f}") + (f" ({change(a, b)})" if b else "") for j, (a, b) in enumerate(zip(now, was))]
            o.append(f"| {'**' + number(v) + '**' if v == max((x for x in VERSIONS if m in cells[x]), key=VERSIONS.index) else number(v)} | " + " | ".join(shown) + f" | {cells[v][m][0][2]:.0f} ms |")
        o.append("")
    return "\n".join(o)


def blocks(x, y, text, size, end=False):
    """A number in the page's block digits (DIGITS in src/ui/page/ui.js, 3 x 5) as the path of an SVG, and its width."""
    js = (ROOT / "src/ui/page/ui.js").read_text(encoding="utf8")
    digits = dict(re.findall(r'(\d): "([\u2588 ]{19})"', js[js.index("const DIGITS"):js.index("};", js.index("const DIGITS"))]))
    wide = lambda c: 2 if c == "," else 4
    if end: x -= (sum(map(wide, text)) - 1) * size
    d, s = "", size + .15  # a little overlap, or fine lines show between the blocks
    for c in text:
        if c == ",": d += f"M{x:.1f} {y + 4 * size:.1f}h{s}v{size * 1.7:.2f}h-{s}z"
        else: d += "".join(f"M{x + i % 4 * size:.1f} {y + (i >> 2) * size:.1f}h{s}v{s}h-{s}z" for i in range(19) if digits[c][i] == "\u2588")
        x += wide(c) * size
    return d


def hero(models):
    """The banner, made of the parts of the page in the browser: its logo with the passing light, the field of experts, a panel, its block digits. The field is an illustration, not data."""
    W, H, rnd = 880, 282 + 42 * len(models), random.Random(7)
    mono = "font-family=\"ui-monospace,'Cascadia Mono',Consolas,'DejaVu Sans Mono',Menlo,monospace\""
    page = (ROOT / "src/ui/page/index.html").read_text(encoding="utf8")
    thin, full = (re.search(rf'<path class="{c}"[^>]* d="([^"]+)"', page)[1] for c in ("thin", "full"))
    told = "; ".join(f"{name}: writes {w} and reads up to {r} tokens per second, first token after {t} ms" for name, w, r, t in models)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" {FONT} role="img" aria-label="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. {told}">',
         '<style>.light{transform:translateX(-160px);animation:pass 7s linear infinite}@keyframes pass{0%{transform:translateX(-160px)}22%,100%{transform:translateX(840px)}}@media (prefers-reduced-motion:reduce){.light{animation:none}}</style>',
         '<defs><linearGradient id="g" x1="0" x2="1" y1="0" y2=".5"><stop offset="0" stop-color="#fff0e0" stop-opacity="0"/><stop offset=".5" stop-color="#fff0e0"/><stop offset="1" stop-color="#fff0e0" stop-opacity="0"/></linearGradient>',
         f'<clipPath id="name"><path d="{full}"/></clipPath></defs>',
         f'<rect width="{W}" height="{H}" rx="10" fill="#17110e"/>']
    for c in range(24):
        for r in range(8):  # hotter towards the lower right, as on the page
            heat = (c / 23) * 0.75 + (r / 7) * 0.25 + rnd.gauss(0, 0.16)
            k = "#ffc98f" if heat > 1.02 else "#ffa04d" if heat > 0.88 else "#d9581c" if heat > 0.7 else "#8a3b16" if heat > 0.56 else "#2e231d"
            o.append(f'<circle cx="{550 + c * 13}" cy="{34 + r * 13}" r="3.2" fill="{k}"/>')
    o += [f'<g transform="translate(24 34) scale(.655)"><path d="{thin}" fill="none" stroke="#8a3b16" stroke-width="1.6"/><path d="{full}" fill="#d9581c"/><g clip-path="url(#name)"><rect class="light" width="150" height="100" fill="url(#g)"/></g></g>',
          '<text x="31" y="146" font-size="19" fill="#e2cdbf">Large AI models on one Radeon graphics card</text>']
    top = 178
    o += [f'<rect x="24.5" y="{top + .5}" width="{W - 49}" height="{H - top - 21}" rx="6" fill="none" stroke="#4a382e"/>',
          f'<rect x="36" y="{top - 9}" width="56" height="20" fill="#17110e"/><text x="43" y="{top + 5}" font-size="15" font-weight="600" fill="#ffb87a" {mono}>Speed</text>',
          f'<rect x="{W - 279}" y="{top - 9}" width="243" height="20" fill="#17110e"/><text x="{W - 43}" y="{top + 5}" font-size="13" fill="#a89488" text-anchor="end" {mono}>RX 7900 XTX \u00b7 Ryzen 9 9950X3D</text>']
    for x, head in ((500, "writes, tokens/s"), (690, "reads up to, tokens/s"), (838, "first token")): o.append(f'<text x="{x}" y="{top + 31}" font-size="13" fill="#a89488" text-anchor="end" {mono}>{head}</text>')
    for r, (name, w, read, t) in enumerate(models):
        y = top + 42 + r * 42
        o += [f'<path d="M42 {y + .5}H{W - 42}" stroke="#2e231d"/>', f'<text x="42" y="{y + 28}" font-size="19" fill="#fff4ec">{name}</text>',
              f'<path fill="#ffa04d" d="{blocks(500, y + 11, w, 4.2, True)}"/>', f'<path fill="#d9581c" d="{blocks(690, y + 11, read, 4.2, True)}"/>',
              f'<text x="838" y="{y + 28}" font-size="18" fill="#fff4ec" text-anchor="end" {mono}>{t} ms</text>']
    o.append(f'<path d="M42 {top + 42.5 + len(models) * 42}H{W - 42}" stroke="#2e231d"/><text x="42" y="{H - 34}" font-size="12.5" fill="#a89488">4-bit models, DeepSeek in 2 bits \u00b7 one chat, measured with BetterBench</text>')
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


QUALITY = RESULTS / "2026-12-22-quality/raw"
# name, what the row measures, saved scores, colour
SETUPS = [("Pyroclast", "writing", "pyro-write", 0), ("Pyroclast", "reading", "pyro-read", 0), ("Strata", "8-bit chat memory", "strata", 2), ("Strata", "16-bit chat memory", "strata16", 2),
          ("Avalon", "writing, 8/4-bit chat memory", "avalon-write", 1), ("Avalon", "reading, 8/4-bit chat memory", "avalon-read", 1),
          ("Avalon", "writing, 16-bit chat memory", "avalon16-write", 1), ("Avalon", "reading, 16-bit chat memory", "avalon16-read", 1)]


def quality():
    """docs/QUALITY.md: distance of every engine from a float32 calculation, from the saved scores of single tokens."""
    load = lambda q, n: json.load(open(QUALITY / f"score-{q}-{n}.json", encoding="utf8"))
    err = lambda v: statistics.stdev(v) / len(v) ** .5

    def score(q, name):
        a, b = load(q, name), load(q, "exact")
        kl, same, nll = ([x for t in a for x in a[t][k]] for k in ("kl", "same", "nll"))
        e = [x - y for x, y in zip(nll, (x for t in a for x in b[t]["nll"]))]
        return dict(kl=statistics.mean(kl), klerr=err(kl), same=sum(same), n=len(same), worse=statistics.mean(e), worseerr=err(e))
    floor, got = score("4bit", "exact-again"), {q: [(n, w, c, score(q, f)) for n, w, f, c in SETUPS] for q in ("4bit", "8bit")}
    top = max(s["kl"] for rows in got.values() for *_, s in rows)
    label = "Distance from a full-precision calculation, smaller is better. " + " ".join(f"{q[0]}-bit file: " + ", ".join(f"{n} {w} {s['kl']:.4f}" for n, w, _, s in rows) + "." for q, rows in got.items())
    part = 52 + len(SETUPS) * 26
    H = 116 + 2 * part + 34
    for mode in BOARD:
        b = Board(880, mode)
        b.box(0, 0, 880, H)
        b.text(24, 40, "Distance from a full-precision calculation", 21, weight=600)
        b.text(24, 62, "Mean KL divergence of the next-token probabilities \u00b7 1,500 positions \u00b7 smaller is better", 13, True)
        lx = 24
        for n, c in (("Pyroclast", 0), ("Strata", 2), ("Avalon", 1)):
            b.o.append(f'<rect x="{lx}" y="80" width="12" height="12" rx="3" fill="{b.m["c"][c]}"/>')
            b.text(lx + 18, 90.5, n, 13, True)
            lx += 46 + len(n) * 6.6
        x0, scale = 322, 460 / top
        for g, (q, rows) in enumerate(got.items()):
            y = 134 + g * part
            b.text(24, y, f"Qwen4 35B-A3B, {q[0]}-bit file", 15, weight=600)
            for r, (n, w, c, s) in enumerate(rows):
                yb, l = y + 16 + r * 26, s["kl"] * scale
                b.text(24, yb + 12, n, 13.5, weight=600 if n == "Pyroclast" else 400)
                b.text(100, yb + 12, w, 12.5, True)
                b.o.append(f'<path d="M{x0} {yb}h{l - 4:.1f}a4 4 0 0 1 4 4v7a4 4 0 0 1 -4 4h-{l - 4:.1f}z" fill="{b.m["c"][c]}"/>')
                b.text(x0 + l + 8, yb + 12, f"{s['kl']:.4f}", 13, weight=600 if n == "Pyroclast" else 400)
            if q == "4bit": b.o.append(f'<path d="M{x0 + floor["kl"] * scale:.1f} {y + 8}V{y + 16 + len(rows) * 26}" stroke="{b.m["ink"]}" stroke-dasharray="4 3"/>')
        b.text(24, H - 16, "Dashed line: the full-precision calculation against itself, with another block size.", 12.5, True)
        b.save(f"quality-{mode}", H, label)
    o, sign = [], lambda v: f"{v:+.4f}".replace("-", "\u2212")
    for q, rows in got.items():
        o += [f"**{q[0]}-bit file ({'UD-Q4_K_XL' if q == '4bit' else 'UD-Q8_K_XL'})**", "", "| Engine | | Distance | Same most likely token | Prediction of the real next token |", "| --- | --- | ---: | ---: | ---: |"]
        o += [f"| {n} | {w} | {s['kl']:.4f} \u00b1 {s['klerr']:.4f} | {s['same']:,} of {s['n']:,} ({s['same'] / s['n']:.1%}) | {sign(s['worse'])} \u00b1 {s['worseerr']:.4f} |" for n, w, _, s in rows]
        if q == "4bit": o.append(f"| *Full precision* | *another block size* | *{floor['kl']:.4f} \u00b1 {floor['klerr']:.4f}* | *{floor['same']:,} of {floor['n']:,} ({floor['same'] / floor['n']:.1%})* | *{sign(floor['worse'])} \u00b1 {floor['worseerr']:.4f}* |")
        o.append("")
    fill("docs/QUALITY.md", "quality", "\n".join(o))
    print("\n".join(o))


OUT.mkdir(exist_ok=True)
flow()
SMALL = RESULTS / "2026-12-22-table-on-ssd"


def small():
    """Qwen4 on PCs with 32 GB of RAM (docs/bench-results/2026-12-22-table-on-ssd): how it fits, cards before and now, and against Avalon."""
    runs = {}
    for part in (SMALL / "chats.txt").read_text(encoding="utf8").split("== ")[1:]:
        card, when = re.match(r"(\d+) GB card.*, (\w+)", part).groups()
        runs[int(card), when] = [float(x) for x in re.findall(r"mean ([\d.]+)", part)]
    cards = sorted({c for c, _ in runs})
    rows = [(f"{c} GB card", runs[c, "now"][0], runs[c, "before"][0]) for c in cards]
    both = {}
    for part in (SMALL / "avalon-12gb.txt").read_text(encoding="utf8").split("== ")[1:]:
        both[part.split()[0]] = [[float(x) for x in r] for r in re.findall(r"read (\d+) tokens at ([\d.]+) tok/s, first token after ([\d.]+) s; wrote \d+ at ([\d.]+)", part)]
    mean = lambda who, column, size=None: statistics.mean(r[column] for i, r in enumerate(both[who]) if size is None or i % 3 == size)
    sizes = ("2K prompt", "8K prompt", "32K prompt")
    pair = lambda column, size=None: (mean("Pyroclast", column, size), mean("Avalon", column, size))
    write = [(n, *pair(3, i)) for i, n in enumerate(sizes)] + [("Average", *pair(3))]
    read = [(n, *(round(v) for v in pair(1, i))) for i, n in enumerate(sizes)]
    for mode in BOARD:
        b = Board(880, mode)
        h = b.panel(0, 0, 880, "Writing speed with 32 GB of RAM", "tokens per second, average of four fresh chats, longer is better", ("Now", "Before"), rows, 250, 50, names=112, room=84, versions=99)
        b.save(f"small-cards-{mode}", h, "Writing speed with 32 GB of RAM. " + " ".join(f"{n}: {v:.0f} tokens per second instead of {o:.0f}." for n, v, o in rows))
        b = Board(880, mode)
        h = b.panel(0, 0, 880, "Writing", "tokens per second, longer is better", ("Pyroclast", "Avalon"), write, 160, 40, names=112, room=84, last=True)
        h += 16 + b.panel(0, h + 16, 880, "Reading", "tokens per second, longer is better", ("Pyroclast", "Avalon"), read, 7000, 1000, names=112, room=84)
        b.save(f"small-avalon-{mode}", h, f"12 GB of graphics memory, 32 GB of RAM. Writing: Pyroclast {write[-1][1]:.0f}, Avalon {write[-1][2]:.0f} tokens per second. Reading: " + ", ".join(f"{n} {p:,} instead of {a:,}" for n, p, a in read) + ".")
        b, ink = Board(880, mode), BOARD[mode]
        blue, soft = ink["c"][1], ink["soft"]
        b.o.append(f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8z" fill="{soft}"/></marker></defs>')
        def place(x, w, title, size, part, what):
            b.box(x, 20, w, 212)
            b.text(x + 20, 50, title, 17, weight=600)
            b.text(x + 20, 71, size, 13, True)
            b.o.append(f'<rect x="{x + 20}" y="90" width="{w - 40}" height="10" rx="5" fill="{ink["line"]}"/><rect x="{x + 20}" y="90" width="{(w - 40) * part:.0f}" height="10" rx="5" fill="{blue}"/>')
            for i, line in enumerate(what): b.text(x + 20, 128 + i * 21, line, 14, i > 0, 600 if i == 0 else 400)
        place(20, 216, "SSD", "the model file", .33, ("Word table, 10.7 GiB", "Stays here. Each token", "needs only 16 tiny rows."))
        place(332, 216, "RAM", "32 GB in the PC", .63, ("Most experts, 20 GiB", "The processor calculates", "with those the card", "does not have."))
        place(644, 216, "Graphics card", "12, 16 or 20 GB", .9, ("Everything else", "All other parts of the", "model, the chat, and the", "busiest experts."))
        for x, y, back, label in ((236, 128, False, ("rows",)), (548, 100, False, ("busy", "experts")), (548, 176, True, ("idle", "experts"))):
            b.o.append(f'<path d="M{x + (90 if back else 6)} {y}H{x + (6 if back else 90)}" stroke="{soft}" stroke-width="2" marker-end="url(#a)"/>')
            for i, l in enumerate(label): b.o.append(f'<text x="{x + 48}" y="{y + 18 + i * 15}" font-size="12.5" fill="{soft}" text-anchor="middle">{l}</text>')
        b.save(f"small-how-{mode}", 252, "How Qwen4 fits: the word table stays on the SSD, most experts are in RAM, the busiest ones and everything else on the graphics card. Experts move between RAM and the card all the time.")


median = statistics.median


def writing(files):
    """Median speed per task, the weighted average and the weighted time to the first token."""
    ds = [json.load(open(f, encoding="utf8")) for f in files]
    med = lambda key: {k: median(r[key] for d in ds for r in d["single_stream"][k] if r["ok"]) for k in TASKS}
    mean = lambda m: sum(m[k] * w for k, w in ds[0]["config"]["weights"].items()) / sum(ds[0]["config"]["weights"].values())
    speed = med("decode_tps")
    return speed, mean(speed), mean(med("ttft_ms"))


def reading(files):
    """Median speed per prompt length. Tokens the engine still knew from the prompt before do not count as read."""
    speeds = {}
    for d in (json.load(open(f, encoding="utf8")) for f in files):
        for q in d["prefill"]:
            known = q.get("cached_tokens") or [0] * len(q["pp_tps"])
            speeds.setdefault(q["target_depth"], []).extend(v * (n - k) / n for v, n, k in zip(q["pp_tps"], q["prompt_tokens"], known))
    return {d: median(v) for d, v in speeds.items()}


rate = lambda r: r[1] / max(r[2:])


def alone(key, w, r):
    """The tables of a model that was not compared with another engine. Returns what the overviews need."""
    m = SOLO[key]
    fill(f"docs/benchmarks/{m['page']}.md", key, "\n".join([
        "**Writing** (tokens per second, median of 5 passes, temperature 0.7)", "", "| Task | Pyroclast |", "| --- | ---: |", *(f"| {TASKS[k]} | {v:.1f} |" for k, v in sorted(w[0].items(), key=lambda x: -x[1])), f"| **Weighted average** | **{w[1]:.1f}** |", "",
        "**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)", "", "| Prompt | Pyroclast |", "| --- | ---: |", *(f"| {d // 1000}K tokens | {v:,.0f} |" for d, v in sorted(r.items())), "",
        f"**Time to the first token:** {w[2]:.0f} ms (weighted median)."]))
    print(f"{m['title']}: writes {w[1]:.1f}, reads up to {max(r.values()):,.0f}, average {statistics.mean(r.values()):,.0f}; first token {w[2]:.0f} ms")
    return dict(write=(w[1],), read=(statistics.mean(r.values()),), peak=max(r.values()), first=(w[2],))


def fill(page, key, text):
    """Puts text between the marks of a page."""
    p = ROOT / page
    t, a, z = p.read_text(encoding="utf8"), f"<!-- {key}: filled in by tools/readme_art.py -->\n", f"<!-- end of {key} -->"
    p.write_text(t[:t.index(a) + len(a)] + "\n" + text.strip("\n") + "\n\n" + t[t.index(z):], encoding="utf8", newline="\n")


def compare(key, W, R):
    """One model against the other engine's setups: its chart and its tables. Returns what the overviews need."""
    m = MODELS[key]
    rows = sorted(((n, *(w[0][k] for w in W)) for k, n in TASKS.items()), key=lambda r: -r[1])
    total = ("Weighted average", *(w[1] for w in W))
    depths = [(f"{d // 1000}K tokens", *(round(r[d]) for r in R)) for d in sorted(R[0])]
    peak = max(R[0].values())
    span = lambda rs: f"{min(map(rate, rs)):.2f}x to {max(map(rate, rs)):.2f}x"
    rivals = m["rival"] + ": " + " and ".join(f"{v:.1f}" for v in total[2:]) + " tok/s"
    stats = [("Writing speed, weighted average", f"{total[1]:.1f} tok/s", rivals), ("Writing speedup", f"{rate(total):.2f}x", f"{span(rows)} across the 8 tasks"),
             ("Reading speedup", span(depths), f"Peak {peak:,.0f} tok/s at {max(R[0], key=R[0].get) // 1000}K tokens")]
    grid = 1000 if top(depths, 500) > 2000 else 500
    names = lambda kind: ["Pyroclast"] + [m["rival"] + (f" \u00b7 {n}" if n else "") for n, _ in m[kind]]
    several = max(len(m["writing"]), len(m["reading"])) > 1
    board(m["image"], (f"{m['title']}: Pyroclast vs {m['rival']}", f"{m['quant']} \u00b7 one RX 7900 XTX \u00b7 results from BetterBench"), stats,
          ("Writing", "Tokens per second \u00b7 median of 5 passes \u00b7 temperature 0.7 \u00b7 higher is better", names("writing"), rows + [total], top(rows + [total], 50), 50),
          ("Reading", "Prompt tokens per second \u00b7 median of 8 prompts \u00b7 nothing reused \u00b7 higher is better", names("reading"), depths, top(depths, grid), grid),
          f"Speedup = Pyroclast divided by {'the faster of the two ' + m['rival'] + ' setups in that row' if several else m['rival']}." + (" Below 1x, the other engine is faster." if min(map(rate, rows + depths)) < 1.02 else ""),
          f"{m['title']}, Pyroclast against {m['rival']}: {total[1]:.1f} tokens per second writing, {rate(total):.2f} times as fast; reading {span(depths)} as fast. All numbers are in the tables of docs/benchmarks.")
    head = lambda first, kind: [f"| {first} | " + " | ".join(n.replace(" \u00b7 ", "<br>") for n in names(kind)) + f" | Speedup{'<br>over the faster one' if several else ''} |", "| --- |" + " ---: |" * (len(m[kind]) + 2)]
    fill(f"docs/benchmarks/{m['page']}.md", key, "\n".join([
        "**Writing** (tokens per second, median of 5 passes, temperature 0.7)", "", *head("Task", "writing"), *(f"| {r[0]} | " + " | ".join(f"{v:.1f}" for v in r[1:]) + f" | {rate(r):.2f}x |" for r in rows),
        "| **Weighted average** | " + " | ".join(f"**{v:.1f}**" for v in total[1:]) + f" | **{rate(total):.2f}x** |", "",
        "**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)", "", *head("Prompt", "reading"), *(f"| {r[0]} | " + " | ".join(f"{v:,}" for v in r[1:]) + f" | {rate(r):.2f}x |" for r in depths), "",
        f"**Time to the first token:** {W[0][2]:.0f} ms against {min(w[2] for w in W[1:]):.0f} ms (weighted median)."]))
    mean = [statistics.mean(r.values()) for r in R]
    print(f"{m['title']}: writes {total[1]:.1f}, {rate(total):.2f}x ({span(rows)}); reads up to {peak:,.0f}, {span(depths)}, average {mean[0]:,.0f} against {max(mean[1:]):,.0f}; first token {W[0][2]:.0f} against {min(w[2] for w in W[1:]):.0f} ms")
    return dict(write=(total[1], max(total[2:])), read=(mean[0], max(mean[1:])), peak=peak, span=span(depths), first=(W[0][2], min(w[2] for w in W[1:])))


# every version's own runs
cells = {v: {m: (writing([v / f"{m}-writing.json"]), reading([v / f"{m}-reading.json"])) for m in [*MODELS, *ALSO, *SOLO] if (v / f"{m}-reading.json").exists()} for v in VERSIONS}
done = {}
for key, m in MODELS.items():
    mine = next((cells[v][key] for v in reversed(VERSIONS) if key in cells[v]), None) or (writing([f"{m['first']}-writing.json"]), reading([f"{m['first']}-reading.json"]))
    done[key] = compare(key, [mine[0], *(writing([f]) for _, f in m["writing"])], [mine[1], *(reading([f]) for _, f in m["reading"])])
for key in SOLO:
    mine = next((cells[v][key] for v in reversed(VERSIONS) if key in cells[v]), None)
    if mine: done[key] = alone(key, *mine)
overview(done)
small()
quality()
hero([(m["banner"], f"{done[k]['write'][0]:.0f}", f"{done[k]['peak']:,.0f}", f"{done[k]['first'][0]:.0f}") for k, m in (MODELS | SOLO).items() if m["banner"] and k in done])
fill("docs/BENCHMARKS.md", "summary", "\n".join(["| Model | Against | Writes | Speedup | Reads up to | Speedup, 2K to 32K prompts | First token |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
     + [f"| [{m['title']}](benchmarks/{m['page']}.md) | {m['rival']} | {d['write'][0]:.0f} tok/s | {d['write'][0] / d['write'][1]:.2f}x | {d['peak']:,.0f} tok/s | {d['span']} | {d['first'][0]:.0f} ms, instead of {d['first'][1]:.0f} |" for (k, m), d in ((x, done[x[0]]) for x in MODELS.items())]
     + [f"| [{m['title']}](benchmarks/{m['page']}.md) | {m['why']} | {d['write'][0]:.0f} tok/s | | {d['peak']:,.0f} tok/s | | {d['first'][0]:.0f} ms |" for m, d in ((SOLO[k], done[k]) for k in SOLO if k in done)]))
if len(VERSIONS) > 1:
    print(progress(NEW, cells))
    fill("docs/benchmarks/versions.md", "versions", version_tables(cells))
