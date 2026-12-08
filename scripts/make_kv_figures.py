#!/usr/bin/env python3
"""Render the Part II KV study figures and verify their labels with macOS CoreText."""

from contextlib import ExitStack
from ctypes import CDLL, POINTER, Structure, byref, c_char_p, c_double, c_long, c_uint32, c_ulong, c_void_p
from dataclasses import dataclass
import json
from math import isfinite, log
from pathlib import Path
import re
from sys import platform
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
NS = "http://www.w3.org/2000/svg"
WIDTH, MARGIN = 1440, 56
RIGHT = WIDTH - MARGIN
INK, MUTED, SOFT = "#111827", "#475569", "#64748b"
PAPER, SLATE, GRID = "#ffffff", "#f8fafc", "#dce4ee"
BLUE, ORANGE, TEAL, PURPLE, PLUM = "#2563b0", "#b45309", "#00796f", "#7052a3", "#a03c6c"
FONT = "Helvetica"
GIB = 1024**3

DIAGNOSTICS = "run8_kv/run8_kv/kv_diagnostics.json"
COMBO = "run8_kv_combo/summary.json"
SCAN = "run8_prune/single_layer_scan.json"
PRUNE = "run8_prune/summary.json"
LONGCTX = "run9_longctx_kv/summary.json"
JOINT = "run9_joint/summary.json"
ULTRA = "run10_ultra_kv/summary.json"
VRAM = "run10_real_vram/summary.json"
TRITON = "run11_triton_bench/summary.json"
ROPE = "run11_rope_bench/summary.json"

PRUNED_INT4 = "prune37_kvquant_int4_5x"
PRUNED_SHARE = "prune37_kvshare4_int4_10x"
SHARE5 = "kv_share_5keep_int4_8x"
SHARE4 = "kv_share_4keep_int4_10x"
XMLA16 = "xmla_5keep_4x_int4_16x"
XMLA21 = "xmla_5keep_5.3x_int4_21.3x"
H2KV = "h2kv_5anc_4x"
XMLA4 = "xmla_5keep_4x"
FULL2 = "prune_full2_only"
TASKS = (("math", "Math"), ("code", "Code"), ("trivia", "Trivia"))
CONFIGS = (
    ("baseline", "Baseline", SOFT),
    (PRUNED_INT4, "Prune L3 + L7 + INT4", BLUE),
    (SHARE5, "KV share 5 + INT4", TEAL),
    (SHARE4, "KV share 4 + INT4", ORANGE),
    (XMLA16, "X-MLA 5 + INT4", PURPLE),
    (XMLA21, "X-MLA 5 + INT4", PLUM),
)


def load(source):
    return json.loads((ROOT / "results" / source).read_text(encoding="utf-8"))


def configs(source):
    rows = load(source)["results"]
    indexed = {row["config"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate configurations in {source}")
    return indexed


def pct(value, digits=0):
    return f"{value:.{digits}%}"


def ratio(value, digits=2):
    return f"{value:.{digits}f}".rstrip("0").rstrip(".") + "×"


def count(row, keys):
    pairs = [row[key]["n_ok"].split("/") for key in keys]
    return sum(int(ok) for ok, _ in pairs), sum(int(total) for _, total in pairs)


def niah_keys(row):
    return sorted((key for key in row if key.startswith("niah_")),
                  key=lambda key: int(key.removeprefix("niah_").removesuffix("k")))


def context(key):
    return key.removeprefix("niah_")


def deleted(row, separator=" + "):
    return separator.join(f"L{layer}" for layer in row["pruned_layers"])


def weight_proxy(joint, row):
    if joint["pruned_layers"] != row["pruned_layers"]:
        raise ValueError("The Run 9 weight proxy refers to a different set of deleted layers")
    return f"−{joint['pct_weights_pruned']:g}%"


def shade(color, amount):
    channels = (round(255 + amount * (int(color[i:i + 2], 16) - 255)) for i in (1, 3, 5))
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def number(value):
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"Non-finite SVG coordinate {value}")
        return f"{value:.5f}".rstrip("0").rstrip(".")
    return str(value)


class SVG:
    def __init__(self, height, title, subtitle):
        self.root = ET.Element("svg", {
            "xmlns": NS, "viewBox": f"0 0 {WIDTH} {height}", "width": str(WIDTH),
            "height": str(height), "role": "img", "aria-labelledby": "figure-title figure-description",
        })
        self.add("title", title, id="figure-title")
        self.add("desc", subtitle, id="figure-description")
        self.rect(0, 0, WIDTH, height, PAPER)
        self.text(MARGIN, 44, "QWEN4-35B-A3B  /  POST-HOC KV COMPRESSION", 13, SOFT, bold=True)
        self.text(MARGIN, 96, title, 39, bold=True)
        self.text(MARGIN, 130, subtitle, 17, MUTED)
        self.line(MARGIN, 151, RIGHT, 151)

    def add(self, tag, label=None, tip=None, **attrs):
        element = ET.SubElement(self.root, tag, {
            key.replace("_", "-"): number(value) for key, value in attrs.items()
        })
        element.text = label
        if tip is not None:
            ET.SubElement(element, "title").text = tip

    def text(self, x, y, label, size=14, color=INK, anchor="start", bold=False):
        self.add("text", label, x=x, y=y, fill=color, font_family=FONT, font_size=size,
                 font_weight="700" if bold else "400", text_anchor=anchor)

    def rect(self, x, y, width, height, color, radius=0, tip=None, **attrs):
        self.add("rect", tip=tip, x=x, y=y, width=width, height=height, rx=radius, fill=color, **attrs)

    def line(self, x1, y1, x2, y2, color=GRID, width=1, **attrs):
        self.add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, **attrs)

    def dot(self, x, y, radius, color, tip=None, **attrs):
        self.add("circle", tip=tip, cx=x, cy=y, r=radius, fill=color, **attrs)

    def series(self, points, color, tip, **attrs):
        coords = " ".join(f"{number(x)},{number(y)}" for x, y in points)
        self.add("polyline", tip=tip, points=coords, fill="none", stroke=color, stroke_width=2.4,
                 stroke_linejoin="round", stroke_linecap="round", **attrs)

    def panel(self, x, y, letter, title, subtitle):
        self.rect(x, y - 21, 27, 27, INK, 5)
        self.text(x + 13.5, y - 2, letter, 14, PAPER, "middle", bold=True)
        self.text(x + 39, y, title, 23, bold=True)
        self.text(x, y + 27, subtitle, 15, MUTED)

    def swatch(self, x, y, color, label):
        self.rect(x, y - 10, 13, 10, color, 2)
        self.text(x + 21, y, label, 13, MUTED)

    def footer(self, y, *source_lines):
        self.line(MARGIN, y, RIGHT, y)
        self.text(MARGIN, y + 25, "SOURCE", 11, SOFT, bold=True)
        for index, sources in enumerate(source_lines):
            caption = "   /   ".join(f"results/{source}" for source in sources)
            self.text(MARGIN + 70, y + 25 + 18 * index, caption, 12, MUTED)

    def render(self):
        ET.indent(self.root, space="  ")
        return ET.tostring(self.root, encoding="utf-8", xml_declaration=True).decode("utf-8") + "\n"


@dataclass(frozen=True)
class Plot:
    left: float
    top: float
    width: float
    height: float
    x_domain: tuple
    y_domain: tuple
    log_x: bool = False

    @property
    def bottom(self):
        return self.top + self.height

    def x(self, value):
        lo, hi = self.x_domain
        if self.log_x:
            lo, hi, value = log(lo), log(hi), log(value)
        return self.left + self.width * (value - lo) / (hi - lo)

    def y(self, value):
        lo, hi = self.y_domain
        return self.top + self.height * (hi - value) / (hi - lo)

    def grid(self, svg, yticks, y_label, xticks=(), x_label=str, x_size=13):
        for tick in yticks:
            y = self.y(tick)
            svg.line(self.left, y, self.left + self.width, y)
            svg.text(self.left - 10, y + 4, y_label(tick), 12, MUTED, "end")
        svg.line(self.left, self.top, self.left, self.bottom, SOFT)
        svg.line(self.left, self.bottom, self.left + self.width, self.bottom, SOFT)
        for tick in xticks:
            x = self.x(tick)
            svg.line(x, self.bottom, x, self.bottom + 4, SOFT)
            svg.text(x, self.bottom + 21, x_label(tick), x_size, MUTED, "middle")


def comparison(combo):
    hidden, xmla = combo[H2KV], combo[XMLA4]
    if hidden["compression_x"] != xmla["compression_x"]:
        raise ValueError("The Run 8 head-to-head requires matched compression")
    task_total = count(xmla, ("math", "trivia", "copy_kv"))[1]
    return ratio(xmla["compression_x"]), task_total, (("H2KV", hidden, ORANGE), ("X-MLA", xmla, PURPLE))


def pareto_figure():
    ultra = configs(ULTRA)
    base = ultra["baseline"]
    niah = niah_keys(base)
    tasks = [(label, (key,)) for key, label in TASKS] + [("NIAH", niah)]
    total = sum(count(base, keys)[1] for _, keys in tasks)
    longest = context(niah[-1])
    svg = SVG(854, "KV compression vs. accuracy",
              f"Run 10 Pareto frontier · {total} tasks with needle-in-a-haystack (NIAH) tests up to {longest} context")
    svg.panel(MARGIN, 194, "A", "Compression–accuracy frontier", "Overall accuracy (%) · theoretical KV compression")
    svg.panel(743, 194, "B", "Accuracy by task", "Grouped bars show the fraction of correct responses")
    svg.line(721, 174, 721, 747)

    ranked = sorted(ultra.values(), key=lambda row: (row["compression_x"], row["overall_acc"]), reverse=True)
    frontier = []
    for row in ranked:
        if not frontier or row["overall_acc"] > frontier[-1]["overall_acc"]:
            frontier.append(row)
    frontier.reverse()
    colors = {name: color for name, _, color in CONFIGS}
    plot = Plot(111, 283, 550, 244,
                (frontier[0]["compression_x"], frontier[-1]["compression_x"]), (0.70, 0.95), log_x=True)
    ticks = sorted({row["compression_x"] for row in frontier} | {ultra["kv_quant_int4_4x"]["compression_x"]})
    plot.grid(svg, (.70, .75, .80, .85, .90, .95), pct, ticks, lambda value: ratio(value, 1))
    svg.text(386, 578, "KV compression ratio vs. BF16 (log scale)", 14, MUTED, "middle")
    svg.line(116, 251, 141, 251, INK, 2.4)
    svg.text(150, 256, "Pareto frontier", 13, MUTED)
    svg.dot(289, 251, 4.5, PAPER, stroke=SOFT, stroke_width=1.5)
    svg.text(302, 256, "Other Run 10 configurations", 13, MUTED)

    def point(row):
        return plot.x(row["compression_x"]), plot.y(row["overall_acc"])

    svg.series([point(row) for row in frontier], INK, "Nondominated Run 10 configurations")
    for row in ultra.values():
        if row not in frontier:
            svg.dot(*point(row), 4.5, PAPER, f"{row['config']} · {pct(row['overall_acc'], 1)}",
                    stroke=SOFT, stroke_width=1.5)
    for row in frontier:
        x, y = point(row)
        label = pct(row["overall_acc"], 1)
        color = colors[row["config"]]
        svg.dot(x, y, 6, color, row["config"], stroke=PAPER, stroke_width=1.5)
        svg.text(x, y - 13, label, 14, color, "middle", bold=True)

    picks = [ultra[name] for name in (PRUNED_INT4, SHARE5, SHARE4, XMLA16)]
    pooled, = {count(row, niah) for row in picks}
    single, = {count(row, (niah[-1],)) for row in picks}
    proxy = weight_proxy(configs(JOINT)[FULL2], picks[0])
    pick_ratios = " · ".join(ratio(row["compression_x"]) for row in picks)
    svg.text(MARGIN, 611, f"{pick_ratios} · {pooled[0]}/{pooled[1]} pooled NIAH and {single[0]}/{single[1]} at {longest}",
             15, INK, bold=True)
    svg.text(MARGIN, 635, f"{ratio(picks[0]['compression_x'])} also removes {deleted(picks[0])} ({proxy} weight proxy by layer count).",
             14, MUTED)

    match, combo_total, head_to_head = comparison(configs(COMBO))
    svg.rect(MARGIN, 657, 645, 87, SLATE, 7)
    svg.text(71, 682, f"Run 8 head-to-head at {match} · {combo_total} tasks", 14, MUTED, bold=True)
    for index, (label, row, color) in enumerate(head_to_head):
        x = 71 + 306 * index
        svg.text(x, 720, pct(row["overall_acc"], 1), 24, color, bold=True)
        svg.text(x + 99, 720, label, 15, INK, bold=True)

    breakdown = Plot(789, 283, 587, 244, (0, len(tasks)), (0, 1))
    breakdown.grid(svg, (0, .25, .50, .75, 1), pct)
    for i, (label, keys) in enumerate(tasks):
        middle = breakdown.x(i + .5)
        for j, (name, _, color) in enumerate(CONFIGS):
            row = ultra[name]
            ok, n = count(row, keys)
            x = middle + (j - (len(CONFIGS) - 1) / 2) * 20
            y = breakdown.y(ok / n)
            svg.rect(x - 8, y, 16, breakdown.bottom - y, color, 1, f"{name} · {label} · {ok}/{n}")
            svg.text(x, y - 6, f"{100 * ok / n:.0f}", 10, color, "middle", bold=True)
        svg.text(middle, 549, label, 15, INK, "middle", bold=True)
        _, n = count(base, keys)
        note = f"{n} tasks" if label != "NIAH" else f"{n} trials · {context(niah[0])}–{longest}"
        svg.text(middle, 570, note, 12, MUTED, "middle")
    for i, (name, label, color) in enumerate(CONFIGS):
        row = ultra[name]
        svg.swatch(751 + (i % 2) * 317, 619 + (i // 2) * 37, color,
                   f"{label} ({ratio(row['compression_x'], 1)})")

    earlier = configs(LONGCTX)[XMLA16]
    earlier_niah = niah_keys(earlier)
    earlier_total = count(earlier, (*[key for key, _ in TASKS], *earlier_niah))[1]
    svg.text(MARGIN, 773, f"Run 9 · X-MLA at {ratio(earlier['compression_x'])} scored {pct(earlier['overall_acc'], 1)} "
             f"on {earlier_total} tasks with NIAH up to {context(earlier_niah[-1])}.", 13, MUTED)
    svg.footer(801, (ULTRA, COMBO, LONGCTX, JOINT))
    return svg


def mechanistic_figure():
    data = load(DIAGNOSTICS)
    layers = data["geometry"]["full_layers"]
    pairs = [f"L{before}->L{after}" for before, after in zip(layers, layers[1:])]
    adjacent = data["prev_kv_to_next_kv"]
    svg = SVG(907, "Why cross-layer KV sharing works",
              "Linear maps recover shared structure across attention layers. KV-space compression preserves more task accuracy.")
    svg.panel(MARGIN, 194, "A", "Adjacent-layer predictability", "Predict the next full-attention layer from its predecessor")
    svg.panel(743, 194, "B", "Joint cross-layer SVD", "Held-out reconstruction of concatenated keys and values")
    svg.line(721, 174, 721, 842)

    plot = Plot(110, 284, 552, 347, (0, len(pairs) - 1), (.55, 1))
    peak_indices = sorted(sorted(range(len(pairs)), key=lambda i: adjacent[pairs[i]]["k_r2"])[-2:])
    for i in peak_indices:
        svg.rect(plot.x(i) - 15, plot.top, 30, plot.height, shade(BLUE, .065), 3)
    plot.grid(svg, (.55, .60, .70, .80, .90, 1), lambda v: f"{v:.2f}",
              range(len(pairs)), lambda i: pairs[i].replace("->", "→"), x_size=11)
    svg.text(386, 680, "Full-attention layer pair", 14, MUTED, "middle")
    svg.swatch(110, 255, BLUE, "Keys · K R²")
    svg.swatch(243, 255, ORANGE, "Values · V R²")
    for key, color, symbol in (("k_r2", BLUE, "K"), ("v_r2", ORANGE, "V")):
        points = [(plot.x(i), plot.y(adjacent[pair][key])) for i, pair in enumerate(pairs)]
        svg.series(points, color, f"Adjacent-layer {symbol} R²")
        for i, (x, y) in enumerate(points):
            value = adjacent[pairs[i]][key]
            svg.dot(x, y, 4.8, color, f"{pairs[i].replace('->', '→')} · {symbol} R² {value:.4f}",
                    stroke=PAPER, stroke_width=1)
            if key == "k_r2" and i in peak_indices:
                svg.text(x, y - 14, f"{value:.3f}", 14, color, "middle", bold=True)

    svg.rect(MARGIN, 712, 645, 115, SLATE, 7)
    svg.text(72, 740, "Held-out linear fits", 15, bold=True)
    svg.text(72, 769, f"{data['n_train']:,} training tokens  ·  {data['n_val']:,} validation tokens", 17, MUTED)
    svg.text(72, 805, "Key predictability peaks late, around the transitions into the final layers.", 14, MUTED)

    svd = sorted(data["joint_cross_layer_svd"].values(), key=lambda row: row["compression_x"])
    factors = [row["compression_x"] for row in svd]
    joint = Plot(791, 283, 558, 181, (factors[0], factors[-1]), (.60, 1), log_x=True)
    joint.grid(svg, (.60, .70, .80, .90, 1), lambda v: f"{v:.2f}", factors, ratio)
    svg.swatch(792, 255, BLUE, "Joint R²")
    svg.swatch(920, 255, TEAL, "Cosine similarity")
    for key, color, label in (("r2_all", BLUE, "Joint R²"), ("cos_all", TEAL, "Cosine similarity")):
        points = [(joint.x(row["compression_x"]), joint.y(row[key])) for row in svd]
        svg.series(points, color, label)
        for (x, y), row in zip(points, svd, strict=True):
            svg.dot(x, y, 4.5, color, f"{ratio(row['compression_x'])} · {label} {row[key]:.4f}",
                    stroke=PAPER, stroke_width=1)
    middle = svd[len(svd) // 2]
    svg.text(1070, 518, f"At {ratio(middle['compression_x'])} · R² {middle['r2_all']:.3f} · cosine {middle['cos_all']:.3f}",
             14, INK, "middle", bold=True)

    hidden = data["hidden_to_kv_all10"]
    layer = f"L{layers[(len(layers) - 1) // 2]}"
    streams = sorted((int(key[1:].split("_")[0]), row) for key, row in hidden[layer].items()
                     if re.fullmatch(r"s\d+_\d+", key))
    svg.panel(743, 565, "C", f"{layer} hidden states → KV", "Mean R² across target layers for each input stream")
    bars = Plot(784, 640, 367, 166, (0, len(streams)), (0, 1))
    bars.grid(svg, (0, .50, 1), lambda v: f"{v:.1f}")
    for metric, offset, color in (("mean_k_r2", -19, BLUE), ("mean_v_r2", 19, ORANGE)):
        best = max(row[metric] for _, row in streams)
        for i, (stream, row) in enumerate(streams):
            value = row[metric]
            x, y = bars.x(i + .5) + offset, bars.y(value)
            svg.rect(x - 14, y, 28, bars.bottom - y, color if value == best else shade(color, .60), 2,
                     f"{layer} Stream {stream} · {metric} {value:.4f}")
            svg.text(x, y - 8, f"{value:.3f}", 11, color, "middle", bold=value == best)
    for i, (stream, _) in enumerate(streams):
        svg.text(bars.x(i + .5), 828, f"Stream {stream}", 12, MUTED, "middle")

    match, _, head_to_head = comparison(configs(COMBO))
    svg.rect(1175, 620, 209, 207, SLATE, 7)
    svg.text(1190, 647, f"{match} task head-to-head", 15, bold=True)
    svg.text(1190, 669, "Run 8 overall accuracy", 12, MUTED)
    for i, (label, row, color) in enumerate(head_to_head):
        y = 709 + 60 * i
        value = row["overall_acc"]
        svg.text(1190, y, label, 14, INK, bold=True)
        svg.text(1368, y, pct(value, 1), 16, color, "end", bold=True)
        svg.rect(1190, y + 9, 178, 6, GRID, 3)
        svg.rect(1190, y + 9, 178 * value, 6, color, 3, row["config"])
    svg.footer(860, (DIAGNOSTICS, COMBO))
    return svg


def pruning_rows(svg, x, width, heading, subtitle, rows):
    svg.text(x, 635, heading, 17, bold=True)
    svg.text(x, 657, subtitle, 13, MUTED)
    bar_left, bar_width = x + 277, 159
    svg.text(bar_left, 684, "Overall accuracy", 12, MUTED, bold=True)
    svg.text(x + width - 10, 684, "KV compression", 12, MUTED, "end", bold=True)
    for i, (label, row, compression, color) in enumerate(rows):
        y = 700 + 43 * i
        svg.rect(x, y, width, 37, shade(color, .06) if color == BLUE else SLATE, 4)
        svg.text(x + 10, y + 23, label, 13, INK, bold=color == BLUE)
        value = row["overall_acc"]
        svg.rect(bar_left, y + 15, bar_width, 7, GRID, 3)
        svg.rect(bar_left, y + 15, bar_width * value, 7, color, 3, row["config"])
        svg.text(bar_left + bar_width + 9, y + 23, pct(value, 1), 13, color, bold=True)
        svg.text(x + width - 10, y + 23, ratio(row[compression]), 14, INK, "end", bold=True)


def pruning_figure():
    scan = sorted(load(SCAN)["single_layer_scan"], key=lambda row: row["layer"])
    perfect = sum(row["mini_avg"] == 1 for row in scan)
    first, last = (scan[0]["layer"], scan[-1]["layer"])
    svg = SVG(1070, f"Layer pruning across all {len(scan)} layers",
              f"Single-layer skips (L{first}–L{last}) and targeted layer removal with KV compression")
    svg.panel(MARGIN, 194, "A", "Single-layer sensitivity",
              f"{perfect}/{len(scan)} layers score {pct(1)} on the mini average when skipped individually.")
    layer_colors = {"linear_attention": TEAL, "indexed_attention": BLUE}
    svg.swatch(MARGIN, 259, TEAL, "Linear attention · DeltaNet")
    svg.swatch(271, 259, BLUE, "Full attention · QSA")
    svg.text(RIGHT, 259, "Cell labels show accuracy (%)", 13, MUTED, "end")

    left = 224
    cell = (RIGHT - left) / len(scan)
    metrics = (("mini_avg", "Mini average"), ("mini_math", "Math"), ("mini_copy_kv", "Key–value copy"))
    late_full = [row for row in scan if row["layer_type"] == "indexed_attention"][-3:]
    focus = (min(scan, key=lambda row: row["mini_avg"]), *sorted(late_full, key=lambda row: row["mini_avg"])[:2])
    focus_layers = {row["layer"] for row in focus}
    for i, row in enumerate(scan):
        layer = row["layer"]
        x = left + i * cell
        type_color = layer_colors[row["layer_type"]]
        svg.text(x + cell / 2, 291, f"L{layer}", 11, type_color, "middle", bold=True)
        svg.rect(x + 2, 298, cell - 4, 4, type_color, 2)
        for j, (key, label) in enumerate(metrics):
            y = 309 + 37 * j
            score = row[key]
            fill = shade(BLUE, .08 + .62 * score)
            attrs = {"stroke": ORANGE, "stroke_width": 1.2} if layer in focus_layers else {}
            svg.rect(x + 1, y, cell - 2, 33, fill, 3, f"L{layer} · {label} · {pct(score, 1)}", **attrs)
            svg.text(x + cell / 2, y + 21, f"{100 * score:.0f}", 11, INK, "middle", bold=key == "mini_avg")
    for j, (_, label) in enumerate(metrics):
        svg.text(MARGIN, 330 + 37 * j, label, 15, INK, bold=j == 0)

    stride = (RIGHT - MARGIN + 14) / len(focus)
    for i, (row, metric, label) in enumerate(zip(focus, ("mini_copy_kv", "mini_copy_kv", "mini_math"),
                                                 ("KV copy", "KV copy", "math"), strict=True)):
        x = MARGIN + stride * i
        svg.rect(x, 438, stride - 14, 55, shade(ORANGE, .05), 5)
        svg.text(x + 13, 472, f"L{row['layer']}  ·  {pct(row['mini_avg'], 1)} average  ·  {pct(row[metric])} {label}",
                 15, ORANGE, bold=True)
    prior = configs(PRUNE)
    early_joint = prior["prune_all_2"]
    unpruned = prior["baseline"]
    singles = ", ".join(f"L{row['layer']} {pct(row['mini_avg'])}" for row in scan
                        if row["layer"] in early_joint["pruned_layers"])
    svg.text(MARGIN, 523, f"Run 8 mini scores · {singles}. Joint removal scored "
             f"{pct(early_joint['overall_acc'], 1)} vs. {pct(unpruned['overall_acc'], 1)} on the full suite.",
             14, MUTED)

    joint, ultra = configs(JOINT), configs(ULTRA)
    selected, winner = joint[FULL2], ultra[PRUNED_INT4]
    svg.line(MARGIN, 547, RIGHT, 547)
    svg.panel(MARGIN, 582, "B", "Joint pruning and KV compression", "Each run has its own unpruned baseline.")
    joint_tasks = count(joint["baseline"], (*[key for key, _ in TASKS], "long_kv"))[1]
    niah = niah_keys(winner)
    ultra_tasks = count(ultra["baseline"], (*[key for key, _ in TASKS], *niah))[1]
    pruning_rows(svg, MARGIN, 646, "Run 9 · Pruning and X-MLA",
                 f"{joint_tasks} tasks including long KV retrieval", (
                     ("Baseline", joint["baseline"], "kv_compression_x", SOFT),
                     (f"Delete {deleted(selected)}", selected, "kv_compression_x", BLUE),
                     (f"{deleted(selected)} + X-MLA", joint["prune_full2+xmla4_5x"], "kv_compression_x", PURPLE),
                     (f"{deleted(selected)} + X-MLA INT8", joint["prune_full2+xmla4_int8_10x"], "kv_compression_x", PURPLE),
                     ("Delete " + deleted(joint["prune_full4_only"]), joint["prune_full4_only"], "kv_compression_x", SOFT),
                     ("Delete linear-attention layers", joint["prune_lin4_only"], "kv_compression_x", TEAL),
                 ))
    pruning_rows(svg, 738, 646, "Run 10 · Pruning and INT4",
                 f"{ultra_tasks} tasks including NIAH up to {context(niah[-1])}", (
                     ("Baseline", ultra["baseline"], "compression_x", SOFT),
                     (f"{deleted(winner)} + INT4", winner, "compression_x", BLUE),
                     (f"{deleted(winner)} + KV share + INT4", ultra[PRUNED_SHARE], "compression_x", ORANGE),
                 ))
    code = winner["code"]["n_ok"]
    pooled = count(winner, niah)
    svg.rect(738, 839, 646, 91, shade(BLUE, .065), 6)
    svg.text(751, 869, f"{deleted(winner)} + INT4 · {weight_proxy(selected, winner)} weight proxy by layer count",
             15, BLUE, bold=True)
    svg.text(751, 901, f"{code} code · {pooled[0]}/{pooled[1]} pooled NIAH · "
             f"{winner[niah[-1]]['n_ok']} NIAH at {context(niah[-1])}", 15, INK, bold=True)
    svg.footer(1003, (SCAN, PRUNE), (JOINT, ULTRA))
    return svg


def workload_index(data):
    rows = data["benchmarks"]
    indexed = {(row["B"], row["S"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate benchmark workloads")
    return indexed


def triton_figure():
    real, bench, rope = load(VRAM), load(TRITON), load(ROPE)
    layer_count = len(load(DIAGNOSTICS)["geometry"]["full_layers"])
    if len({real["gpu"], bench["gpu"], rope["gpu"]}) != 1:
        raise ValueError("GPU model mismatch across the allocation and timing runs")
    allocation = max(real["real_vram_allocation"], key=lambda row: row["total_tokens"])
    total = allocation["total_tokens"]
    capacity_key, = (key for key in real if re.fullmatch(r"capacity_\d+gb_kv_budget", key))
    budget = int(capacity_key.split("_")[1].removesuffix("gb"))
    capacity = real[capacity_key]
    cap_key, = (key for key in capacity["native_bf16"] if re.fullmatch(r"max_\d+k_seqs_in_\d+gb", key))
    seq_label = cap_key.split("_")[1]
    timing, rope_timing = workload_index(bench), workload_index(rope)
    largest_key, = (key for key, row in timing.items() if row["total_tokens"] == total)
    block_size = largest_key[1]
    if f"{block_size // 1024}k" != seq_label:
        raise ValueError("Capacity and longest-total-workload sequence lengths differ")
    rope_capacity = budget * GIB // (block_size * rope["bytes_per_tok"])
    rope_key = "xmla_rope_10x"
    memory = []
    for name, label, color in (
        ("native_bf16", "Native BF16", SOFT),
        ("native_int4_g64", f"INT4 GQA · {layer_count} layers", BLUE),
        ("kv_share_5keep_int4", "KV share 5 + INT4", TEAL),
        (rope_key, "Decoupled-RoPE X-MLA INT4", ORANGE),
        ("xmla_5keep_int4", "X-MLA INT4", PURPLE),
    ):
        if name == rope_key:
            gib = rope_timing[largest_key][name]["kv_gb"]
            memory.append((label, gib, rope_capacity, color))
        else:
            memory.append((label, allocation[name]["cuda_allocated_gb"], capacity[name][cap_key], color))

    svg = SVG(866, "Physical KV memory and fused Triton decoding",
              f"{bench['gpu']} · Packed KV footprint and attention decode latency")
    svg.panel(MARGIN, 194, "A", "Physical GPU KV memory", f"Footprint at {total:,} tokens")
    svg.panel(640, 194, "B", "Fused INT4 attention decode",
              f"CUDA-event latency across {layer_count} full-attention layers")
    svg.line(618, 174, 618, 786)
    svg.text(MARGIN, 263, "KV footprint (GiB)", 13, MUTED, bold=True)
    svg.text(596, 263, f"{seq_label} sequences", 13, MUTED, "end", bold=True)
    svg.text(596, 283, f"in {budget} GiB KV budget", 12, MUTED, "end")
    svg.line(MARGIN, 294, 596, 294)
    max_gib = max(row[1] for row in memory)
    for i, (label, gib, seq_count, color) in enumerate(memory):
        y = 326 + 74 * i
        svg.text(MARGIN, y, label, 15, INK, bold=True)
        svg.text(435, y, f"{gib:.2f} GiB", 16, color, "end", bold=True)
        svg.text(596, y, f"{seq_count:,}", 22, color, "end", bold=True)
        svg.rect(MARGIN, y + 12, 379, 9, GRID, 4)
        svg.rect(MARGIN, y + 12, 379 * gib / max_gib, 9, color, 4)

    svg.rect(MARGIN, 708, 540, 78, SLATE, 6)
    svg.text(70, 735, "Run 10 uses CUDA allocator readings. Run 11 RoPE uses packed tensor sizes.", 13, MUTED)
    svg.text(70, 761, "Sequence capacity is calculated from bytes per token for the KV-only budget.", 13, MUTED)

    workloads = []
    for batch, count_to_show in zip(sorted({batch for batch, _ in timing}), (3, 2, 1), strict=True):
        workloads.extend(sorted(key for key in timing if key[0] == batch)[-count_to_show:])
    series = (
        ("native_bf16", "Native BF16", SOFT, capacity["native_bf16"]["real_compression_x"]),
        ("triton_int4_gqa", "INT4 GQA", BLUE, capacity["native_int4_g64"]["real_compression_x"]),
        (rope_key, "RoPE X-MLA INT4", ORANGE, rope["real_compression_x"]),
        ("triton_xmla_5keep_int4", "X-MLA INT4", PURPLE, capacity["xmla_5keep_int4"]["real_compression_x"]),
    )
    svg.text(650, 263, "Workload", 14, INK, bold=True)
    svg.text(650, 283, "Batch · context", 12, MUTED)
    for j, (key, label, color, compression) in enumerate(series):
        x = 778 + 151 * j
        svg.text(x, 263, label, 14, color, bold=True)
        detail = "Reference KV" if key == "native_bf16" else f"{compression:.2f}× smaller KV"
        svg.text(x, 283, detail, 12, MUTED)
    svg.line(640, 294, RIGHT, 294)

    max_ms = max(timing[key]["native_bf16"]["ms"] for key in workloads)
    for i, workload in enumerate(workloads):
        batch, seq = workload
        y = 303 + 63 * i
        svg.rect(640, y, RIGHT - 640, 56, shade(PURPLE, .07) if workload == largest_key else SLATE, 5)
        svg.text(650, y + 24, f"B={batch} · S={seq // 1024}k", 14, INK, bold=True)
        if workload == largest_key:
            svg.text(650, y + 44, f"{total:,} tokens", 11, MUTED)
        for j, (key, _, color, _) in enumerate(series):
            x = 778 + 151 * j
            run = rope_timing if key == rope_key else timing
            result = run[workload][key]
            svg.text(x, y + 24, f"{result['ms']:.3f} ms", 13, INK, bold=True)
            svg.rect(x, y + 35, 136, 6, GRID, 3)
            svg.rect(x, y + 35, 136 * result["ms"] / max_ms, 6, color, 3, key)
            if "speedup_vs_bf16" in result:
                svg.rect(x + 83, y + 9, 53, 22, shade(color, .13), 5)
                svg.text(x + 109.5, y + 24, f"{result['speedup_vs_bf16']:.2f}×", 12, color, "middle", bold=True)

    xmla_speedups = [timing[key]["triton_xmla_5keep_int4"]["speedup_vs_bf16"] for key in workloads]
    svg.text(640, 705, f"X-MLA INT4 · {min(xmla_speedups):.2f}×–{max(xmla_speedups):.2f}× faster than BF16",
             16, PURPLE, bold=True)
    svg.text(640, 733, "Decoupled RoPE implements production-exact partial RoPE.", 13, MUTED)
    svg.text(640, 756, "Speedup badges use each kernel’s own run-matched BF16 reference.", 13, MUTED)
    svg.text(640, 779, "Latency bars share a linear scale from zero.", 13, MUTED)
    svg.footer(814, (VRAM, TRITON, ROPE, DIAGNOSTICS))
    return svg


class CGRect(Structure):
    _fields_ = [(name, c_double) for name in ("x", "y", "width", "height")]


def bind(library, name, result, *parameters):
    function = getattr(library, name)
    function.restype, function.argtypes = result, parameters
    return function


class CoreText:
    """Measure the Helvetica glyph paths and anchor advances used by the SVG."""

    def __init__(self):
        def framework(name):
            return CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")

        cf, ct = framework("CoreFoundation"), framework("CoreText")
        ptr, ptrs = c_void_p, POINTER(c_void_p)
        self.make_string = bind(cf, "CFStringCreateWithCString", ptr, ptr, c_char_p, c_uint32)
        self.make_dict = bind(cf, "CFDictionaryCreate", ptr, ptr, ptrs, ptrs, c_long, ptr, ptr)
        self.make_attributed = bind(cf, "CFAttributedStringCreate", ptr, ptr, ptr, ptr)
        self.release = bind(cf, "CFRelease", None, ptr)
        self.make_font = bind(ct, "CTFontCreateWithName", ptr, ptr, c_double, ptr)
        self.make_line = bind(ct, "CTLineCreateWithAttributedString", ptr, ptr)
        metric = POINTER(c_double)
        self.advance = bind(ct, "CTLineGetTypographicBounds", c_double, ptr, metric, metric, metric)
        self.bounds = bind(ct, "CTLineGetBoundsWithOptions", CGRect, ptr, c_ulong)
        self.font_key = c_void_p.in_dll(ct, "kCTFontAttributeName")

    def box(self, element):
        label = element.text
        size = float(element.attrib["font-size"])
        family = element.attrib["font-family"]
        font_name = f"{family}-Bold" if element.attrib["font-weight"] == "700" else family
        x, y = map(float, (element.attrib["x"], element.attrib["y"]))
        with ExitStack() as stack:
            def own(ref):
                if not ref:
                    raise ValueError(f"CoreText could not measure {label!r}")
                stack.callback(self.release, ref)
                return ref

            utf8 = 0x08000100  # kCFStringEncodingUTF8
            string = own(self.make_string(None, label.encode(), utf8))
            name = own(self.make_string(None, font_name.encode(), utf8))
            font = own(self.make_font(name, size, None))
            attrs = own(self.make_dict(None, byref(self.font_key), byref(c_void_p(font)), 1, None, None))
            attributed = own(self.make_attributed(None, string, attrs))
            line = own(self.make_line(attributed))
            advance = self.advance(line, None, None, None)
            glyphs = self.bounds(line, 1 << 3)  # kCTLineBoundsUseGlyphPathBounds

        x -= advance * {"start": 0, "middle": .5, "end": 1}[element.attrib["text-anchor"]]
        # CoreText uses a baseline origin with positive y up. SVG's y increases down.
        guard = 0.75
        return (
            x + min(glyphs.x, 0) - guard, y - glyphs.y - glyphs.height - guard,
            x + max(glyphs.x + glyphs.width, advance) + guard, y - glyphs.y + guard,
        )


def verify(contents, filename, coretext):
    if "NaN" in contents or "None" in contents:
        raise ValueError(f"{filename} contains a non-numeric placeholder")
    root = ET.fromstring(contents)
    width, height = (int(root.attrib[key]) for key in ("width", "height"))
    if root.tag != f"{{{NS}}}svg" or root.attrib["viewBox"] != f"0 0 {width} {height}":
        raise ValueError(f"{filename} has an invalid SVG root or viewBox")
    boxes = []
    problems = []
    for element in root.iter(f"{{{NS}}}text"):
        label = element.text
        x0, y0, x1, y1 = coretext.box(element)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            problems.append(f"out of bounds: {label!r} ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})")
        for left, top, right, bottom, other in boxes:
            if x0 < right and left < x1 and y0 < bottom and top < y1:
                problems.append(f"overlapping labels: {other!r} and {label!r}")
        boxes.append((x0, y0, x1, y1, label))
    if problems or not boxes:
        raise ValueError(f"{filename} failed CoreText verification:\n" + "\n".join(problems))
    return len(boxes)


FIGURES = {
    "kv_fig1_pareto.svg": pareto_figure,
    "kv_fig2_mechanistic.svg": mechanistic_figure,
    "kv_fig3_pruning.svg": pruning_figure,
    "kv_fig4_triton_speedup.svg": triton_figure,
}


def main():
    if platform != "darwin":
        raise SystemExit("macOS is required for CoreText layout verification.")
    coretext = CoreText()
    rendered = {filename: create().render() for filename, create in FIGURES.items()}
    for filename, contents in rendered.items():
        verify(contents, filename, coretext)
    for filename, contents in rendered.items():
        path = ROOT / "figures" / filename
        path.write_text(contents, encoding="utf-8")
        labels = verify(path.read_text(encoding="utf-8"), filename, coretext)
        print(f"{path.relative_to(ROOT)} · valid XML · {labels} CoreText label bounds checked")


if __name__ == "__main__":
    main()
