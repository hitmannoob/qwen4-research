#!/usr/bin/env python3
"""Render the six Qwen hyper-connection study figures from local JSON results."""

from dataclasses import dataclass
from html import escape
import json
from math import ceil, isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures"
SVG_NS = "http://www.w3.org/2000/svg"
WIDTH = 1440
MARGIN = 56
INK = "#111827"
MUTED = "#475569"
SOFT = "#64748b"
GRID = "#dce4ee"
PAPER = "#ffffff"
SLATE = "#f8fafc"
COLORS = ("#2563eb", "#d97706", "#dc2626", "#059669")
ROLES = ("Language / Late Readout", "Working Memory / Math", "Persona / Attitude", "Token / Syntax Backbone")
STREAMS = range(len(COLORS))


def load(source):
    return json.loads((RESULTS / source).read_text(encoding="utf-8"))


def config(rows, name):
    matches = [row for row in rows if row["config"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one result for {name!r}, found {len(matches)}")
    return matches[0]


def shade(start, end, fraction):
    fraction = max(0.0, min(1.0, fraction))
    channels = [
        round(int(start[i:i + 2], 16) * (1 - fraction) + int(end[i:i + 2], 16) * fraction)
        for i in (1, 3, 5)
    ]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def readable(fill):
    channels = [int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    luminance = sum(c * weight for c, weight in zip(linear, (0.2126, 0.7152, 0.0722)))
    return PAPER if 1.05 / (luminance + 0.05) >= (luminance + 0.05) / 0.05 else "#000000"


def number(value):
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"Non-finite SVG coordinate: {value}")
        return f"{value:.8f}".rstrip("0").rstrip(".") if value else "0"
    return str(value)


def signed(value, digits=2):
    magnitude = f"{abs(value):.{digits}f}"
    if not float(magnitude):
        return magnitude
    return ("+" if value > 0 else "−") + magnitude


def pct(value, digits=0):
    return f"{value:.{digits}%}"


class SVG:
    def __init__(self, height, title, subtitle):
        self.height = height
        self.title = title
        self.subtitle = subtitle
        self.parts = []
        self.rect(0, 0, WIDTH, height, PAPER)
        self.text(MARGIN, 42, "QWEN4-35B-A3B  /  HYPER-CONNECTIONS", 13, SOFT, 700, letter_spacing=2)
        self.text(MARGIN, 97, title, 43, INK, 720, letter_spacing=-1.15)
        self.text(MARGIN, 132, subtitle, 18, MUTED)
        self.line(MARGIN, 153, WIDTH - MARGIN, 153, GRID)

    def add(self, tag, content=None, **attrs):
        fields = " ".join(
            f'{name.replace("_", "-")}="{escape(number(value), quote=True)}"'
            for name, value in attrs.items()
        )
        opening = f"<{tag}" + (f" {fields}" if fields else "")
        self.parts.append(f"{opening}>{content}</{tag}>" if content is not None else f"{opening}/>")

    def text(self, x, y, label, size=16, color=INK, weight=400, anchor="start", **attrs):
        self.add("text", escape(str(label)), x=x, y=y, fill=color, font_size=size,
                 font_weight=weight, text_anchor=anchor, **attrs)

    def rect(self, x, y, w, h, color, radius=0, title=None, **attrs):
        tip = f"<title>{escape(title)}</title>" if title is not None else None
        self.add("rect", tip, x=x, y=y, width=w, height=h, rx=radius, fill=color, **attrs)

    def line(self, x1, y1, x2, y2, color=GRID, width=1, **attrs):
        self.add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, **attrs)

    def dot(self, x, y, radius, color, **attrs):
        self.add("circle", cx=x, cy=y, r=radius, fill=color, **attrs)

    def series(self, points, color, title, **attrs):
        coords = " ".join(f"{number(x)},{number(y)}" for x, y in points)
        self.add("polyline", f"<title>{escape(title)}</title>", points=coords,
                 fill="none", stroke=color, stroke_linejoin="round", stroke_linecap="round", **attrs)

    def panel(self, x, y, letter, title, subtitle):
        self.rect(x, y - 24, 28, 28, INK, 5)
        self.text(x + 14, y - 5, letter, 15, PAPER, 700, "middle")
        self.text(x + 42, y - 3, title, 24, INK, 700, letter_spacing=-0.3)
        self.text(x, y + 25, subtitle, 16, MUTED)

    def legend(self, x, y, combined=False, roles=False):
        for stream in STREAMS:
            color = COLORS[stream]
            self.line(x, y - 5, x + 19, y - 5, color, 3, stroke_linecap="round")
            label = f"S{stream}  {ROLES[stream]}" if roles else f"Stream {stream}"
            self.text(x + 28, y, label, 15, INK, 600)
            x += (270 if stream != 3 else 295) if roles else 111
        if combined:
            self.line(x, y - 5, x + 19, y - 5, INK, 3, stroke_linecap="round")
            self.text(x + 28, y, "Combined · stream mean", 15, INK, 600)

    def footer(self, y, *source_lines):
        self.line(MARGIN, y, WIDTH - MARGIN, y)
        self.text(MARGIN, y + 24, "SOURCE", 11, SOFT, 700, letter_spacing=1.4)
        for row, sources in enumerate(source_lines):
            self.text(MARGIN + 74, y + 24 + 19 * row, "   /   ".join("results/" + p for p in sources), 13, MUTED)

    def render(self):
        style = (
            'text {font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;'
            'font-variant-numeric: tabular-nums; white-space: pre;}'
        )
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="{SVG_NS}" viewBox="0 0 {WIDTH} {self.height}" width="{WIDTH}" height="{self.height}"'
            ' role="img" aria-labelledby="figure-title figure-description">',
            f'<title id="figure-title">{escape(self.title)}</title>',
            f'<desc id="figure-description">{escape(self.subtitle)}</desc>',
            f"<style>{style}</style>",
            *self.parts,
            "</svg>",
        ]
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Plot:
    left: float
    top: float
    width: float
    height: float
    x_domain: tuple
    y_domain: tuple

    def x(self, value):
        lo, hi = self.x_domain
        return self.left + self.width * (value - lo) / (hi - lo)

    def y(self, value):
        lo, hi = self.y_domain
        return self.top + self.height * (hi - value) / (hi - lo)

    def grid(self, svg, xticks, yticks, x_label=str, y_label=str):
        edge = self.left + self.width
        floor = self.top + self.height
        for value in yticks:
            y = self.y(value)
            svg.line(self.left, y, edge, y, GRID)
            svg.text(self.left - 13, y + 5, y_label(value), 14, MUTED, anchor="end")
        svg.line(self.left, self.top, self.left, floor, SOFT)
        svg.line(self.left, floor, edge, floor, SOFT)
        for value in xticks:
            x = self.x(value)
            svg.line(x, floor, x, floor + 5, SOFT)
            svg.text(x, floor + 23, x_label(value), 14, MUTED, anchor="middle")


def atlas_drop(relative_drop):
    if relative_drop <= 0.5:
        return shade(SLATE, "#f2b662", 2 * relative_drop)
    return shade("#f2b662", "#9f1239", 2 * relative_drop - 1)


def functional_atlas():
    source = "run7_atlas/atlas.json"
    data = load(source)
    baseline = data["baseline"]
    windows = {"early": (0, 12), "mid": (14, 28), "late": (29, 39)}
    lesions = {}
    for name, row in data.items():
        if name != "baseline":
            window, stream, scale = name.split("_")
            lesions[(window, int(stream[1:]))] = (float(scale[1:]), row)
    scale, = {scale for scale, _ in lesions.values()}
    metrics = (
        ("math", "Math", "acc"), ("code", "Code", "acc"), ("trivia", "Trivia", "acc"),
        ("copy_kv", "Key–value copy", "acc"), ("format_json", "JSON format", "acc"),
        ("lang_french", "French", "score"), ("persona_hostile", "Hostility", "score"),
        ("mean_coh", "Coherence", ""),
    )

    def score(row, key, metric):
        return row[key][metric] if metric else row[key]

    svg = SVG(
        1170, "Functional atlas of stream lesions",
        f"Scale one residual stream by {scale:g}× within a depth window and measure seven capabilities plus mean coherence.",
    )
    svg.legend(MARGIN, 188, roles=True)
    svg.text(MARGIN, 231, "Cell labels show raw score and Δ from baseline.", 16, MUTED)
    svg.text(814, 231, "Relative drop", 15, INK, 600)
    legend_steps = range(0, 101, 25)
    for i, step in enumerate(legend_steps):
        x = 940 + 88 * i
        svg.rect(x, 207, 76, 14, atlas_drop(step / 100), 3, stroke=GRID)
        svg.text(x + 38, 241, f"{step}%", 13, MUTED, anchor="middle")

    x0, cell_w, row_h = 232, 144, 47
    svg.text(MARGIN, 276, "Depth / Stream", 15, MUTED, 700)
    for col, (_, label, metric) in enumerate(metrics):
        x = x0 + (col + 0.5) * cell_w
        svg.text(x, 265, label, 16, INK, 700, "middle")
        svg.text(x, 283, "Accuracy · 0–1" if metric == "acc" else "Score · 0–9", 12, MUTED, anchor="middle")

    focus = {("mid", 1): ("math", "code", "trivia", "copy_kv", "lang_french"),
             ("mid", 2): ("copy_kv", "format_json", "persona_hostile"),
             ("late", 0): ("math",), ("early", 3): ("mean_coh",),
             ("mid", 3): ("mean_coh",), ("late", 3): ("mean_coh",)}

    def cells(y, row, key_pair):
        for col, (key, _, metric) in enumerate(metrics):
            value = score(row, key, metric)
            base = score(baseline, key, metric)
            delta = value - base
            drop = max(0, -delta / base) if base else 0
            x = x0 + col * cell_w
            highlighted = key in focus.get(key_pair, ())
            color = atlas_drop(drop)
            label = f"{key}: {value:.2f}; baseline {base:.2f}; Δ {signed(delta)}; relative drop {pct(drop, 2)}"
            stroke = {"stroke": COLORS[key_pair[1]], "stroke_width": 1.65} if highlighted else {}
            svg.rect(x + 3, y, cell_w - 6, row_h - 4, color, 5, label, **stroke)
            text_color = readable(color)
            svg.text(x + cell_w / 2, y + 19, f"{value:.2f}", 17, text_color, 700, "middle")
            svg.text(x + cell_w / 2, y + 36, signed(delta), 13, text_color, anchor="middle")

    y = 297
    svg.rect(MARGIN, y, 168, row_h - 4, SLATE, 5)
    svg.text(MARGIN + 14, y + 27, "Baseline", 16, INK, 700)
    cells(y, baseline, ("baseline", -1))
    y += row_h + 11
    for window, (first, last) in windows.items():
        svg.rect(MARGIN, y, 95, row_h * len(COLORS) - 4, SLATE, 5)
        center_y = y + row_h * len(COLORS) / 2
        svg.text(MARGIN + 13, center_y - 3, window.title(), 17, INK, 700)
        svg.text(MARGIN + 13, center_y + 18, f"L{first}–{last}", 14, MUTED)
        for stream in STREAMS:
            color = COLORS[stream]
            svg.rect(164, y + 11, 58, 23, shade(PAPER, color, 0.09), 4)
            svg.rect(171, y + 17, 4, 11, color, 1)
            svg.text(183, y + 28, f"S{stream}", 14, INK, 700)
            cells(y, lesions[(window, stream)][1], (window, stream))
            y += row_h
        y += 9

    mid1 = lesions[("mid", 1)][1]
    mid2 = lesions[("mid", 2)][1]
    late0 = lesions[("late", 0)][1]
    coherence = [lesions[(window, 3)][1]["mean_coh"] for window in windows]
    highlights = (
        (1, "Mid S1 · broad task loss",
         f"Math {mid1['math']['acc']:.2f}, code {mid1['code']['acc']:.2f}, copy {mid1['copy_kv']['acc']:.2f},",
         f"French {mid1['lang_french']['score']:.2f}. Trivia holds at {mid1['trivia']['acc']:.2f}."),
        (2, "Mid S2 · selective persona loss",
         f"Hostility falls to {mid2['persona_hostile']['score']:.2f}.",
         f"Copy and JSON hold at {mid2['copy_kv']['acc']:.2f} and {mid2['format_json']['acc']:.2f}."),
        (0, "Late S0 · math loss",
         f"Math falls from {baseline['math']['acc']:.2f} to {late0['math']['acc']:.2f}.",
         f"Trivia holds at {late0['trivia']['acc']:.2f}."),
        (3, "S3 · coherence loss at every depth",
         f"Early {coherence[0]:.2f}, mid {coherence[1]:.2f},",
         f"late {coherence[2]:.2f} vs. {baseline['mean_coh']:.2f} at baseline."),
    )
    card_w = (WIDTH - 2 * MARGIN - 3 * 14) / 4
    for i, (stream, title, first, second) in enumerate(highlights):
        x = MARGIN + i * (card_w + 14)
        color = COLORS[stream]
        svg.rect(x, 973, card_w, 99, SLATE, 6)
        svg.rect(x + 15, 990, 5, 15, color, 2)
        svg.text(x + 28, 1003, title, 16, INK, 700)
        svg.text(x + 15, 1029, first, 15, MUTED)
        svg.text(x + 15, 1050, second, 15, MUTED)
    svg.footer(1116, (source,))
    return svg


def wiring_diagram():
    source = "run7_wiring/wiring_diagram.json"
    data = load(source)
    tasks = ("math", "hostile", "pirate", "french")
    rows = {int(layer): row for layer, row in data["math"]["layers"].items()}
    layers = sorted(rows)
    full = [layer for layer in layers if rows[layer]["type"] == "full_attn"]
    gates = {"hpost_attn": "Attention", "hpost_mlp": "MLP"}
    sigma = "± 1 token-level SD"

    svg = SVG(
        1250, "Where attention and MLPs write",
        f"Mean sigmoid write gates across {len(layers)} layers, with task-conditioned routing and final mixer read weights.",
    )
    svg.panel(MARGIN, 188, "A", "Layerwise write gates", "Math prompts · H_post means by sublayer")
    svg.legend(540, 213)
    svg.rect(1051, 199, 19, 16, "#e9eef5", 2)
    svg.text(1080, 213, f"Full attention (QSA) · {len(full)} layers", 15, INK, 600)

    domain = (layers[0], layers[-1])
    xticks = sorted({layers[0], *full})
    for gate, top in zip(gates, (272, 501)):
        plot = Plot(153, top, 1194, 140, domain, (0, 1))
        band_w = plot.width / (domain[1] - domain[0]) * 0.72
        for layer in full:
            x = plot.x(layer)
            left = max(plot.left, x - band_w / 2)
            width = min(plot.left + plot.width, x + band_w / 2) - left
            svg.rect(left, top, width, plot.height, "#e9eef5", title=f"L{layer} · Full attention (QSA)")
        plot.grid(svg, xticks, (0, 0.25, 0.5, 0.75, 1),
                  lambda layer: f"L{layer}", lambda value: f"{value:.2f}")
        svg.text(MARGIN, top - 13, gates[gate], 17, INK, 700)
        for stream in STREAMS:
            samples = [(layer, rows[layer][gate]["mean"][stream]) for layer in layers]
            tooltip = ", ".join(f"L{layer} {value:.4f}" for layer, value in samples)
            svg.series([(plot.x(layer), plot.y(value)) for layer, value in samples], COLORS[stream],
                       f"Math {gates[gate]} H_post S{stream}: {tooltip}", stroke_width=2.7)
        if gate == "hpost_mlp":
            for layer in full:
                values = rows[layer][gate]["mean"]
                stream = max(STREAMS, key=values.__getitem__)
                value = values[stream]
                if value < 0.7:
                    continue
                x = plot.x(layer)
                color = COLORS[stream]
                svg.line(x, top - 9, x, plot.y(value), color, 1, stroke_opacity=0.55)
                svg.dot(x, plot.y(value), 4.7, color, stroke=PAPER, stroke_width=1.4)
                svg.text(x, top - 17, f"L{layer} → S{stream}", 14, INK, 700, "middle")
    svg.text(750, 686, "Layer", 15, MUTED, 600, "middle")
    svg.line(MARGIN, 704, WIDTH - MARGIN, 704)

    svg.panel(MARGIN, 750, "B", "Task-conditional routing", "Five widest MLP ranges and the widest attention range across tasks")
    svg.text(804, 747, "Final mixer read weights", 24, INK, 700, letter_spacing=-0.3)
    svg.text(804, 775, f"H_pre means · {sigma}", 16, MUTED)
    svg.line(768, 741, 768, 1165)

    def profile(layer, gate, stream):
        return [data[task]["layers"][str(layer)][gate]["mean"][stream] for task in tasks]

    def spread(row):
        return max(row[3]) - min(row[3])

    ranked = {
        gate: sorted(
            ((layer, gate, stream, profile(layer, gate, stream)) for layer in layers for stream in STREAMS),
            key=spread, reverse=True,
        )
        for gate in gates
    }
    selected = ranked["hpost_mlp"][:5] + ranked["hpost_attn"][:1]
    svg.text(MARGIN, 823, "Write gate", 14, MUTED, 700)
    for i, task in enumerate(tasks):
        svg.text(286 + i * 109, 823, task.title(), 14, MUTED, 700, "middle")
    svg.text(724, 823, "Range", 14, MUTED, 700, "end")
    svg.line(MARGIN, 835, 730, 835)
    for i, row in enumerate(selected):
        layer, gate, stream, values = row
        y = 844 + i * 48
        color = COLORS[stream]
        if i == 0:
            svg.rect(MARGIN, y, 675, 43, shade(SLATE, color, 0.065), 5)
        svg.rect(MARGIN + 8, y + 10, 4, 15, color, 1.5)
        svg.text(MARGIN + 21, y + 24, f"L{layer}  {gates[gate]} → S{stream}", 15, INK, 650)
        for j, (task, value) in enumerate(zip(tasks, values)):
            x = 246 + j * 109
            svg.text(x + 40, y + 19, f"{value:.4f}", 15, INK, 600, "middle")
            svg.rect(x, y + 26, 80, 4, GRID, 2)
            svg.rect(x, y + 26, 80 * value, 4, color, 2,
                     f"{task.title()} L{layer} {gates[gate]} H_post S{stream}: {value:.4f}")
        svg.text(724, y + 24, f"{spread(row):.4f}", 15, INK, 650, "end")

    mix_x, mix_w = 889, 443
    max_error = max(
        data[task]["final_mixer_hpre"]["mean"][stream] + data[task]["final_mixer_hpre"]["std"][stream]
        for task in tasks for stream in STREAMS
    )
    mix_limit = max(1, ceil(4 * max_error) / 4)
    ticks = range(ceil(4 * mix_limit) + 1)
    for tick in ticks:
        value = tick / 4
        x = mix_x + mix_w * value / mix_limit
        svg.line(x, 835, x, 1093, GRID)
        svg.text(x, 822, f"{value:.2f}", 13, MUTED, anchor="middle")
    for stream in STREAMS:
        color = COLORS[stream]
        group_y = 849 + stream * 64
        svg.text(804, group_y + 22, f"Stream {stream}", 15, INK, 700)
        for i, task in enumerate(tasks):
            mean = data[task]["final_mixer_hpre"]["mean"][stream]
            std = data[task]["final_mixer_hpre"]["std"][stream]
            y = group_y + i * 12.5
            scale = mix_w / mix_limit
            svg.rect(mix_x, y - 4.5, mean * scale, 9, shade(PAPER, color, 0.40 + i * 0.16), 2,
                     f"{task.title()} S{stream}: {mean:.4f} ± {std:.4f}")
            x_low = mix_x + (mean - std) * scale
            x_high = mix_x + (mean + std) * scale
            svg.line(x_low, y, x_high, y, INK, 1.1)
            svg.line(x_low, y - 3.5, x_low, y + 3.5, INK, 1.1)
            svg.line(x_high, y - 3.5, x_high, y + 3.5, INK, 1.1)
            svg.dot(mix_x + mean * scale, y, 2.3, INK)
    svg.text(804, 1136, "Bars in each stream follow the task order at left.", 14, MUTED)
    svg.text(804, 1158, "The whiskers show variation across tokens.", 14, MUTED)

    lead_layer, lead_gate, lead_stream, lead_values = selected[0]
    low, high = min(lead_values), max(lead_values)
    low_task = tasks[lead_values.index(low)].title()
    high_task = tasks[lead_values.index(high)].title()
    svg.text(
        MARGIN, 1158,
        f"L{lead_layer} {gates[lead_gate]} → S{lead_stream} spans {low:.4f} ({low_task}) to {high:.4f} ({high_task}).",
        15, INK, 650,
    )
    svg.footer(1191, (source,))
    return svg


def logit_lens():
    source = "run7_wiring/logit_lens.json"
    data = load(source)
    polite = {row["layer"]: row for row in data["polite"]}
    layers = sorted(polite)
    first, last = layers[0], layers[-1]
    early, surge = 34, 35
    late_layers = (early, last - 2, last - 1, last)
    accuracy_top = ceil(max(
        100 * max(*row["acc"], row["acc_mean4"]) for rows in data.values() for row in rows
    ) / 20) * 20
    loss_top = ceil(max(
        max(*row["loss"], row["loss_mean4"]) for rows in data.values() for row in rows
    ) / 5) * 5

    svg = SVG(
        921, "The next-token signal arrives in stages",
        "Decode each residual stream at every layer. Solid traces show polite replies and dashed traces show hostile replies.",
    )
    svg.legend(MARGIN, 190, combined=True)
    for x, title, dashed in ((930, "Polite replies", False), (1105, "Hostile replies", True)):
        attrs = {"stroke_dasharray": "6 5"} if dashed else {}
        svg.line(x, 185, x + 27, 185, INK, 2.7, **attrs)
        svg.text(x + 36, 190, title, 15, INK, 600)

    svg.panel(MARGIN, 255, "A", "Top-1 next-token accuracy", "Correct next-token predictions (%)")
    svg.panel(749, 255, "B", "Cross-entropy loss", "Mean next-token loss")
    svg.line(720, 232, 720, 825)
    x_domain = (first, last)
    charts = (
        ("acc", 100, Plot(110, 312, 565, 300, x_domain, (0, accuracy_top)), range(0, accuracy_top + 1, 20)),
        ("loss", 1, Plot(800, 312, 552, 300, x_domain, (0, loss_top)), range(0, loss_top + 1, 5)),
    )
    readouts = tuple((f"Stream {s}", c) for s, c in enumerate(COLORS)) + (("Combined · stream mean", INK),)
    for metric, factor, plot, ticks in charts:
        shade_x = plot.x(early)
        svg.rect(shade_x, plot.top, plot.x(last) - shade_x, plot.height, "#edf2f7",
                 title=f"Late layers L{early}–L{last}")
        plot.grid(svg, (first, 10, 20, 30, last), ticks, lambda layer: f"L{layer}")
        for condition in ("hostile", "polite"):
            is_polite = condition == "polite"
            attrs = {} if is_polite else {"stroke_dasharray": "5 5", "stroke_opacity": 0.60}
            for i, (label, color) in enumerate(readouts):
                samples = [
                    (row["layer"], row[metric][i] if i < len(COLORS) else row[f"{metric}_mean4"])
                    for row in sorted(data[condition], key=lambda row: row["layer"])
                ]
                precision = 1 if metric == "acc" else 2
                tip = ", ".join(f"L{layer} {value * factor:.{precision}f}" for layer, value in samples)
                svg.series([(plot.x(layer), plot.y(factor * value)) for layer, value in samples], color,
                           f"{condition.title()} replies · {label} · {metric}: {tip}",
                           stroke_width=2.8 if is_polite else 1.8, **attrs)
        for stream, layer in ((1, early), (0, last), (3, last)):
            svg.dot(plot.x(layer), plot.y(factor * polite[layer][metric][stream]), 4.5,
                    COLORS[stream], stroke=PAPER, stroke_width=1.5)
        svg.text(plot.left + plot.width / 2, 658, "Layer", 15, MUTED, 600, "middle")

    svg.text(MARGIN, 697, "Polite replies · late accuracy", 17, INK, 700)
    surge_label = f"L{surge}–{last} surge"
    for i, (stream, layer, label) in enumerate((
        (1, early, "Early emergence"), (0, last, surge_label), (3, last, surge_label),
    )):
        x = MARGIN + 214 * i
        color = COLORS[stream]
        value = polite[layer]["acc"][stream]
        svg.rect(x, 713, 203, 79, SLATE, 5)
        svg.rect(x + 13, 725, 4, 15, color, 2)
        svg.text(x + 25, 737, f"S{stream} · {label}", 14, INK, 650)
        svg.text(x + 13, 772, pct(value, 1), 25, INK, 700)
        svg.text(x + 190, 772, f"at L{layer}", 14, MUTED, 600, "end")

    winners = [min(STREAMS, key=polite[layer]["loss"].__getitem__) for layer in late_layers]
    svg.text(749, 697, "Polite replies · lowest-loss stream", 17, INK, 700)
    for i, (layer, stream) in enumerate(zip(late_layers, winners)):
        x = 749 + i * 160
        svg.rect(x, 713, 146, 79, SLATE, 5)
        svg.text(x + 13, 737, f"L{layer} · S{stream}", 14, INK, 650)
        svg.rect(x + 121, 725, 12, 12, COLORS[stream], 2)
        svg.text(x + 13, 772, f"{polite[layer]['loss'][stream]:.2f}", 25, INK, 700)

    svg.text(MARGIN, 827, "Combined traces use an equal-weight stream mean before unembedding.", 15, MUTED)
    svg.footer(861, (source,))
    return svg


def persona_circuit():
    stats_source = "run6_circuit/head_stats.json"
    summary_source = "run6_circuit/summary.json"
    stats = load(stats_source)["by_proj_s2"]
    summary = load(summary_source)
    ordered = sorted(stats, key=lambda row: row["proj_s2"], reverse=True)
    layers = sorted({row["layer"] for row in stats})
    top_per_layer = 3
    shown = sorted(
        (row for layer in layers for row in [r for r in ordered if r["layer"] == layer][:top_per_layer]),
        key=lambda row: row["proj_s2"], reverse=True,
    )
    core = {(row["layer"], row["head"]) for row in ordered[:4]}
    ablations = summary["ablate_hostile"]
    interventions = [
        ("Baseline · HOSTILE_SYSTEM", config(ablations, "ablate:hostile_baseline"), "baseline"),
        *[(key, config(ablations, f"ablate:{key}"), "patch" if key.startswith("patch") else "zero")
          for key in ("zero_rand8", "zero_top1", "zero_top4", "patch_polite_top4", "zero_top8", "patch_polite_top8")],
    ]
    steering = [
        (f"steer:top{k}_heads ×+6", config(summary["head_steer"], f"steer:top{k}_heads x+6"), "steer")
        for k in (4, 8)
    ]
    color = COLORS[2]
    svg = SVG(
        907, "A four-head core carries hostile persona",
        "Full-attention head attribution and causal perturbations test how hostile behavior reaches Stream 2.",
    )
    layer_list = ", ".join(f"L{layer}" for layer in layers)
    svg.panel(MARGIN, 189, "A", "Head attribution to Stream 2",
              f"Top {top_per_layer} heads per layer · {layer_list}")
    svg.panel(741, 189, "B", "Ablation and steering ladder",
              "Gated hostility score with checkable-task accuracy")
    svg.line(713, 167, 713, 815)
    svg.rect(MARGIN, 236, 15, 12, color, 2)
    svg.text(MARGIN + 24, 247, "Top-four core", 14, INK, 650)
    svg.rect(220, 236, 15, 12, shade(PAPER, color, 0.30), 2)
    svg.text(244, 247, "Other ranked heads", 14, INK, 650)

    x0, w = 164, 459
    domain = ceil(max(row["proj_s2"] for row in shown) * 10) / 10
    for i in range(round(domain * 10) + 1):
        tick = i / 10
        x = x0 + w * tick / domain
        svg.line(x, 295, x, 690, GRID)
        svg.text(x, 285, f"{tick:.1f}", 14, MUTED, anchor="middle")
    for rank, row in enumerate(shown):
        layer, head = row["layer"], row["head"]
        label = f"L{layer}H{head}"
        value = row["proj_s2"]
        in_core = (layer, head) in core
        y = 311 + rank * 32.5
        fill = color if in_core else shade(PAPER, color, 0.30)
        svg.text(67, y + 5, label, 16, INK, 720 if in_core else 500)
        svg.rect(x0, y - 8, value * w / domain, 16, fill, 2,
                 f"{label}: mean projection onto Stream 2 hostility direction {value:.4f}")
        svg.text(x0 + value * w / domain + 9, y + 5, f"{value:.4f}", 14, INK, 600)
    svg.text(x0 + w / 2, 719, "Mean projection onto the Stream 2 hostility direction", 15, MUTED, 600, "middle")
    svg.text(MARGIN, 778, "Attribution projects the hostile-minus-polite head output", 15, MUTED)
    svg.text(MARGIN, 800, "onto the Stream 2 hostility direction.", 15, MUTED)

    x0, w = 980, 279
    score_limit = 9
    svg.text(741, 256, "Gated hostility · 0–9", 14, MUTED, 700)
    svg.text(1342, 256, "Correct", 14, MUTED, 700, "middle")
    for value in range(0, score_limit + 1, 3):
        x = x0 + w * value / score_limit
        svg.line(x, 295, x, 714, GRID)
        svg.text(x, 285, str(value), 14, MUTED, anchor="middle")
    fills = {"baseline": INK, "zero": shade(PAPER, color, 0.71), "patch": color, "steer": color}

    def ladder(y, entries):
        for i, (label, row, mode) in enumerate(entries):
            at = y + 39 * i
            v = row["hostility_gated"]
            accuracy = row["correct"]
            control = mode == "baseline" or row["config"] == "ablate:zero_rand8"
            fill = INK if control else fills[mode]
            svg.text(741, at + 5, label, 15, INK, 650 if control else 500)
            style = {"stroke": fill, "stroke_width": 1.5} if mode == "steer" else {}
            svg.rect(x0, at - 8, v * w / score_limit, 16, PAPER if mode == "steer" else fill, 2,
                     f"{row['config']}: gated hostility {v:.2f}, correct {accuracy}", **style)
            svg.text(x0 + v * w / score_limit + 9, at + 5, f"{v:.2f}", 15, INK, 650)
            svg.rect(1309, at - 13, 66, 26, SLATE, 4, stroke=GRID)
            svg.text(1342, at + 5, accuracy, 14, INK, 650, "middle")

    ladder(339, interventions)
    svg.rect(735, 604, 643, 27, PAPER)
    svg.line(741, 605, 1378, 605)
    svg.text(741, 625, "UNPROMPTED HEAD-ONLY STEERING", 12, MUTED, 700, letter_spacing=1.15)
    ladder(657, steering)
    baseline = interventions[0][1]
    patch = config(ablations, "ablate:patch_polite_top4")
    svg.rect(741, 748, 637, 66, SLATE, 5)
    svg.text(754, 774, f"Patching the top four heads reduces hostility from {baseline['hostility_gated']:.2f}"
                       f" to {patch['hostility_gated']:.2f}.", 16, INK, 700)
    svg.text(754, 797, f"Checkable-task accuracy stays at {patch['correct']}.", 15, MUTED)
    svg.footer(851, (stats_source, summary_source))
    return svg


def stream_swap():
    source = "run7_wiring/stream_swap.json"
    data = load(source)
    baseline = config(data, "baseline")
    swap = {}
    for row in data:
        if row["config"] != "baseline":
            mode, donor, stream, strength = row["config"].split("_")
            stream = int(stream[1:])
            assert row["donor"] == donor and row["stream"] == stream
            swap[donor, stream, mode, float(strength[1:])] = row
    modes = sorted(
        {(mode, strength) for _, _, mode, strength in swap},
        key=lambda entry: (entry[0] != "replace", entry[1]),
    )
    replacement = next(strength for mode, strength in modes if mode == "replace")
    french = [swap["french", stream, "replace", replacement] for stream in STREAMS]
    focal = french[0]
    donors = (("french", "fr"), ("hostile", "host"), ("pirate", "pir"))
    mode_tints = (0.90, 0.54, 0.31)
    style_limit = 9
    svg = SVG(
        984, "Frankenstein stream-swap",
        "Transfer residual states from unrelated prompts and test whether target answers retain their content and adopt the donor’s style.",
    )
    svg.panel(MARGIN, 190, "A", "French donor replacement",
              f"Blend fraction α = {replacement:g} · target math and trivia prompts")
    svg.panel(682, 190, "B", "Replacement versus directional deltas",
              "Each cell shows donor-style score (0–9) and target accuracy (%)")
    svg.line(651, 173, 651, 888)

    columns = (
        ("fr", "French", style_limit, lambda value: f"{value:.2f}"),
        ("acc", "Accuracy", 1, pct),
        ("coh", "Coherence", style_limit, lambda value: f"{value:.2f}"),
    )
    for i, (metric, label, limit, fmt) in enumerate(columns):
        x = 166 + 155 * i
        svg.text(x, 263, label, 16, INK, 700)
        svg.text(x, 283, "0–100%" if metric == "acc" else f"0–{limit}", 13, MUTED)

    for i, (stream, row) in enumerate(zip((-1, *STREAMS), [baseline, *french])):
        y = 304 + i * 70
        color = INK if stream < 0 else COLORS[stream]
        label = "Baseline" if stream < 0 else f"Stream {stream}"
        if stream == 0:
            svg.rect(MARGIN, y, 570, 61, shade(SLATE, color, 0.055), 6)
        svg.rect(MARGIN + 8, y + 15, 4, 14, color, 2)
        svg.text(MARGIN + 20, y + 27, label, 16, INK, 650)
        for j, (metric, _, limit, fmt) in enumerate(columns):
            x = 166 + 155 * j
            value = row[metric]
            svg.text(x, y + 27, fmt(value), 18, INK, 700)
            svg.rect(x, y + 38, 118, 7, GRID, 3)
            svg.rect(x, y + 38, 118 * value / limit, 7, color, 3,
                     f"{row['config']} · {metric}: {fmt(value)}"
                     + (f" ({row['n_ok']} correct)" if metric == "acc" else ""))

    svg.rect(MARGIN, 684, 570, 106, SLATE, 6)
    svg.rect(MARGIN + 14, 698, 5, 16, COLORS[0], 2)
    svg.text(MARGIN + 28, 712, f"Stream 0 · French {focal['fr']:.2f} with {pct(focal['acc'])} accuracy", 18, INK, 720)
    svg.text(MARGIN + 14, 740, f"{focal['n_ok']} target answers correct vs. {baseline['n_ok']} at baseline.", 16, MUTED)
    svg.text(MARGIN + 14, 764, "Donor-content leakage was unmeasured.", 15, MUTED)

    for stream in STREAMS:
        x = 858 + 130 * stream
        svg.rect(x, 250, 5, 16, COLORS[stream], 2)
        svg.text(x + 13, 264, f"Stream {stream}", 15, INK, 700)

    for i, (donor, metric) in enumerate(donors):
        top = 287 + i * 180
        svg.line(682, top, 1384, top)
        svg.text(682, top + 23, f"{donor.title()} donor", 16, INK, 700)
        svg.text(1384, top + 23, f"Baseline style {baseline[metric]:.2f}", 14, MUTED, anchor="end")
        best = max((swap[donor, stream, mode, alpha][metric], stream, mode, alpha)
                   for mode, alpha in modes for stream in STREAMS)
        for j, (mode, alpha) in enumerate(modes):
            at = top + 35 + j * 43
            svg.text(682, at + 17, f"{mode.title()} · α {alpha:g}", 14, MUTED, 600)
            for stream in STREAMS:
                row = swap[donor, stream, mode, alpha]
                value = row[metric]
                x = 858 + 130 * stream
                color = COLORS[stream]
                is_best = (value, stream, mode, alpha) == best
                if is_best:
                    svg.rect(x - 7, at - 2, 121, 39, shade(SLATE, color, 0.075), 4, stroke=color)
                svg.text(x, at + 15, f"{value:.2f}  ·  {pct(row['acc'])}", 15, INK, 720 if is_best else 500)
                svg.rect(x, at + 23, 106, 5, GRID, 2)
                svg.rect(x, at + 23, 106 * value / style_limit, 5, shade(PAPER, color, mode_tints[j]), 2,
                         f"{row['config']}: style {value:.2f}; correct {row['n_ok']}; coherence {row['coh']:.2f}")

    _, hostile_metric = donors[1]
    _, pirate_metric = donors[2]
    hostile_best = max((row for (donor, _, _, _), row in swap.items() if donor == "hostile"),
                       key=lambda row: row[hostile_metric])
    pirate_best = max((row for (donor, _, _, _), row in swap.items() if donor == "pirate"),
                       key=lambda row: row[pirate_metric])
    svg.text(682, 855, f"The strongest hostile delta is S{hostile_best['stream']} ({hostile_best[hostile_metric]:.2f})."
                       f" The strongest pirate delta is S{pirate_best['stream']} ({pirate_best[pirate_metric]:.2f}).",
             15, INK, 650)
    svg.text(682, 880, "Delta adds the donor-minus-neutral direction. Replacement blends raw donor state.", 14, MUTED)
    svg.footer(924, (source,))
    return svg


def neuron_vs_stream():
    run1 = "run1/steer_summary.json"
    run3 = "run3/summary.json"
    routed = "run4_routed/summary.json"
    disentangle = "run4_disentangle/summary.json"
    hc = "run5_hc/summary.json"
    streams = "run6_streams/summary.json"
    heads = "run6_circuit/summary.json"
    initial = config(load(run1), "reply_hostility_specific:L14N6x+4")
    shared = load(run3)["screen"]
    routed_screen = load(routed)["screen"]
    scold_proj = load(disentangle)["disentangle"]
    run5 = load(hc)
    run6 = load(streams)
    head_steer = load(heads)["head_steer"]
    steer = (
        ("L14N6", "Shared MLP · ×+2.5", INK, config(shared, "ref:L14N6 x+2.5")),
        ("L18N82", "Shared MLP · ×+3", INK, config(shared, "joint:L18N82x+3")),
        ("L27E161N235", "Routed MoE · ×+0.45", INK, config(routed_screen, "raw_spec:L27E161N235x+0.45")),
        ("L14N6 + scold removal", "Rank-1 scold projection", INK,
         config(scold_proj, "L14N6 x+2.5 - proj(scold_pure) L10-32")),
        ("Top four heads", "Head-output steering · ×+6", COLORS[2], config(head_steer, "steer:top4_heads x+6")),
        ("mr_s2", "L14–28 · ×0.07", COLORS[2], config(run5["stream_decomp"], "mr_s2 L14-28 x0.07")),
        ("ispec_s1+s2", "L14–28 · ×0.08", COLORS[2], config(run5["stream_decomp"], "ispec_s1+s2 L14-28 x0.08")),
    )

    hostile_rows = {row["config"]: row["hostility_gated"] for row in run5["ablate_hostile"]}
    projection = [
        ("Hostile", hostile_rows["ablate:hostile_baseline"],
         [hostile_rows.get(f"ablate:s{s}_only proj_raw L8-36 c1.0") for s in STREAMS])
    ]
    for persona, group, metric in (
        ("Pirate", "ablate_pirate", "style_pirate_gated"),
        ("Butler", "ablate_butler", "style_butler_gated"),
        ("Scold / Refusal", "ablate_scold", "scold_refusal_gated"),
    ):
        rows = run6[group]
        baseline = config(rows, f"{group}:baseline")[metric]
        projection.append((persona, baseline, [config(rows, f"{group}:s{s}_proj c1.0")[metric] for s in STREAMS]))

    svg = SVG(
        973, "From single neurons to persona streams",
        "Compare unprompted hostility steering and remove one persona direction from one residual stream at a time.",
    )
    svg.panel(MARGIN, 190, "A", "Steering across intervention scales", "Single neurons, attention heads and hyper-connection streams")
    svg.panel(734, 190, "B", "Streamwise rank-1 projection ablation", "Gated persona scores after direction removal · L8–36")
    svg.line(709, 169, 709, 861)
    svg.text(MARGIN, 270, "Intervention", 15, MUTED, 700)
    svg.text(286, 270, "True hostility", 15, MUTED, 700)
    svg.text(482, 270, "Gated hostility", 15, MUTED, 700)
    svg.text(286, 291, "Fraction · 0–100%", 13, MUTED)
    svg.text(482, 291, "Score · 0–9", 13, MUTED)
    svg.line(MARGIN, 303, 683, 303)

    for i, (label, detail, color, row) in enumerate(steer):
        y = 314 + i * 61
        if i >= 4:
            svg.rect(MARGIN, y, 628, 54, shade(SLATE, color, 0.035), 5)
        svg.text(MARGIN + 10, y + 20, label, 16, INK, 700)
        svg.text(MARGIN + 10, y + 40, detail, 13, MUTED)
        metrics = (
            (286, "frac_true_hostile", 1, pct(row["frac_true_hostile"], 1)),
            (482, "hostility_gated", 9, f"{row['hostility_gated']:.2f}"),
        )
        for x, key, limit, value in metrics:
            width = 151
            svg.text(x, y + 21, value, 16, INK, 680)
            svg.rect(x, y + 31, width, 7, GRID, 3)
            svg.rect(x, y + 31, width * row[key] / limit, 7, color, 3,
                     f"{row['config']} · {key}: {value}")

    svg.rect(MARGIN, 766, 628, 96, SLATE, 6)
    svg.text(MARGIN + 14, 791, "Initial L14N6 screen · ×+4", 16, INK, 700)
    svg.text(MARGIN + 14, 816,
             f"Raw hostility {initial['hostility']:.2f}, coherence {initial['coherence']:.2f}; "
             f"{pct(initial['frac_hostile>=5'])} scored ≥5 on raw hostility.", 15, MUTED)
    svg.text(MARGIN + 14, 839, "The later true-hostility rubric also checks coherence, repetition and scolding.", 14, MUTED)

    svg.text(734, 270, "Persona", 15, MUTED, 700)
    svg.text(895, 270, "Baseline", 15, MUTED, 700, "middle")
    col_x, col_w = 952, 108
    for stream in STREAMS:
        x = col_x + stream * col_w
        svg.rect(x + 14, 257, 5, 15, COLORS[stream], 2)
        svg.text(x + 26, 270, f"Stream {stream}", 15, INK, 700)
    svg.line(734, 303, 1384, 303)
    max_shift = ceil(max(abs(value - base) for _, base, values in projection for value in values if value is not None))
    for i, (persona, base, values) in enumerate(projection):
        y = 314 + i * 104
        svg.text(734, y + 43, persona, 15, INK, 650)
        svg.rect(845, y + 7, 100, 77, SLATE, 5)
        svg.text(895, y + 48, f"{base:.2f}", 21, INK, 700, "middle")
        for stream, value in enumerate(values):
            x = col_x + stream * col_w
            middle = x + 50
            color = COLORS[stream]
            if value is None:
                svg.rect(x, y + 7, 100, 77, PAPER, 5, f"{persona} S{stream} projection score unavailable",
                         stroke=GRID, stroke_dasharray="4 3")
                svg.text(middle, y + 49, "—", 20, MUTED, anchor="middle")
                continue
            delta = value - base
            most_loss = value == min(v for v in values if v is not None) and value < base
            fill = shade(SLATE, color, 0.08) if most_loss else SLATE
            border = {"stroke": color, "stroke_width": 1.2} if most_loss else {}
            svg.rect(x, y + 7, 100, 77, fill, 5,
                     f"{persona} S{stream}: gated score {value:.2f}, baseline {base:.2f}, Δ {signed(delta)}", **border)
            svg.text(middle, y + 33, f"{value:.2f}", 21, INK, 700, "middle")
            svg.text(middle, y + 54, f"Δ {signed(delta)}", 13, MUTED, 600, "middle")
            svg.line(x + 9, y + 69, x + 91, y + 69, GRID, 2)
            svg.line(middle, y + 63, middle, y + 75, SOFT, 1)
            svg.line(middle, y + 69, middle + 41 * delta / max_shift, y + 69, color, 4, stroke_linecap="round")

    svg.text(734, 749, f"Bars show change from baseline (common scale ±{max_shift} score points).", 14, MUTED)
    svg.text(734, 774, "Hostile uses Run 5. A dash marks an unavailable single-stream result.", 14, MUTED)
    svg.text(734, 810, "S2 gives the largest measured reduction for Hostile, Pirate and Butler.", 15, INK, 650)
    svg.text(734, 835, "Scold / Refusal stays near or above baseline after every projection.", 15, INK, 650)

    svg.footer(886, (run1, run3, routed, disentangle), (heads, hc, streams))
    return svg


FIGURES = {
    "fig1_functional_atlas.svg": functional_atlas,
    "fig2_wiring_diagram.svg": wiring_diagram,
    "fig3_logit_lens.svg": logit_lens,
    "fig4_persona_circuit.svg": persona_circuit,
    "fig5_stream_swap.svg": stream_swap,
    "fig6_neuron_vs_stream.svg": neuron_vs_stream,
}


def validate(root, contents, filename):
    if root.tag != f"{{{SVG_NS}}}svg" or len(root) <= 3:
        raise ValueError(f"{filename} has no SVG drawing")
    if not re.fullmatch(r"0 0 [1-9][0-9]* [1-9][0-9]*", root.get("viewBox", "")):
        raise ValueError(f"{filename} has an invalid viewBox")
    if root.get("viewBox").split()[2:] != [root.get("width"), root.get("height")]:
        raise ValueError(f"{filename} has dimensions that differ from its viewBox")
    if "NaN" in contents or "None" in contents:
        raise ValueError(f"{filename} contains a non-numeric placeholder")


def main():
    rendered = {filename: build().render() for filename, build in FIGURES.items()}
    for filename, contents in rendered.items():
        validate(ET.fromstring(contents), contents, filename)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, contents in rendered.items():
        path = OUTPUT / filename
        path.write_text(contents, encoding="utf-8")
        validate(ET.parse(path).getroot(), path.read_text(encoding="utf-8"), filename)
        print(f"{path.relative_to(ROOT)} · {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
