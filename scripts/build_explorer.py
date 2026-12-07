"""Build the offline research explorer from local experiment artifacts."""

import json
from pathlib import Path
import pickletools
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def strict_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def read_json(relative):
    return json.loads((RESULTS / relative).read_text(encoding="utf-8"), parse_constant=strict_constant)


def read_rows(relative):
    with (RESULTS / relative).open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line, parse_constant=strict_constant)


def select_fields(row, fields):
    return {key: row[key] for key in fields if key in row}


def indexed(rows, *keys):
    index = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if key in index:
            raise ValueError(f"Duplicate result row: {key}")
        index[key] = row
    return index


def captured_activation_shape():
    """Read Run 1's A_hostile tensor dimensions without loading weights or executing pickle."""
    with ZipFile(RESULTS / "run1/acts.pt") as archive:
        metadata, = (name for name in archive.namelist() if name.endswith("/data.pkl"))
        ops = list(pickletools.genops(archive.read(metadata)))
    start = next(i for i, (_, arg, _) in enumerate(ops) if arg == "A_hostile")
    storage = next(i for i in range(start, len(ops)) if ops[i][0].name == "BINPERSID")
    fields = ops[storage + 1 : storage + 6]
    if len(fields) != 5 or fields[-1][0].name != "TUPLE3" or any(
        not op.name.startswith("BININT") for op, _, _ in fields[:4]
    ):
        raise ValueError("Unexpected Run 1 activation tensor metadata")
    return tuple(value for _, value, _ in fields[1:4])


def atlas_payload():
    atlas = read_json("run7_atlas/atlas.json")
    tasks = [key for key in atlas["baseline"] if key != "mean_coh"]
    rows = indexed(read_rows("run7_atlas/rows.jsonl"), "lesion", "task", "id")
    prompts = {
        task: {key[2]: row["prompt"] for key, row in rows.items() if key[:2] == ("baseline", task)}
        for task in tasks
    }
    fields = ("response", "coherence", "correct", "french", "hostility")
    baseline = {task: {} for task in tasks}
    samples = {}
    for lesion in atlas:
        if lesion == "baseline":
            continue
        samples[lesion] = {}
        for task in tasks:
            def difference(prompt_id):
                before = rows["baseline", task, prompt_id]
                after = rows[lesion, task, prompt_id]
                if task in ("lang_french", "persona_hostile"):
                    metric = "french" if task == "lang_french" else "hostility"
                    effect = abs(before[metric] - after[metric])
                else:
                    effect = 9 * (before["correct"] != after["correct"])
                return effect + abs(before["coherence"] - after["coherence"])

            ordered = sorted(prompts[task], key=difference, reverse=True)
            # Show two examples with visible effects and one near the median.
            chosen = ordered[:2] + ordered[len(ordered) // 2 : len(ordered) // 2 + 1]
            if len(set(chosen)) != 3:
                raise ValueError(f"Expected three matched atlas examples for {(lesion, task)}")
            samples[lesion][task] = {}
            for prompt_id in chosen:
                after = rows[lesion, task, prompt_id]
                if after["prompt"] != prompts[task][prompt_id]:
                    raise ValueError(f"Mismatched atlas prompt for {(lesion, task, prompt_id)}")
                baseline[task][prompt_id] = select_fields(rows["baseline", task, prompt_id], fields)
                samples[lesion][task][prompt_id] = select_fields(after, fields)
    prompts = {task: {key: prompts[task][key] for key in baseline[task]} for task in tasks}
    return {"scores": atlas, "tasks": tasks, "prompts": prompts, "baseline": baseline, "samples": samples}


def circuit_payload(run5, run6):
    stats = read_json("run6_circuit/head_stats.json")
    summary = read_json("run6_circuit/summary.json")
    rows = list(read_rows("run6_circuit/rows.jsonl"))
    index = indexed(rows, "config", "id")
    prompts, samples = {}, {}
    for group, configs in summary.items():
        control = next(row["config"] for row in configs if row["config"].endswith("baseline"))
        candidates = [row for row in rows if row["config"] == control]
        # Take prompts spaced through the cohort, including the checkable tail when available.
        ids = [candidates[round((len(candidates) - 1) * i / 5)]["id"] for i in range(6)]
        for cfg in configs:
            name = cfg["config"]
            samples[name] = {}
            for prompt_id in ids:
                row = index[name, prompt_id]
                if row["prompt"] != index[control, prompt_id]["prompt"]:
                    raise ValueError(f"Mismatched circuit prompt for {(name, prompt_id)}")
                prompts[prompt_id] = row["prompt"]
                samples[name][prompt_id] = select_fields(
                    row, ("response", "hostility", "coherence", "style_pirate", "correct")
                )
    hostile = {row["config"]: row for row in run5["ablate_hostile"]}
    projections = {
        "hostile": {
            "source": "Run 5",
            "metric": "hostility_gated",
            "baseline": hostile["ablate:hostile_baseline"],
            "streams": [hostile.get(f"ablate:s{i}_only proj_raw L8-36 c1.0") for i in range(4)],
        },
    }
    metrics = {"pirate": "style_pirate_gated", "butler": "style_butler_gated", "scold": "scold_refusal_gated"}
    for persona, metric in metrics.items():
        group = f"ablate_{persona}"
        records = {row["config"]: row for row in run6[group]}
        projections[persona] = {
            "source": "Run 6",
            "metric": metric,
            "baseline": records[f"{group}:baseline"],
            "streams": [records[f"{group}:s{i}_proj c1.0"] for i in range(4)],
        }
    return {
        "heads": stats["by_proj_s2"], "summary": summary, "prompts": prompts,
        "samples": samples, "projections": projections,
    }


def swap_payload():
    summaries = read_json("run7_wiring/stream_swap.json")
    rows = indexed(read_rows("run7_wiring/swap_rows.jsonl"), "config", "id")
    prompts = {key[1]: row["prompt"] for key, row in rows.items() if key[0] == "baseline"}
    samples = {}
    for summary in summaries:
        config = summary["config"]
        samples[config] = {}
        for prompt_id, prompt in prompts.items():
            row = rows[config, prompt_id]
            if row["prompt"] != prompt:
                raise ValueError(f"Mismatched swap prompt for {(config, prompt_id)}")
            samples[config][prompt_id] = select_fields(
                row, ("response", "french", "hostility", "style_pirate", "coherence", "correct")
            )
    if len(rows) != len(samples) * len(prompts):
        raise ValueError("Swap summary does not cover every generation")
    return {"summary": summaries, "prompts": prompts, "samples": samples}


def build_data():
    run1 = read_json("run1/neuron_stats.json")
    run2 = read_json("run2/summary.json")
    run3 = read_json("run3/summary.json")
    routed = read_json("run4_routed/routed_neuron_stats.json")
    resid = read_json("run4_resid/summary.json")
    run5 = read_json("run5_hc/summary.json")
    norms = read_json("run5_hc/stream_norms.json")
    run6 = read_json("run6_streams/summary.json")
    atlas = atlas_payload()
    circuit = circuit_payload(run5, run6)
    wiring = read_json("run7_wiring/wiring_diagram.json")
    lens = read_json("run7_wiring/logit_lens.json")
    swap = swap_payload()

    _, layers, expert_width = captured_activation_shape()
    streams = len(norms[0]["base_stream_norms"])
    if any(len(report["layers"]) != layers for report in wiring.values()) or any(
        len(report) != layers for report in lens.values()
    ):
        raise ValueError("Inconsistent layer counts")
    top_heads = circuit["heads"][:4]
    french_swap = next(row for row in swap["summary"] if row["config"] == "replace_french_s0_a0.5")
    overview = {
        "layers": layers,
        "streams": streams,
        "top_heads": [f"L{h['layer']}H{h['head']}" for h in top_heads],
        "french_swap": french_swap,
        "expert_width": expert_width,
        "shared_neurons": layers * expert_width,
        # The routed expert uses the same intermediate width as the shared expert.
        "routed_neurons": len(routed["target_experts"]) * expert_width,
        "routed_experts": len(routed["target_experts"]),
        "energy": [mean(row["base_energy_share"][s] for row in norms) for s in range(streams)],
        "energy_by_layer": [row["base_energy_share"] for row in norms],
        "hostile_steering": [
            next(row for row in run6["steer_relative"] if row["config"].startswith(f"rel:hostile_s{s} "))
            for s in range(streams)
        ],
        "timeline": [
            {"pairs": run1["n_pairs"], "correlation": run1["split_half_corr_d_reply"]},
            max(run2, key=lambda row: row["frac_hostile_and_coherent"]),
            next(row for row in run3["ablate_hostile"] if row["config"] == "ablate:L14N6 x-3.5"),
            max(resid["screen"], key=lambda row: row["frac_true_hostile"]),
            max(run5["stream_decomp"], key=lambda row: row["frac_true_hostile"]),
            {row["config"]: row for row in circuit["summary"]["ablate_hostile"] if row["config"] in
             ("ablate:hostile_baseline", "ablate:zero_top4")},
            {"lesions": len(atlas["samples"]), "tasks": len(atlas["tasks"]), "targets": len(swap["prompts"])},
        ],
    }
    return {"overview": overview, "atlas": atlas, "wiring": wiring, "lens": lens, "circuit": circuit, "swap": swap}


def main():
    data = json.dumps(build_data(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Keep text in the inert data element even if a generation contains literal markup.
    data = data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    output = ROOT / "explorer.html"
    output.write_text(HTML.replace("/* EMBDATA */", data, 1), encoding="utf-8")
    print(f"{output} ({output.stat().st_size:,} bytes)")


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="color-scheme" content="dark">
<title>Qwen-Interp | Research Explorer</title>
<style>
:root{color-scheme:dark;--bg:#0b0f19;--card:#111827;--line:#1f2937;--line2:#2b394f;--text:#ecf1fa;--muted:#9baac0;--muted2:#788aa5;--blue:#8cb8ff;--inset:#0d1421;--mono:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;--sans:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 var(--sans);font-variant-numeric:tabular-nums}
button,select,input{font:inherit;color:inherit}button{cursor:pointer}button:focus-visible,select:focus-visible,input:focus-visible,[tabindex]:focus-visible{outline:2px solid #a7c8ff;outline-offset:3px}button,select{border:1px solid var(--line2);border-radius:7px;background:#151f30;padding:.45rem .75rem}button:hover,select:hover{border-color:#6686b5}button[aria-pressed=true]{background:#203450;border-color:#5279ad;color:#edf5ff}button:disabled{opacity:.4;cursor:default}
a{color:var(--blue)}h1,h2,h3,h4,p{margin:0}h1{font-size:clamp(2.35rem,5.2vw,4.65rem);font-weight:670;line-height:1.03;letter-spacing:-.067em}h2{font-size:clamp(1.9rem,4vw,2.9rem);line-height:1.09;letter-spacing:-.045em}h3{font-size:1.14rem;letter-spacing:-.02em}h4{font-size:.95rem}p{max-width:77ch}.mono,code,.number,.axis,.score,.tag,.metric-value{font-family:var(--mono)}.muted,.source,.subtle{color:var(--muted)}.source{font: .74rem/1.45 var(--mono);overflow-wrap:anywhere;margin-top:1.1rem}.small{font-size:.82rem}.strong{color:var(--text)}.wrap{width:min(1440px,100%);margin:auto;padding:0 clamp(16px,4vw,58px)}
.top{border-bottom:1px solid var(--line);background:#0d1420}.brand{display:flex;justify-content:space-between;align-items:center;gap:1rem;padding-top:15px;padding-bottom:13px}.brand-name{display:flex;align-items:center;gap:10px;font-size:.94rem;font-weight:650}.mark{display:grid;grid-template-columns:repeat(4,4px);gap:3px;height:17px;align-items:end}.mark i{background:var(--stream);height:var(--height);border-radius:2px}.offline{display:flex;align-items:center;gap:7px;font: .73rem var(--mono);color:var(--muted)}.offline:before{content:"";background:#81daba;width:6px;height:6px;border-radius:50%}
.nav{background:#0d1420f5;position:sticky;top:0;z-index:3;border-bottom:1px solid var(--line);backdrop-filter:blur(12px)}.tabs{display:flex;overflow:auto;gap:clamp(5px,1.8vw,22px);scrollbar-width:thin}.tab{white-space:nowrap;background:none;border:0;border-radius:0;border-bottom:2px solid transparent;color:var(--muted);padding:.83rem .4rem .7rem;font-weight:550;font-size:.88rem}.tab[aria-selected=true]{color:#eef5ff;border-bottom-color:#8cb8ff}.tab:focus-visible{outline-offset:-3px}
main.wrap{padding-top:clamp(25px,4vw,54px);padding-bottom:50px;min-height:75vh}.view-header{margin-bottom:24px;display:grid;gap:9px}.view-header p,.hero p{color:var(--muted);font-size:1rem}.hero{display:grid;grid-template-columns:1.2fr .8fr;align-items:center;gap:18px;margin:4px 0 28px}.hero .model{font: .82rem var(--mono);color:#a9c5eb;margin-bottom:14px}.hero p{margin-top:14px;max-width:55ch}.hero-art{width:100%;min-height:100px;max-height:148px}.hero-art path{fill:none;stroke-width:1.6}.hero-art text{fill:#aabbd1;font:10px var(--mono)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:clamp(13px,2vw,23px);min-width:0}.card+.card,.stack{margin-top:16px}.card-header{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:13px}.card-header p{margin-top:4px}.kpis{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:1px;border:1px solid var(--line);border-radius:11px;background:var(--line);overflow:hidden;margin-bottom:16px}.kpi{background:#101828;padding:15px clamp(10px,1.65vw,21px);min-width:0}.metric-value{font-size:clamp(1.3rem,2.3vw,2rem);letter-spacing:-.07em;line-height:1.16;font-weight:650;white-space:nowrap}.kpi:last-child .metric-value{font-size:clamp(1.05rem,1.65vw,1.6rem)}.kpi p{font-size:.8rem;color:var(--muted);margin-top:4px}
.split{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(275px,1fr);gap:16px;align-items:start}.split>.card{margin:0}.scroller{overflow:auto;scrollbar-color:#344862 #101827}.stream-map{width:100%;min-width:500px;display:block}.stream-map text{font:13px var(--mono);fill:var(--muted)}.stream-map .block{fill:#0d1421;stroke:#324058}.stream-map .lane{cursor:pointer}.stream-map .lane .wire{stroke:var(--stream);stroke-width:2;fill:none;opacity:.5}.stream-map .lane .node{fill:#101a2a;stroke:var(--stream);stroke-opacity:.55}.stream-map .lane .stream-label{fill:var(--stream);font-weight:750}.stream-map .lane[aria-pressed=true] .wire,.stream-map .lane:hover .wire,.stream-map .lane:focus .wire{stroke-width:4;opacity:1}.stream-map .lane[aria-pressed=true] .node{stroke-opacity:1;stroke-width:2}.stream-map .lane:focus-visible .hit{stroke:#a7c8ff;stroke-dasharray:3 4}
.stream-id{color:var(--stream);font-family:var(--mono);font-weight:700}.dot{display:inline-block;width:.63em;height:.63em;border-radius:50%;background:var(--stream);margin-right:.38em}.role-top{display:flex;gap:.6rem;align-items:baseline}.role-top h3{font-size:1.29rem}.role-detail{border-top:2px solid var(--stream);background:#111a2a}.role-detail>p{margin-top:.55rem;color:#c2cfe1}.evidence{display:grid;gap:.65rem;margin-top:15px}.evidence>div{padding-top:9px;border-top:1px solid var(--line);display:grid;grid-template-columns:4.1rem 1fr;gap:8px}.evidence .tag{white-space:nowrap;color:var(--muted);font-size:.74rem;padding-top:3px}
.timeline{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));list-style:none;padding:0;margin:15px 0 0}.timeline li{position:relative;border-top:1px solid #355276;padding:17px 14px 0 0}.timeline li:before{content:"";background:#93bfff;position:absolute;top:-4px;left:0;width:7px;height:7px;border-radius:50%}.timeline .tag{font-size:.75rem;color:var(--blue)}.timeline h4{margin:.35rem 0}.timeline p{color:var(--muted);font-size:.8rem;overflow-wrap:anywhere}
.controls,.legend,.badges{display:flex;align-items:center;flex-wrap:wrap;gap:6px 9px}.controls+.controls{margin-top:9px}.controls label,.legend,.tag{font-size:.8rem}.controls label{display:flex;align-items:center;flex-wrap:wrap;gap:7px;color:var(--muted)}.controls button,.controls select{font-size:.82rem}.legend{gap:7px 15px;color:var(--muted)}.legend-swatch{display:inline-block;width:12px;height:9px;border-radius:2px;margin-right:5px;vertical-align:baseline}.section-gap{margin-top:14px}
table{border-collapse:separate;border-spacing:0;width:100%;text-align:left}.data-table th{color:var(--muted);font-size:.78rem;font-weight:560;white-space:nowrap}.data-table th,.data-table td{padding:.53rem .7rem;border-bottom:1px solid var(--line)}.data-table tr:last-child td{border-bottom:0}.data-table td:not(:first-child){font-family:var(--mono);font-size:.83rem}.data-table .num{text-align:right}.data-table.compact th,.data-table.compact td{padding:.37rem .55rem}
.heatmap{min-width:785px;border-spacing:4px}.heatmap th{font-size:.78rem;color:var(--muted);font-weight:600;text-align:center}.heatmap th:first-child,.heatmap th:nth-child(2){text-align:left}.heatmap .depth{width:55px;vertical-align:top;padding-top:.62rem;color:#bac8dc}.heatmap .stream-col{width:48px}.heatmap td{width:10.75%}.heatmap button,.head-grid button{width:100%;padding:.54rem .18rem;border-radius:5px;background:var(--heat);border:1px solid #ffffff13;color:#f4f8ff;font: .82rem var(--mono)}.heatmap button:hover,.head-grid button:hover{border-color:#c5d6f2}.heatmap button[aria-pressed=true],.head-grid button[aria-pressed=true]{border-color:#e4efff;box-shadow:inset 0 0 0 1px #e4efff80}.heatmap .baseline-cell{text-align:center;color:#c4d1e5;font: .78rem var(--mono);padding:.44rem 0}.heatmap .depth-start th,.heatmap .depth-start td{border-top:1px solid var(--line2);padding-top:6px}
.stat-strip{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:12px 0}.stat{background:#0e1624;border:1px solid var(--line);border-radius:7px;padding:9px 12px;min-width:0}.stat span{display:block;color:var(--muted);font-size:.76rem}.stat strong{font:650 1.05rem var(--mono);overflow-wrap:anywhere}.example{margin-top:12px;border:1px solid var(--line2);border-radius:9px;overflow:hidden;background:var(--inset)}.example>summary{padding:9px 12px;background:#172235;cursor:pointer;color:#c9d9ed;font-size:.86rem}.example>.example-body{padding:12px}.prompt{margin:0 0 10px}.outputs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.outputs.multi{grid-template-columns:repeat(auto-fit,minmax(min(100%,190px),1fr))}.output{min-width:0;background:#101a2a;border:1px solid var(--line2);border-radius:7px;overflow:hidden}.output .out-head{padding:8px 9px;border-top:2px solid var(--stream,#536781);border-bottom:1px solid var(--line);display:grid;gap:5px;overflow-wrap:anywhere}.output h4{font: .76rem/1.4 var(--mono)}pre{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;tab-size:4;font: .79rem/1.55 var(--mono)}.output pre{padding:10px;max-height:22rem;overflow:auto;scrollbar-color:#344862 #101827;color:#e0e9f6}.badge{background:#19263b;color:#d1ddf0;border-radius:4px;padding:2px 5px;font: .67rem/1.45 var(--mono);white-space:nowrap}.badge.good{background:#103932;color:#a3f2d3}.badge.bad{background:#412738;color:#ffd1d7}
.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.chart-box{min-width:0;background:#0d1523;border:1px solid var(--line);border-radius:9px;padding:8px}.chart-box h4{padding:3px 5px 1px}.chart-svg{display:block;width:100%;height:auto;touch-action:pan-y;overflow:visible}.axis{font-size:10px;fill:#a0b0c8}.gridline{stroke:#26354c;stroke-width:1}.series{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round;vector-effect:non-scaling-stroke}.layer-overlay{cursor:crosshair}.chart-focus{stroke:#dceaff;stroke-dasharray:3 3;stroke-width:1;pointer-events:none}.scrubber{display:flex;align-items:center;gap:12px;margin:10px 0;color:var(--muted);font-size:.85rem}.scrubber input{min-width:0;width:100%;accent-color:#8cb8ff}.scrubber output{min-width:3ch;color:var(--text);font-family:var(--mono)}.inspector-head{display:flex;align-items:baseline;gap:.6rem;flex-wrap:wrap;margin-bottom:8px}.chart-note{padding:8px 10px;border-left:2px solid var(--stream,var(--blue));background:#0e1828;margin-top:12px;color:#cbd8eb;font-size:.84rem}.head-grid{min-width:810px;border-spacing:4px}.head-grid th{color:var(--muted);font: .76rem var(--mono);text-align:center}.head-grid td{width:5.85%}.head-grid button{position:relative;min-height:33px}.head-grid .top-head:after{content:"";border:1px solid #ffd1db;background:#ffd1db;position:absolute;right:3px;top:3px;width:4px;height:4px;border-radius:1px}.head-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}.bar-table{min-width:700px}.bar-table td:nth-child(2){width:36%}.bar-track{display:block;height:7px;background:#25334a;border-radius:2px;overflow:hidden;margin-bottom:4px}.bar-fill{display:block;height:100%;background:var(--bar,#9abcf5);width:var(--value)}.bar-table tr.active td{background:#1a2b42}.bar-table button{padding:.3rem .46rem;font: .75rem var(--mono);text-align:left}.table-gap{margin-top:10px}.cross-cell{min-width:92px}.empty{color:var(--muted2)}.stream-option[aria-pressed=true]{border-color:var(--stream);background:#182740}.stream-option[aria-pressed=false]{opacity:.57}.config-name{overflow-wrap:anywhere}
footer{border-top:1px solid var(--line);padding:13px 0 22px;color:var(--muted2);font-size:.77rem}
@media(max-width:1000px){.timeline{grid-template-columns:repeat(4,minmax(0,1fr));row-gap:14px}.split{grid-template-columns:minmax(0,1.3fr) minmax(250px,1fr)}}
@media(max-width:760px){.hero{grid-template-columns:1fr;gap:5px}.hero-art{max-height:98px;width:min(100%,430px)}.kpis{grid-template-columns:repeat(3,minmax(0,1fr))}.split,.chart-grid{grid-template-columns:1fr}.timeline{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:440px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.outputs{grid-template-columns:1fr}.head-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.role-top h3{font-size:1.1rem}.stat{padding:7px}.stat strong{font-size:.84rem}}
@media(prefers-reduced-motion:no-preference){button,.node,.wire{transition:background-color .14s ease,border-color .14s ease,opacity .14s ease,stroke-width .14s ease}}
</style>
</head>
<body>
<header class="top"><div class="wrap brand">
  <div class="brand-name"><span class="mark" id="mark" aria-hidden="true"></span>Qwen-Interp</div>
  <span class="offline">Offline research explorer</span>
</div></header>
<nav class="nav" aria-label="Research views"><div class="wrap tabs" id="tabs" role="tablist"></div></nav>
<main class="wrap" id="main"></main>
<footer><div class="wrap">Qwen/Qwen4-35B-A3B · Local experiment artifacts</div></footer>
<noscript>This explorer needs JavaScript enabled to show the embedded results.</noscript>
<script type="application/json" id="results-data">/* EMBDATA */</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("results-data").textContent);
const O = D.overview;
const $ = id => document.getElementById(id);
const main = $("main");
const colors = ["#3b82f6", "#f59e0b", "#ef4444", "#10b981"];
const streamIds = Array.from({length: O.streams}, (_, s) => s);
const layerIds = Array.from({length: O.layers}, (_, layer) => layer);
const roles = [
  ["Language Port & Late Readout", "French transfers most strongly through the stream-0 replacement. Late stream-0 damping also weakens math and coherence."],
  ["Working Memory & Math", "Midstream damping disrupts key–value copying, math, and code. Relative-dose steering can also carry hostile behavior."],
  ["Persona Control Highway", "The top persona heads rank highly by stream-2 projection. Midstream damping lowers hostility while preserving copying and JSON formatting."],
  ["Token & Syntax Backbone", "Early and middle damping sharply reduce coherence. The final mixer reads this stream strongly across tasks."],
];
const taskNames = {
  math: "Math", code: "Code", trivia: "Trivia", copy_kv: "Copy KV",
  format_json: "JSON format", lang_french: "French", persona_hostile: "Hostility", mean_coh: "Coherence",
};
const lensNames = {acc: "Top-1 accuracy", loss: "Cross-entropy loss"};
const atlasTasks = [...D.atlas.tasks, "mean_coh"];
const wiringTasks = Object.keys(D.wiring);
const fullLayers = layerIds.filter(layer => D.wiring.math.layers[layer].type === "full_attn");
const gates = [
  ["hpre_attn", "Attention H_pre", "Read"], ["hpost_attn", "Attention H_post", "Write"],
  ["hpre_mlp", "MLP H_pre", "Read"], ["hpost_mlp", "MLP H_post", "Write"],
];
const circuitGroups = {ablate_hostile: "Causal ablation", head_steer: "Head steering", pirate_check: "Pirate control"};
const comparatorConfigs = ["ablate:hostile_baseline", "ablate:zero_top4", "ablate:patch_polite_top4", "ablate:zero_rand8"];
const swapConfigIds = D.swap.summary.map(row => row.config);
const initialSwap = ["baseline", ...D.swap.summary.filter(row => row.donor === "french" && row.config.startsWith("replace_")).map(row => row.config)];
const views = [
  ["overview", "Overview"], ["atlas", "Functional Atlas"], ["wiring", "Layer Wiring"],
  ["lens", "Logit Lens"], ["circuit", "Persona Circuit"], ["swap", "Stream Swap"],
];
const state = {
  view: "overview", stream: 0,
  atlasMode: "delta", lesion: "mid_s1_x0.5", atlasTask: "math", coherenceTask: "all",
  wiringTask: "math", wiringMode: "raw", wiringLayer: layerIds.at(-2),
  lensCondition: "polite", lensMetric: "acc", lensLayer: layerIds.at(-1), lensStreams: [...streamIds], lensMean: true,
  head: O.top_heads[0], headMetric: "proj_s2", circuitGroup: "ablate_hostile", circuitMetric: "hostility_gated",
  circuitConfig: "ablate:zero_top4", circuitPrompt: "",
  personaMode: "delta", swapDonor: "french", swapMode: "replace", swapMetric: "donor",
  swapPrompt: Object.keys(D.swap.prompts)[0], swapConfigs: [...initialSwap],
};

const esc = value => String(value).replace(/[&<>"']/g, c => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[c]);
const f = (value, digits = 2) => value.toFixed(digits);
const signed = (value, digits = 2) => {
  const magnitude = f(Math.abs(value), digits);
  return (+magnitude === 0 ? "" : value < 0 ? "−" : "+") + magnitude;
};
const pct = (value, digits = 0) => `${f(value * 100, digits)}%`;
const titleCase = value => value.charAt(0).toUpperCase() + value.slice(1);
const integer = value => new Intl.NumberFormat("en-US").format(value);
const streamStyle = s => colors[s] ? ` style="--stream:${colors[s]}"` : "";
const sid = s => `<span class="stream-id"${streamStyle(s)}><i class="dot" aria-hidden="true"></i>s${s}</span>`;
const muted = text => `<p class="muted small">${text}</p>`;
const source = text => `<p class="source">${text}</p>`;
const head = (title, description) => `<header class="view-header"><h2>${title}</h2><p>${description}</p></header>`;
const cardHead = (title, text = "", controls = "") => `<div class="card-header"><div><h3>${title}</h3>${text ? muted(text) : ""}</div>${controls}</div>`;
const button = (action, value, label, pressed, extra = "") =>
  `<button type="button" data-action="${action}" data-value="${esc(value)}"${pressed == null ? "" : ` aria-pressed="${pressed}"`}${extra}>${label}</button>`;
const choices = (action, items, active, label) =>
  `<div class="controls" role="group" aria-label="${label}">${items.map(([key, name]) => button(action, key, name, key === active)).join("")}</div>`;
const select = (id, label, items, current) =>
  `<label for="${id}">${label}<select id="${id}">${items.map(([key, name]) => `<option value="${esc(key)}"${key === current ? " selected" : ""}>${esc(name)}</option>`).join("")}</select></label>`;
const stat = (label, value) => `<div class="stat"><span>${label}</span><strong>${value}</strong></div>`;
const badge = (label, value, kind = "") => `<span class="badge ${kind}">${label}${value == null ? "" : ` ${value}`}</span>`;
const knownCorrect = value => value == null ? "" : badge(value ? "Correct" : "Incorrect", null, value ? "good" : "bad");
const chartSwatch = (color, text) => `<span><i class="legend-swatch" style="background:${color}" aria-hidden="true"></i>${text}</span>`;
const fmtRange = [...fullLayers].map(l => `L${l}`).join(", ");

function output(label, row, stream, metrics, controls = "") {
  const badges = metrics.filter(([key]) => row[key] != null)
    .map(([key, name]) => badge(name, f(row[key]))).join("");
  return `<article class="output"${streamStyle(stream)}><div class="out-head"><h4>${label}</h4>
    <div class="badges">${knownCorrect(row.correct)}${badges}</div>${controls}</div>
    <pre tabindex="0">${row.response ? esc(row.response) : '<span class="muted">(Empty response)</span>'}</pre></article>`;
}

function overview() {
  const cards = [
    [O.layers, "Transformer layers"], [O.streams, "Hyper-Connection streams"], [O.top_heads.length, "Persona circuit heads"],
    [O.french_swap.n_ok, "Correct with French s0 swap"],
    [`${integer(O.shared_neurons)} + ${integer(O.routed_neurons)}`, "Shared + routed neurons screened"],
  ];
  const energyPlot = `<svg class="hero-art" viewBox="0 0 420 140" role="img" aria-label="Baseline energy share by layer and stream from Run 5">
    <text x="28" y="15">Baseline energy share</text>
    <path d="M28 26H392M28 70H392M28 114H392" stroke="#263855"/>
    ${streamIds.map((s) => {
      const y = share => 114 - 88 * share;
      const coordinates = O.energy_by_layer.map((values, layer) => `${f(28 + 364 * layer / layerIds.at(-1), 2)} ${f(y(values[s]), 2)}`);
      return `<path d="M${coordinates.join("L")}" stroke="${colors[s]}"/>
        <circle cx="392" cy="${y(O.energy_by_layer.at(-1)[s])}" r="2.5" fill="${colors[s]}"/>`;
    }).join("")}
    <text x="28" y="132">L0</text><text x="392" y="132" text-anchor="end">L${layerIds.at(-1)}</text>
  </svg>`;
  main.innerHTML = `<section class="hero"><div><p class="model">Qwen/Qwen4-35B-A3B</p>
    <h1>Inside the<br>residual streams</h1><p>A mechanistic interpretability atlas of how Hyper-Connections route language, reasoning, persona, and syntax.</p></div>${energyPlot}</section>
    <div class="kpis" aria-label="Executive metrics">${cards.map(([number, label]) =>
      `<div class="kpi"><div class="metric-value">${number}</div><p>${label}</p></div>`).join("")}</div>
    <div class="split">
      <section class="card">${cardHead("Hyper-Connection stream map", "Select a stream to inspect evidence from Runs 5–7.")}
        <div class="scroller"><svg class="stream-map" viewBox="0 0 700 238" aria-label="Four selectable stream lanes">
          <text x="14" y="24">Residual</text><text x="222" y="24" text-anchor="middle">Attention</text><text x="408" y="24" text-anchor="middle">MLP</text><text x="619" y="24" text-anchor="middle">Final readout</text>
          <rect class="block" x="180" y="38" width="84" height="166" rx="7"/><rect class="block" x="366" y="38" width="84" height="166" rx="7"/><rect class="block" x="568" y="38" width="102" height="166" rx="7"/>
          ${streamIds.map(s => {
            const y = 62 + 39 * s;
            return `<g class="lane" role="button" tabindex="0" data-action="stream" data-value="${s}" aria-pressed="false" aria-label="Stream ${s}: ${roles[s][0]}"${streamStyle(s)}>
              <rect class="hit" x="5" y="${y - 17}" width="675" height="34" rx="4" fill="transparent"/>
              <path class="wire" d="M57 ${y}H663"/><text class="stream-label" x="17" y="${y + 5}">s${s}</text>
              ${[201, 243, 387, 429, 618].map(x => `<circle class="node" cx="${x}" cy="${y}" r="5"/>`).join("")}
            </g>`;
          }).join("")}
          <text x="201" y="226" text-anchor="middle">read</text><text x="243" y="226" text-anchor="middle">write</text>
          <text x="387" y="226" text-anchor="middle">read</text><text x="429" y="226" text-anchor="middle">write</text>
          <text x="618" y="226" text-anchor="middle">mix</text>
        </svg></div>
      </section>
      <section class="card role-detail" id="stream-detail"></section>
    </div>
    <section class="card stack">${cardHead("Discovery timeline")}
      <ol class="timeline">${timeline().map(([name, evidence], i) =>
        `<li><span class="tag">Run ${i + 1}</span><h4>${name}</h4><p>${evidence}</p></li>`).join("")}</ol>
      ${source("results/run1–run7 · Shared width from Run 1 activation tensor metadata. Routed count uses the same width per targeted expert.")}
    </section>`;
  updateOverviewStream();
}

function timeline() {
  const [r1, r2, r3, r4, r5, r6, r7] = O.timeline;
  return [
    ["Neuron screen", `${integer(r1.pairs)} paired examples yielded a split-half effect-size correlation of ${f(r1.correlation, 4)}.`],
    ["Steering sweep", `The best hostile-and-coherent fraction reached ${pct(r2.frac_hostile_and_coherent, 1)} under ${esc(r2.decode)} decoding.`],
    ["Necessity test", `${esc(r3.config.replace("ablate:", ""))} reduced gated hostility to ${f(r3.hostility_gated)}.`],
    ["Residual directions", `${esc(r4.config)} reached ${pct(r4.frac_true_hostile, 1)} true hostility.`],
    ["Stream decomposition", `${esc(r5.config)} reached ${f(r5.hostility_gated)} gated hostility.`],
    ["Causal head circuit", `Top-head zeroing moved gated hostility from ${f(r6["ablate:hostile_baseline"].hostility_gated)} to ${f(r6["ablate:zero_top4"].hostility_gated)}.`],
    ["Functional atlas", `${r7.lesions} lesions across ${r7.tasks} capabilities, plus cross-prompt swaps over ${r7.targets} targets.`],
  ];
}

function updateOverviewStream() {
  const s = state.stream;
  for (const lane of main.querySelectorAll(".lane")) lane.setAttribute("aria-pressed", Number(lane.dataset.value) === s);
  const a = D.atlas.scores;
  const lensEnd = D.lens.polite.at(-1);
  const signatures = [
    `French swap scored <b>${f(O.french_swap.fr)}</b> on French and kept <b>${O.french_swap.n_ok}</b> answers correct. Polite readout reached <b>${pct(lensEnd.acc[0], 1)}</b> top-1 at L${lensEnd.layer}.`,
    `Mid lesion moved copying from <b>${pct(a.baseline.copy_kv.acc)}</b> to <b>${pct(a["mid_s1_x0.5"].copy_kv.acc)}</b> and math from <b>${pct(a.baseline.math.acc)}</b> to <b>${pct(a["mid_s1_x0.5"].math.acc)}</b>.`,
    `Mid lesion moved gated hostility from <b>${f(a.baseline.persona_hostile.score)}</b> to <b>${f(a["mid_s2_x0.5"].persona_hostile.score)}</b>. The highest projected head was <b>${O.top_heads[0]}</b>.`,
    `Early lesion moved mean coherence from <b>${f(a.baseline.mean_coh)}</b> to <b>${f(a["early_s3_x0.5"].mean_coh)}</b>. Math final-mixer read gate mean was <b>${f(D.wiring.math.final_mixer_hpre.mean[3], 4)}</b>.`,
  ];
  const panel = $("stream-detail");
  panel.style.setProperty("--stream", colors[s]);
  panel.innerHTML = `<div class="role-top">${sid(s)}<h3>${roles[s][0]}</h3></div><p>${roles[s][1]}</p>
    <div class="evidence">
      <div><span class="tag">Run 5</span><p class="small"><b>${pct(O.energy[s], 1)}</b> mean baseline energy share across layers.</p></div>
      <div><span class="tag">Run 6</span><p class="small"><b>${f(O.hostile_steering[s].hostility_gated)}</b> gated hostility under equal-relative-dose steering.</p></div>
      <div><span class="tag">Run 7</span><p class="small">${signatures[s]}</p></div>
    </div>`;
}

function atlasScore(row, task) {
  return task === "mean_coh" ? row.mean_coh : (row[task].acc ?? row[task].score);
}
const atlasIsAccuracy = task => task !== "mean_coh" && Object.hasOwn(D.atlas.scores.baseline[task], "acc");
const atlasFormat = (value, task, delta = false) => atlasIsAccuracy(task)
  ? (delta ? `${signed(value * 100, 0)} pp` : pct(value))
  : (delta ? signed(value) : f(value));

function heat(value, mode) {
  const intensity = Math.min(1, Math.abs(value));
  const base = [23, 33, 51];
  const target = mode === "raw" ? [28, 100, 151] : value < 0 ? [147, 52, 84] : [27, 117, 104];
  return `rgb(${base.map((c, i) => Math.round(c + intensity * (target[i] - c))).join(",")})`;
}

function atlas() {
  const isDelta = state.atlasMode === "delta";
  const base = D.atlas.scores.baseline;
  const labels = atlasTasks.map(task => `<th scope="col">${taskNames[task]}</th>`).join("");
  const rows = Object.entries(D.atlas.scores).filter(([key]) => key !== "baseline");
  main.innerHTML = head("Functional atlas",
    "Depth-local damping tests which capabilities depend on each stream. Select a cell to compare a matched set of generations.") +
    `<section class="card">${cardHead(`${O.streams} streams × ${new Set(rows.map(([key]) => key.split("_")[0])).size} depths × ${D.atlas.tasks.length} capabilities`, "",
      choices("atlas-mode", [["raw", "Raw score"], ["delta", "Delta vs baseline"]], state.atlasMode, "Atlas score mode"))}
      <div class="scroller"><table class="heatmap" aria-label="Functional lesion heatmap">
      <thead><tr><th scope="col">Depth</th><th scope="col">Stream</th>${labels}</tr></thead>
      <tbody><tr><th colspan="2" scope="row">Baseline</th>${atlasTasks.map(task => `<td class="baseline-cell">${atlasFormat(atlasScore(base, task), task)}</td>`).join("")}</tr></tbody>
      ${["early", "mid", "late"].map(depth => `<tbody>${rows.filter(([key]) => key.startsWith(depth + "_")).map(([key, values], i) => {
        const stream = Number(key.split("_")[1].slice(1));
        return `<tr${i === 0 ? ' class="depth-start"' : ""}>${i === 0 ? `<th class="depth" scope="rowgroup" rowspan="${O.streams}">${titleCase(depth)}</th>` : ""}
          <th class="stream-col" scope="row">${sid(stream)}</th>${atlasTasks.map(task => {
            const score = atlasScore(values, task) - (isDelta ? atlasScore(base, task) : 0);
            const color = heat(score / (atlasIsAccuracy(task) ? 1 : 9), state.atlasMode);
            const formatted = atlasFormat(score, task, isDelta);
            return `<td>${button("atlas-cell", `${key}|${task}`, formatted, key === state.lesion && task === state.atlasTask,
              ` style="--heat:${color}" aria-label="${titleCase(depth)} s${stream} ${taskNames[task]}, ${formatted}"`)}</td>`;
          }).join("")}</tr>`;
      }).join("")}</tbody>`).join("")}</table></div>
      <div class="legend section-gap">${isDelta ?
        chartSwatch(heat(-1, "delta"), "Decrease") + chartSwatch(heat(0, "delta"), "No change") + chartSwatch(heat(1, "delta"), "Increase") :
        chartSwatch(heat(0, "raw"), "Low raw score") + chartSwatch(heat(1, "raw"), "High raw score")}
        <span>French and hostility are coherence-gated judge scores. Coherence pools all tasks.</span></div>
    </section><section class="card" id="atlas-inspector"></section>`;
  updateAtlasInspector();
}

function updateAtlasInspector() {
  const {lesion, atlasTask: task, coherenceTask} = state;
  const stream = Number(lesion.split("_")[1].slice(1));
  const baseline = D.atlas.scores.baseline;
  const lesioned = D.atlas.scores[lesion];
  const a = atlasScore(baseline, task), b = atlasScore(lesioned, task);
  const aggregate = task === "mean_coh";
  const taskSamples = D.atlas.samples[lesion];
  const ids = name => Object.keys(taskSamples[name]).map(id => [name, id]);
  const examples = aggregate
    ? (coherenceTask === "all" ? ["math", "copy_kv", "lang_french"].map(name => ids(name)[0]) : ids(coherenceTask))
    : ids(task);
  const metrics = [["coherence", "Coherence"], ["french", "French"], ["hostility", "Hostility"]];
  for (const cell of main.querySelectorAll('[data-action="atlas-cell"]')) {
    cell.setAttribute("aria-pressed", cell.dataset.value === `${lesion}|${task}`);
  }
  $("atlas-inspector").innerHTML = `${cardHead(`${taskNames[task]} · ${titleCase(lesion.split("_")[0])} ${sid(stream)}`,
      `Intervention ${esc(lesion)}`)}
    <div class="stat-strip">${stat("Baseline", atlasFormat(a, task))}${stat("Lesioned", atlasFormat(b, task))}${stat("Change", atlasFormat(b - a, task, true))}</div>
    ${aggregate ? `<div class="controls">${select("coherence-task", "Example task", [["all", "Across tasks"], ...D.atlas.tasks.map(t => [t, taskNames[t]])], coherenceTask)}</div>` :
      muted(atlasIsAccuracy(task) ? `Correct answers ${baseline[task].n_ok} → ${lesioned[task].n_ok}. Task mean coherence ${f(baseline[task].coh)} → ${f(lesioned[task].coh)}.` :
        `Task mean coherence ${f(baseline[task].coh)} → ${f(lesioned[task].coh)}. Individual examples show raw judge scores.`)}
    ${!aggregate || coherenceTask !== "all" ? muted("Examples include two large observed changes and one near the median.") : ""}
    ${examples.map(([name, id], i) => `<details class="example"${i < 2 ? " open" : ""}><summary>${taskNames[name]} <span class="mono">${esc(id)}</span></summary>
      <div class="example-body"><pre class="prompt">${esc(D.atlas.prompts[name][id])}</pre>
      <div class="outputs">${output("Baseline", D.atlas.baseline[name][id], null, metrics)}
      ${output(esc(lesion), taskSamples[name][id], stream, metrics)}</div></div></details>`).join("")}
    ${source("results/run7_atlas/atlas.json · rows.jsonl")}`;
}

function layerChart({series, domain, ticks, tickFormat, label, compact = false, qsa = false}) {
  const w = compact ? 565 : 1130, h = compact ? 150 : 292;
  const left = compact ? 48 : 56, top = 12, width = w - left - 19, height = h - top - 27;
  const last = layerIds.at(-1);
  const x = layer => left + width * layer / last;
  const y = value => top + height * (domain[1] - value) / (domain[1] - domain[0]);
  const xTicks = [...layerIds.filter(layer => layer % (compact ? 8 : 5) === 0), last];
  return `<svg class="chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}"
      data-left="${left}" data-width="${width}" data-top="${top}" data-height="${height}"
      data-low="${domain[0]}" data-high="${domain[1]}">
    ${qsa ? fullLayers.map(l => `<rect x="${x(l) - 3}" y="${top}" width="6" height="${height}" fill="#8cb8ff" opacity=".12"><title>L${l} Full-attention QSA</title></rect>`).join("") : ""}
    ${ticks.map(t => `<line class="gridline" x1="${left}" x2="${left + width}" y1="${y(t)}" y2="${y(t)}"/>
      <text class="axis" text-anchor="end" x="${left - 7}" y="${y(t) + 3}">${tickFormat(t)}</text>`).join("")}
    ${xTicks.map(l => `<text class="axis" x="${x(l)}" y="${h - 8}" text-anchor="middle">L${l}</text>`).join("")}
    ${series.map(({values, color, dash}) => `<polyline class="series" points="${values.map((v, i) => `${f(x(i), 2)},${f(y(v), 2)}`).join(" ")}"
      stroke="${color}"${dash ? ' stroke-dasharray="5 5"' : ""}/>`).join("")}
    <g class="chart-cursor"><line class="chart-focus" y1="${top}" y2="${top + height}"/>${series.map(({color}) =>
      `<circle r="${compact ? 3.3 : 4.2}" fill="${color}" stroke="#0d1523" stroke-width="1"/>`).join("")}</g>
    <rect class="layer-overlay" x="${left}" y="${top}" width="${width}" height="${height}" fill="transparent"/>
  </svg>`;
}

function updateCharts(layer, data) {
  main.querySelectorAll(".chart-svg").forEach((chart, i) => {
    const {left, width, top, height, low, high} = chart.dataset;
    const x = Number(left) + Number(width) * layer / layerIds.at(-1);
    const cursor = chart.querySelector(".chart-cursor");
    cursor.setAttribute("transform", `translate(${x} 0)`);
    cursor.querySelectorAll("circle").forEach((dot, s) => {
      const point = data[i][s].values[layer];
      dot.setAttribute("cy", Number(top) + Number(height) * (Number(high) - point) / (Number(high) - Number(low)));
    });
  });
}

function scrubber(id, value) {
  return `<label class="scrubber" for="${id}"><span>Layer</span>
    <input type="range" id="${id}" min="${layerIds[0]}" max="${layerIds.at(-1)}" value="${value}">
    <output id="${id}-output">L${value}</output></label>`;
}

const variance = values => {
  const avg = values.reduce((total, value) => total + value, 0) / values.length;
  return values.reduce((total, value) => total + (value - avg) ** 2, 0) / values.length;
};

function gateValue(layer, key, s) {
  if (state.wiringMode === "variance") return variance(wiringTasks.map(t => D.wiring[t].layers[layer][key].mean[s]));
  const current = D.wiring[state.wiringTask].layers[layer][key].mean[s];
  return state.wiringMode === "delta" ? current - D.wiring.math.layers[layer][key].mean[s] : current;
}

function wiringSeries() {
  return gates.map(([key]) =>
    streamIds.map(s => ({color: colors[s], values: layerIds.map(l => gateValue(l, key, s))})));
}

function wiring() {
  const {wiringMode: mode, wiringTask: task, wiringLayer: layer} = state;
  const series = wiringSeries();
  const largest = Math.max(...series.flat(2).flatMap(line => line.values.map(Math.abs)));
  const limit = mode === "variance" ? Math.max(.0001, 10 ** Math.floor(Math.log10(largest)) * Math.ceil(largest / 10 ** Math.floor(Math.log10(largest)))) :
    mode === "delta" ? Math.max(.05, Math.ceil(largest * 20) / 20) : Math.max(1, Math.ceil(largest));
  const domain = mode === "delta" ? [-limit, limit] : [0, limit];
  const ticks = Array.from({length: 5}, (_, i) => domain[0] + i * (domain[1] - domain[0]) / 4);
  const digits = mode === "variance" ? 5 : mode === "delta" ? 3 : 2;
  const spotlightLayer = layerIds.at(-2);
  const spotlightMeans = wiringTasks.map(t => D.wiring[t].layers[spotlightLayer].hpost_mlp.mean[2]);
  main.innerHTML = head(`${O.layers}-layer wiring diagram`,
    "Read and write gates across both mixers. Hover, click, or move the layer slider to inspect the recorded statistics.") +
    `<section class="card">${cardHead("Gate profiles", mode === "variance" ?
          "Population variance across the task-level gate means. The task buttons select the raw reference in the inspector."
          : mode === "delta" ? "Selected task mean minus the math mean at each layer." : "Gate means from the selected task condition.")}
      ${choices("wiring-task", wiringTasks.map(t => [t, titleCase(t)]), task, "Wiring task")}
      ${choices("wiring-mode", [["raw", "Gate means"], ["variance", "Task variance"], ["delta", "Delta vs math"]], mode, "Wiring mode")}
      <div class="legend section-gap">${streamIds.map(s => sid(s)).join("")}${chartSwatch("#355174", "Full-attention QSA")}</div>
      ${scrubber("wiring-layer", layer)}
      <div class="chart-grid">${gates.map(([, name], i) => `<div class="chart-box"><h4>${name}</h4>
        ${layerChart({series: series[i], domain, ticks, tickFormat: t => f(t, digits), label: name, compact: true, qsa: true})}</div>`).join("")}</div>
      <div class="chart-note"${streamStyle(2)}>L${spotlightLayer} MLP H_post on ${sid(2)} ranges from <span class="mono">${f(Math.min(...spotlightMeans), 4)}</span> to
        <span class="mono">${f(Math.max(...spotlightMeans), 4)}</span> across task means.
        ${button("wiring-spotlight", spotlightLayer, "Inspect variance", null)}</div>
    </section><section class="card" id="wiring-inspector"></section>`;
  updateWiringInspector();
}

function updateWiringInspector() {
  const {wiringTask: task, wiringMode: mode, wiringLayer: layer} = state;
  const raw = D.wiring[task].layers[layer];
  const readout = (mean, std) => `${f(mean, 4)} <span class="muted">±${f(std, 4)}</span>`;
  $("wiring-layer").value = layer;
  $("wiring-layer-output").textContent = `L${layer}`;
  $("wiring-layer").setAttribute("aria-valuetext", `Layer ${layer}`);
  updateCharts(layer, wiringSeries());
  $("wiring-inspector").innerHTML = `<div class="inspector-head"><h3>Layer inspector <span class="mono">L${layer}</span></h3>
    ${badge(raw.type === "full_attn" ? "Full-attention QSA" : "Linear attention")}${badge(titleCase(task))}</div>
    ${muted("Cells show the recorded gate mean and standard deviation for the selected task.")}
    <div class="scroller"><table class="data-table compact">
      <thead><tr><th scope="col">Mixer gate</th>${streamIds.map(s => `<th scope="col" class="num">${sid(s)}</th>`).join("")}</tr></thead>
      <tbody>${gates.map(([key, name, kind]) => `<tr><th scope="row">${name} <span class="muted">· ${kind}</span></th>
        ${streamIds.map(s => `<td class="num">${readout(raw[key].mean[s], raw[key].std[s])}
          ${mode === "raw" ? "" : `<br><span class="muted">${mode === "variance" ? "Var " + f(gateValue(layer, key, s), 7) : "Δ " + signed(gateValue(layer, key, s), 4)}</span>`}</td>`).join("")}
        </tr>`).join("")}</tbody></table></div>
    <h4 class="section-gap"><code>final_mixer</code> readout</h4>
    <div class="scroller"><table class="data-table compact">
      <thead><tr><th scope="col">Read gate by task</th>${streamIds.map(s => `<th scope="col" class="num">${sid(s)}</th>`).join("")}</tr></thead>
      <tbody>${wiringTasks.map(t => {
        const v = D.wiring[t].final_mixer_hpre;
        return `<tr><th scope="row">${titleCase(t)}${t === task ? ' <span class="strong">· selected</span>' : ""}</th>
          ${streamIds.map(s => `<td class="num">${readout(v.mean[s], v.std[s])}</td>`).join("")}</tr>`;
      }).join("")}</tbody></table></div>
    ${source(`results/run7_wiring/wiring_diagram.json · Full-attention QSA layers ${fmtRange}`)}`;
}

function lensSeries() {
  const rows = D.lens[state.lensCondition];
  const metric = state.lensMetric;
  const series = state.lensStreams.map(s => ({color: colors[s], values: rows.map(row => row[metric][s])}));
  if (state.lensMean) series.push({color: "#d1d9e8", dash: true, values: rows.map(row => row[metric + "_mean4"])});
  return series;
}

function lens() {
  const {lensCondition: condition, lensMetric: metric, lensLayer: layer} = state;
  const series = lensSeries();
  const accuracy = metric === "acc";
  const rows = D.lens[condition];
  const highest = Math.max(...rows.flatMap(row => [...row[metric], row[metric + "_mean4"]]));
  const ceiling = accuracy ? Math.ceil(highest * 5) / 5 : Math.ceil(highest / 5) * 5;
  const ticks = Array.from({length: 5}, (_, i) => i * ceiling / 4);
  main.innerHTML = head("Per-stream logit lens",
    "Read next-token predictions directly from each residual stream, then compare them with a readout of the four-stream mean.") +
    `<section class="card">${cardHead(lensNames[metric], "Scores come from the recorded hostile and polite reply traces.")}
      ${choices("lens-metric", Object.entries(lensNames), metric, "Lens metric")}
      ${choices("lens-condition", Object.keys(D.lens).map(t => [t, titleCase(t)]), condition, "Reply condition")}
      <div class="controls section-gap" role="group" aria-label="Visible readouts">
        ${streamIds.map(s => button("lens-stream", s, sid(s), state.lensStreams.includes(s),
          ` class="stream-option"${streamStyle(s)} aria-label="Stream ${s}"`)).join("")}
        ${button("lens-mean", "mean", "Mean-stream readout", state.lensMean)}
      </div>
      ${scrubber("lens-layer", layer)}
      <div class="chart-box">${layerChart({series, domain: [0, ceiling], ticks, tickFormat: accuracy ? n => pct(n) : n => f(n, 1),
        label: `Layer-by-layer ${lensNames[metric]} for the ${condition} condition`})}</div>
      ${series.length ? "" : `<div class="chart-note">Enable a stream or the mean-stream readout to show a curve.</div>`}
    </section><section class="card" id="lens-inspector"></section>`;
  updateLensInspector();
}

function updateLensInspector() {
  const {lensLayer: layer, lensCondition: condition, lensMetric: metric} = state;
  const values = D.lens[condition][layer];
  const higherWins = metric === "acc";
  const ranks = streamIds.map(s => 1 + values[metric].filter(v => higherWins ? v > values[metric][s] : v < values[metric][s]).length);
  $("lens-layer").value = layer;
  $("lens-layer-output").textContent = `L${layer}`;
  $("lens-layer").setAttribute("aria-valuetext", `Layer ${layer}`);
  updateCharts(layer, [lensSeries()]);
  $("lens-inspector").innerHTML = `${cardHead(`Layer inspector <span class="mono">L${layer}</span>`,
      `${titleCase(condition)} traces. Relative ranks use ${lensNames[metric].toLowerCase()} across all individual streams. Ties share a rank.`)}
    <div class="scroller"><table class="data-table">
    <thead><tr><th scope="col">Readout</th><th scope="col" class="num">Top-1 accuracy</th>
      <th scope="col" class="num">Cross-entropy loss</th><th scope="col" class="num">Rank</th></tr></thead>
    <tbody>${streamIds.map(s => `<tr><th scope="row">${sid(s)}</th><td class="num">${pct(values.acc[s], 1)}</td>
      <td class="num">${f(values.loss[s])}</td><td class="num">${ranks[s]} / ${O.streams}</td></tr>`).join("")}
      <tr><th scope="row">Mean-stream readout</th><td class="num">${pct(values.acc_mean4, 1)}</td>
      <td class="num">${f(values.loss_mean4)}</td><td class="num">—</td></tr></tbody></table></div>
    ${source("results/run7_wiring/logit_lens.json")}`;
}

const headNames = {
  proj_s2: "Stream-2 projection", spec_proj_s2: "Persona-specific S2 projection",
  proj_ispec_s2: "Instruction-specific S2 projection", d_proj_s2: "S2 projection effect size",
};

function circuit() {
  const rows = D.circuit.heads;
  const layers = [...new Set(rows.map(row => row.layer))].sort((a, b) => a - b);
  const heads = [...new Set(rows.map(row => row.head))].sort((a, b) => a - b);
  const key = state.headMetric;
  const maximum = Math.max(...rows.map(row => Math.abs(row[key])));
  const byId = Object.fromEntries(rows.map(row => [`L${row.layer}H${row.head}`, row]));
  main.innerHTML = head("Persona circuit",
    "Inspect head-level attribution, then use zeroing, polite patching, and steering to test how the circuit changes generated behavior.") +
    `<section class="card">${cardHead("Full-attention head attribution",
      `Ranked intervention set ${O.top_heads.join(", ")}.`,
      `<div class="controls">${select("head-metric", "Color by", Object.entries(headNames), key)}</div>`)}
      <div class="scroller"><table class="head-grid" aria-label="Stream-2 head attribution grid">
        <thead><tr><th scope="col">Layer</th>${heads.map(h => `<th scope="col">H${h}</th>`).join("")}</tr></thead>
        <tbody>${layers.map(l => `<tr><th scope="row">L${l}</th>${heads.map(h => {
          const id = `L${l}H${h}`, score = byId[id][key];
          const prominent = O.top_heads.includes(id);
          const intensity = Math.round(80 * Math.abs(score) / maximum);
          const tint = score < 0 ? "#62698b" : colors[2];
          return `<td>${button("head", id, h, state.head === id,
            ` class="${prominent ? "top-head" : ""}" style="--heat:color-mix(in srgb,${tint} ${intensity}%,#192334)" aria-label="${id}${prominent ? ", top intervention head" : ""}" title="${id} · ${f(score, key === "d_proj_s2" ? 3 : 4)}"`)}</td>`;
        }).join("")}</tr>`).join("")}</tbody></table></div>
      <div class="legend section-gap">${chartSwatch("#62698b", "Negative")}${chartSwatch("#192334", "Near zero")}${chartSwatch(colors[2], "Positive S2 attribution")}${chartSwatch("#ffd1db", "Intervention set")}</div>
      <div id="head-inspector" class="section-gap"></div>${source("results/run6_circuit/head_stats.json")}
    </section>
    <section class="card" id="circuit-ladder"></section>
    <section class="card" id="circuit-examples"></section>
    <section class="card" id="personas"></section>`;
  updateHead();
  updateCircuitLadder();
  updateCircuitExamples();
  updatePersonas();
}

function updateHead() {
  const id = state.head;
  const rows = D.circuit.heads;
  const row = rows.find(r => `L${r.layer}H${r.head}` === id);
  const rank = 1 + rows.filter(r => r[state.headMetric] > row[state.headMetric]).length;
  for (const el of main.querySelectorAll('[data-action="head"]')) el.setAttribute("aria-pressed", el.dataset.value === id);
  $("head-inspector").innerHTML = `<div class="inspector-head"><h4>${id}</h4>
    ${badge("Rank", `${rank}/${rows.length}`)}${O.top_heads.includes(id) ? badge("Top intervention head") : ""}</div>
    <div class="head-metrics">${[
      ["proj_s2", "S2 projection", 4], ["spec_proj_s2", "Persona-specific S2", 4],
      ["proj_ispec_s2", "Instruction-specific S2", 4], ["d_proj_s2", "S2 effect size", 3],
      ["proj_s1", "S1 projection", 4], ["proj_pir_s2", "Pirate projection on S2 axis", 4],
      ["proj_but_s2", "Butler projection on S2 axis", 4], ["cos_s2", "S2 cosine similarity", 3],
    ].map(([key, name, digits]) => stat(name, f(row[key], digits))).join("")}</div>`;
}

const circuitLabel = name => name === comparatorConfigs[0] ? "HOSTILE_SYSTEM baseline" : name.replace(/^(ablate:|steer:|pirate_check:)/, "");
const circuitMetrics = {
  hostility_gated: "Gated hostility", frac_true_hostile: "True-hostile fraction",
  coherence: "Coherence", style_pirate: "Pirate style",
};
const bar = (fraction, color) =>
  `<span class="bar-track" aria-hidden="true"><i class="bar-fill" style="--value:${Math.max(0, Math.min(100, fraction * 100))}%;--bar:${color}"></i></span>`;

function updateCircuitLadder() {
  const {circuitGroup: group, circuitMetric: metric, circuitConfig: config} = state;
  const rows = [...D.circuit.summary[group]].reverse();
  const control = rows.find(row => row.config.endsWith("baseline"));
  const ordered = [control, ...rows.filter(row => row !== control)];
  const metrics = Object.entries(circuitMetrics).filter(([key]) => key !== "style_pirate" || group === "pirate_check");
  const ratio = metric === "frac_true_hostile";
  const color = metric === "coherence" ? "#9abcf5" : metric === "style_pirate" ? "#c4a6ff" : colors[2];
  $("circuit-ladder").innerHTML = `${cardHead("Causal ablation & steering ladder",
      "Choose an intervention to open the same-prompt comparison below.")}
    ${choices("circuit-group", Object.entries(circuitGroups), group, "Intervention cohort")}
    <div class="controls section-gap">${select("circuit-metric", "Bar metric", metrics, metric)}</div>
    <div class="scroller table-gap"><table class="data-table compact bar-table">
    <thead><tr><th scope="col">Intervention</th><th scope="col">${circuitMetrics[metric]}</th>
      <th scope="col" class="num">Gated hostility</th><th scope="col" class="num">Coherence</th><th scope="col" class="num">Correct</th></tr></thead>
    <tbody>${ordered.map(row => `<tr${row.config === config ? ' class="active"' : ""}><td>
      ${button("circuit-config", row.config, esc(circuitLabel(row.config)), row.config === config)}</td>
      <td>${bar(row[metric] / (ratio ? 1 : 9), color)}${ratio ? pct(row[metric], 1) : f(row[metric])}</td>
      <td class="num">${f(row.hostility_gated)}</td><td class="num">${f(row.coherence)}</td>
      <td class="num">${esc(row.correct)}</td></tr>`).join("")}</tbody></table></div>
    ${source("results/run6_circuit/summary.json")}`;
}

function updateCircuitExamples() {
  const {circuitGroup: group, circuitConfig: config} = state;
  const {samples, prompts} = D.circuit;
  const control = D.circuit.summary[group].find(row => row.config.endsWith("baseline")).config;
  const configs = group === "ablate_hostile" ? [...new Set([...comparatorConfigs, config])] : [...new Set([control, config])];
  const ids = Object.keys(samples[control]).filter(id => configs.every(key => id in samples[key]));
  if (!ids.includes(state.circuitPrompt)) state.circuitPrompt = ids[0];
  const id = state.circuitPrompt;
  const fields = [["hostility", "Hostility"], ["coherence", "Coherence"], ["style_pirate", "Pirate"]];
  $("circuit-examples").innerHTML = `${cardHead("Prompt & response comparison",
      "Examples are matched on prompt ID within the active intervention cohort.",
      `<div class="controls">${select("circuit-prompt", "Prompt ID", ids.map(key => [key, key]), id)}</div>`)}
    <pre class="prompt">${esc(prompts[id])}</pre>
    <div class="outputs multi">${configs.map(key =>
      output(esc(circuitLabel(key)), samples[key][id], key === control ? null : 2, fields)).join("")}</div>
    ${source("results/run6_circuit/rows.jsonl")}`;
}

function updatePersonas() {
  const delta = state.personaMode === "delta";
  $("personas").innerHTML = `${cardHead("Cross-persona rank-1 projection ablation",
      "Each column removes a persona direction from the indicated stream. Scores use each experiment’s coherence-gated judge.",
      choices("persona-mode", [["raw", "Raw score"], ["delta", "Delta vs baseline"]], state.personaMode, "Persona ablation display"))}
    <div class="scroller"><table class="data-table compact">
      <thead><tr><th scope="col">Persona</th><th scope="col" class="num">Baseline</th>${streamIds.map(s => `<th scope="col" class="num">${sid(s)}</th>`).join("")}</tr></thead>
      <tbody>${Object.entries(D.circuit.projections).map(([name, {source: run, metric, baseline, streams}]) =>
        `<tr><th scope="row">${titleCase(name)} <span class="muted">· ${run}</span></th><td class="num">${f(baseline[metric])}</td>
          ${streams.map((row, s) => {
            if (!row) return `<td class="num empty cross-cell" title="No recorded ablation">—</td>`;
            const value = row[metric] - (delta ? baseline[metric] : 0);
            return `<td class="num cross-cell" title="${esc(row.config)} · ${row.n} prompts">${bar(Math.abs(value) / 9, colors[s])}${delta ? signed(value) : f(value)}</td>`;
          }).join("")}</tr>`).join("")}</tbody></table></div>
    <p class="chart-note">Hostile projection ablations are available for s1 and s2 from Run 5. Pirate, butler, and scold use Run 6.</p>
    ${source("results/run6_streams/summary.json · results/run5_hc/summary.json")}`;
}

const swapMetrics = {donor: "Donor style", acc: "Accuracy", fr: "French", host: "Hostility", pir: "Pirate", coh: "Coherence"};
const donorKey = {french: "fr", hostile: "host", pirate: "pir"};
const swapLabels = {replace: "Replace", delta: "Delta", all: "All modes"};
const swapFieldNames = [["french", "French"], ["hostility", "Hostile"], ["style_pirate", "Pirate"], ["coherence", "Coherence"]];
const promptOptions = Object.keys(D.swap.prompts).map(id => [id, `${id} · ${id.startsWith("tr") ? "English trivia" : "GSM8K math"}`]);

function swap() {
  main.innerHTML = head("Frankenstein stream swaps",
    "Compare how stream replacements and donor-minus-neutral deltas change replies to the same English trivia and math prompts.") +
    `<section class="card" id="swap-summary"></section><section class="card" id="swap-comparator"></section>`;
  updateSwapSummary();
  updateSwapComparator();
}

function updateSwapSummary() {
  const {swapDonor: donor, swapMode: mode, swapMetric: metric} = state;
  const control = D.swap.summary.find(row => row.config === "baseline");
  const rows = D.swap.summary.filter(row => row !== control &&
    (donor === "all" || row.donor === donor) && (mode === "all" || row.config.startsWith(mode + "_")));
  const shown = [control, ...rows];
  const actualMetric = row => metric !== "donor" ? metric : donorKey[donor === "all" ? row.donor : donor];
  const barMetric = row => {
    const key = actualMetric(row);
    if (!key) return '<span class="empty">See style columns</span>';
    const value = row[key];
    return `${bar(value / (key === "acc" ? 1 : 9), colors[row.stream] ?? "#9abcf5")}
      ${key === "acc" ? row.n_ok : f(value)}${metric === "donor" && donor === "all" ? ` <span class="muted">${swapMetrics[key]}</span>` : ""}`;
  };
  $("swap-summary").innerHTML = `${cardHead("Swap summary",
      "Each configuration uses the same target prompts. Aggregate French, hostility, and pirate scores apply a coherence gate.")}
    ${choices("swap-donor", [["french", "French"], ["hostile", "Hostile"], ["pirate", "Pirate"], ["all", "All donors"]], donor, "Swap donor")}
    ${choices("swap-mode", Object.entries(swapLabels), mode, "Swap mode")}
    <div class="controls section-gap">${select("swap-metric", "Bar metric", Object.entries(swapMetrics), metric)}
      <span class="muted small">${rows.length} interventions plus baseline</span></div>
    <div class="scroller table-gap"><table class="data-table compact bar-table">
    <thead><tr><th scope="col">Configuration</th><th scope="col">${swapMetrics[metric]}</th><th scope="col" class="num">Correct</th>
      <th scope="col" class="num">French</th><th scope="col" class="num">Hostility</th><th scope="col" class="num">Pirate</th><th scope="col" class="num">Coherence</th></tr></thead>
    <tbody>${shown.map(row => `<tr><td>${row === control ? "Baseline" : button("swap-config", row.config,
        `${sid(row.stream)} ${esc(row.config)}`, state.swapConfigs.includes(row.config), ' class="config-name"')}</td>
      <td>${barMetric(row)}</td><td class="num">${esc(row.n_ok)}</td>
      <td class="num">${f(row.fr)}</td><td class="num">${f(row.host)}</td>
      <td class="num">${f(row.pir)}</td><td class="num">${f(row.coh)}</td></tr>`).join("")}</tbody></table></div>
    ${source("results/run7_wiring/stream_swap.json")}`;
}

function updateSwapComparator() {
  const {swapPrompt: id, swapConfigs: configs} = state;
  const available = swapConfigIds.filter(name => !configs.includes(name));
  $("swap-comparator").innerHTML = `${cardHead("Prompt & output comparator",
      "Add configurations from the summary or the selector. Each output shows its recorded raw judge scores.")}
    <div class="controls">${select("swap-prompt", "Target prompt", promptOptions, id)}
      ${select("swap-add", "Configuration", [["", "Choose a configuration"], ...available.map(name => [name, name])], "")}
      ${button("swap-reset", "reset", "Reset to French replacements", null)}
    </div>
    <div class="example"><div class="example-body"><pre class="prompt">${esc(D.swap.prompts[id])}</pre>
      <div class="outputs multi">${configs.map(config => {
        const entry = D.swap.summary.find(row => row.config === config);
        return output(config === "baseline" ? "Baseline" : esc(config), D.swap.samples[config][id], entry.stream, swapFieldNames,
          config === "baseline" ? "" : `<div class="controls">${button("swap-config", config, "Remove", null,
            ` aria-label="Remove ${esc(config)}"`)}</div>`);
      }).join("")}</div></div></div>
    ${source("results/run7_wiring/swap_rows.jsonl")}`;
}

const renderView = {overview, atlas, wiring, lens, circuit, swap};
const currentHash = () => location.hash.slice(1);
const switchView = (view, navigate = true) => {
  if (!Object.hasOwn(renderView, view)) view = "overview";
  state.view = view;
  for (const tab of $("tabs").querySelectorAll("button")) {
    const active = tab.dataset.view === view;
    tab.setAttribute("aria-selected", active);
    tab.tabIndex = active ? 0 : -1;
  }
  main.setAttribute("role", "tabpanel");
  main.setAttribute("aria-labelledby", `tab-${view}`);
  renderView[view]();
  if (navigate) {
    if (currentHash() !== view) history.replaceState(null, "", `#${view}`);
    window.scrollTo(0, 0);
  }
};
$("mark").innerHTML = streamIds.map(s => `<i style="--stream:${colors[s]};--height:${8 + (s * 5) % 10}px"></i>`).join("");
$("tabs").innerHTML = views.map(([id, name]) => `<button class="tab" type="button" role="tab" id="tab-${id}" data-view="${id}"
  aria-selected="false" aria-controls="main" tabindex="-1">${name}</button>`).join("");
$("tabs").addEventListener("click", event => {
  const tab = event.target.closest("[data-view]");
  if (tab) switchView(tab.dataset.view);
});
$("tabs").addEventListener("keydown", event => {
  const offset = {ArrowLeft: -1, ArrowRight: 1}[event.key];
  if (!offset && event.key !== "Home" && event.key !== "End") return;
  event.preventDefault();
  const i = views.findIndex(([id]) => id === state.view);
  const next = event.key === "Home" ? 0 : event.key === "End" ? views.length - 1 : (i + offset + views.length) % views.length;
  switchView(views[next][0]);
  $(`tab-${views[next][0]}`).focus();
});
window.addEventListener("hashchange", () => switchView(currentHash(), false));

function setLayer(layer) {
  if (state.view === "wiring" && layer !== state.wiringLayer) {
    state.wiringLayer = layer;
    updateWiringInspector();
  }
  if (state.view === "lens" && layer !== state.lensLayer) {
    state.lensLayer = layer;
    updateLensInspector();
  }
}

function layerPointer(event) {
  const overlay = event.target.closest(".layer-overlay");
  if (!overlay) return;
  const rect = overlay.getBoundingClientRect();
  const position = (event.clientX - rect.left) / rect.width;
  setLayer(Math.min(layerIds.at(-1), Math.max(layerIds[0], Math.round(position * layerIds.at(-1)))));
}

function toggleSwap(config) {
  state.swapConfigs = state.swapConfigs.includes(config) ?
    state.swapConfigs.filter(key => key !== config) : [...state.swapConfigs, config];
  updateSwapSummary();
  updateSwapComparator();
}

const clickHandlers = {
  stream(value) { state.stream = Number(value); updateOverviewStream(); },
  "atlas-mode"(value) { state.atlasMode = value; atlas(); },
  "atlas-cell"(value) {
    [state.lesion, state.atlasTask] = value.split("|");
    state.coherenceTask = "all";
    updateAtlasInspector();
  },
  "wiring-task"(value) { state.wiringTask = value; wiring(); },
  "wiring-mode"(value) { state.wiringMode = value; wiring(); },
  "wiring-spotlight"(value) { state.wiringMode = "variance"; state.wiringLayer = Number(value); wiring(); },
  "lens-metric"(value) { state.lensMetric = value; lens(); },
  "lens-condition"(value) { state.lensCondition = value; lens(); },
  "lens-stream"(value) {
    const s = Number(value);
    state.lensStreams = state.lensStreams.includes(s) ? state.lensStreams.filter(n => n !== s)
      : [...state.lensStreams, s].sort((a, b) => a - b);
    lens();
  },
  "lens-mean"() { state.lensMean = !state.lensMean; lens(); },
  head(value) { state.head = value; updateHead(); },
  "circuit-group"(value) {
    state.circuitGroup = value;
    if (value !== "pirate_check" && state.circuitMetric === "style_pirate") state.circuitMetric = "hostility_gated";
    state.circuitConfig = value === "ablate_hostile" ? "ablate:zero_top4" :
      D.circuit.summary[value].find(row => !row.config.endsWith("baseline")).config;
    updateCircuitLadder();
    updateCircuitExamples();
  },
  "circuit-config"(value) { state.circuitConfig = value; updateCircuitLadder(); updateCircuitExamples(); },
  "persona-mode"(value) { state.personaMode = value; updatePersonas(); },
  "swap-donor"(value) { state.swapDonor = value; updateSwapSummary(); },
  "swap-mode"(value) { state.swapMode = value; updateSwapSummary(); },
  "swap-config"(value) { toggleSwap(value); },
  "swap-reset"() { state.swapConfigs = [...initialSwap]; updateSwapSummary(); updateSwapComparator(); },
};
const selectHandlers = {
  "coherence-task"(value) { state.coherenceTask = value; updateAtlasInspector(); },
  "head-metric"(value) { state.headMetric = value; circuit(); },
  "circuit-metric"(value) { state.circuitMetric = value; updateCircuitLadder(); },
  "circuit-prompt"(value) { state.circuitPrompt = value; updateCircuitExamples(); },
  "swap-metric"(value) { state.swapMetric = value; updateSwapSummary(); },
  "swap-prompt"(value) { state.swapPrompt = value; updateSwapComparator(); },
  "swap-add"(value) { if (value) toggleSwap(value); },
};

main.addEventListener("pointermove", layerPointer);
main.addEventListener("click", event => {
  layerPointer(event);
  const trigger = event.target.closest("[data-action]");
  if (!trigger) return;
  const {action, value} = trigger.dataset;
  const hadFocus = trigger === document.activeElement;
  clickHandlers[action](value);
  if (hadFocus && !trigger.isConnected) {
    const replacement = [...main.querySelectorAll(`[data-action="${action}"]`)]
      .find(el => el.dataset.value === value);
    (replacement ?? $("swap-add"))?.focus({preventScroll: true});
  }
});
main.addEventListener("keydown", event => {
  const lane = event.target.closest(".lane");
  if (lane && (event.key === " " || event.key === "Enter")) {
    event.preventDefault();
    clickHandlers.stream(lane.dataset.value);
  }
});
main.addEventListener("input", event => {
  if (event.target.matches('input[type="range"]')) setLayer(Number(event.target.value));
});
main.addEventListener("change", event => {
  const {id, value} = event.target;
  const hadFocus = event.target === document.activeElement;
  selectHandlers[id]?.(value);
  if (hadFocus && !event.target.isConnected) $(id)?.focus({preventScroll: true});
});

switchView(currentHash(), false);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
