"""Self-contained HTML + JSON quality report."""
from __future__ import annotations

import html
import json


def _svg_scan(scan, w=420, h=220):
    ang, qm, mm = scan["angle"], scan["qm"], scan["mm"]
    if not ang:
        return ""
    ymax = max(max(qm), max(mm), 1.0)
    ymax = min(ymax, 25.0)
    x0, x1, y0, y1 = 48, w - 12, h - 30, 12

    def X(a):
        return x0 + (a + 180) / 360 * (x1 - x0)

    def Y(e):
        return y0 - min(e, ymax) / ymax * (y0 - y1)

    def path(vals):
        return " ".join(f"{'M' if i == 0 else 'L'}{X(a):.1f},{Y(v):.1f}" for i, (a, v) in enumerate(zip(ang, vals)))
    ticks = "".join(f'<text x="{X(a):.0f}" y="{h - 12}" class="t" text-anchor="middle">{a}</text>'
                    for a in (-180, -90, 0, 90, 180))
    yt = "".join(f'<text x="{x0 - 6}" y="{Y(v) + 4:.0f}" class="t" text-anchor="end">{v:g}</text>'
                 for v in (0, round(ymax / 2), round(ymax)))
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
            f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" class="ax"/><line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" class="ax"/>'
            f'{ticks}{yt}<path d="{path(qm)}" class="qm"/><path d="{path(mm)}" class="mm"/>'
            f'<text x="{x1}" y="{y1 + 10}" text-anchor="end" class="t"><tspan class="qmt">QM</tspan>  '
            f'<tspan class="mmt">MM</tspan>  kcal/mol vs dihedral (deg)</text></svg>')


def _assign_text(a):
    if a.get("scheme") == "cgenff":
        return f"param penalty {a['max_penalty']:.1f}, charge penalty {a['max_charge_penalty']:.1f}"
    if a.get("scheme") == "parmchk2":
        return f"{a['n_guessed']} guessed terms (max parmchk2 penalty {a['max_penalty']:.1f}), {len(a['missing'])} missing"
    return "SMIRKS-based, no penalty concept"


def write(path_html, path_json, summary):
    json.dump(summary, open(path_json, "w"), indent=2, default=float)
    e = html.escape
    multi = len(summary["atom_names"]) > 1
    rows = []
    for r in summary["routes"]:
        best = " best" if r["kind"] == summary["recommended"] else ""
        for k, lg in enumerate(r["ligands"]):
            scans = "; ".join(f"{s['rmse']:.2f}" for s in lg.get("scans", [])) or "n/a"
            geo = f"{lg['geom_rmsd']:.3f}" if lg.get("geom_rmsd") is not None else "n/a"
            route_cell = (f"<td rowspan='{len(r['ligands'])}'>{e(r['ff_label'])}</td>" if k == 0 else "")
            score_cell = (f"<td rowspan='{len(r['ligands'])}'><b>{r['score']}</b></td>" if k == 0 else "")
            rows.append(f"<tr class='{best}'>{route_cell}<td>{e(lg['resname'])}</td><td>{e(_assign_text(lg.get('assign') or {}))}</td>"
                        f"<td>{len(lg.get('charge_flags', []))}</td><td>{geo}</td><td>{scans}</td>{score_cell}</tr>")
    flags = "".join(f"<li><b>{e(r['ff_label'])}</b> {e(lg['resname'])}: {e(f)}</li>" for r in summary["routes"]
                    for lg in r["ligands"] for f in lg.get("charge_flags", [])) or "<li>None</li>"
    worst = ""
    for r in summary["routes"]:
        for lg in r["ligands"]:
            a = lg.get("assign") or {}
            if a.get("worst"):
                worst += f"<h4>{e(r['ff_label'])} — {e(lg['resname'])}</h4><ul>" + "".join(
                    f"<li>{e(str(t))} : penalty {p:g}</li>" for p, t in a["worst"]) + "</ul>"
    charges = ""
    for res, names in summary["atom_names"].items():
        cols = {r["ff_label"]: lg["charges"] for r in summary["routes"] for lg in r["ligands"] if lg["resname"] == res}
        heads = "".join(f"<th>{e(k)}</th>" for k in cols)
        body = ""
        for i, n in enumerate(names):
            vals = [cols[k][i] for k in cols]
            cls = " class='warn'" if max(vals) - min(vals) > 0.3 else ""
            body += f"<tr{cls}><td>{e(n)}</td>" + "".join(f"<td>{v:+.3f}</td>" for v in vals) + "</tr>"
        charges += (f"<h3>{e(res)}</h3>" if multi else "") + f"<table><tr><th>Atom</th>{heads}</tr>{body}</table>"
    if charges:
        charges = ("<h2>Ligand charges by route</h2><p>Rows where the routes disagree by more than 0.3 e are "
                   "highlighted.</p>" + charges)
    plots = ""
    for r in summary["routes"]:
        for lg in r["ligands"]:
            for s in lg.get("scans", []):
                plots += (f"<figure><figcaption>{e(r['ff_label'])} — {e(lg['resname'])} dihedral {s['atoms']} — RMSE "
                          f"{s['rmse']:.2f} kcal/mol</figcaption>{_svg_scan(s)}</figure>")
    geom_ref = "; ".join(f"{k}: {v}" for k, v in summary["geom_ref"].items())
    val = "".join(f"<li>{e(k)}: {e(v)}</li>" for k, v in summary.get("validation", {}).items())
    notes = "".join(f"<li>{e(n)}</li>" for n in summary.get("notes", []))
    built = "".join(f"<li><code>{e(p)}</code></li>" for p in summary.get("built", []))
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ligtop report: {e(summary['name'])}</title>
<style>
body{{font:14px/1.5 -apple-system,system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#1d1d1f}}
table{{border-collapse:collapse;margin:1em 0}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}
tr.best{{background:#e6f4ea}}tr.warn{{background:#fff4e5}}code{{background:#f2f2f2;padding:1px 4px}}
figure{{display:inline-block;margin:0 1em 1em 0}}.ax{{stroke:#888}}.qm{{fill:none;stroke:#1a73e8;stroke-width:2}}
.mm{{fill:none;stroke:#d93025;stroke-width:2;stroke-dasharray:5 3}}.t{{font-size:11px;fill:#555}}.qmt{{fill:#1a73e8}}.mmt{{fill:#d93025}}
@media (prefers-color-scheme: dark){{body{{background:#1d1d1f;color:#eee}}tr.best{{background:#1e3a26}}tr.warn{{background:#3d2e14}}code{{background:#333}}td,th{{border-color:#555}}}}
</style></head><body>
<h1>ligtop report: {e(summary['name'])}</h1>
<p><b>Recommended:</b> {e(summary['recommended_label'])}. {e(summary['recommend_reason'])}</p>
<h2>Route comparison</h2>
<table><tr><th>Route</th><th>Ligand</th><th>Parameter assignment</th><th>Charge problems</th><th>Geometry RMSD (Å)</th>
<th>Torsion RMSE (kcal/mol)</th><th>Route score (lower is better)</th></tr>{''.join(rows)}</table>
<p>Score = assignment (CGenFF &gt;50: 6, 10–50: 2, per penalty type; parmchk2: 3 per missing term) + 10 per charge problem
+ 10 × geometry RMSD + 5 × torsion RMSE, summed over the ligands. Geometry reference: {e(geom_ref)}.</p>
<h2>Charge problems</h2><ul>{flags}</ul>
<h2>Worst guessed parameters</h2>{worst or '<p>None reported.</p>'}
{('<h2>Torsion scans (QM vs MM)</h2>' + plots) if plots else ''}
{charges}
<h2>Conversion checks</h2><ul>{val or '<li>not run</li>'}</ul>
<h2>Built systems</h2><ul>{built}</ul>
<h2>Notes</h2><ul>{notes}</ul>
</body></html>"""
    open(path_html, "w").write(doc)
