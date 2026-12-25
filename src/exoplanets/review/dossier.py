"""The evidence report of one candidate: report.md, its six plots and the ExoFOP upload row."""
import html
from datetime import datetime, timezone
from pathlib import Path

from .. import timeconv
from . import plots
from .build import CHECK_HEAD, EVENT_HEAD, FIGURES, NO_ROWS, NOVELTY_HEAD, OFFSET_NOTE, check_rows, event_rows, \
    identity, load_run, novelty_rows, num, period_text, epoch_text, verdict_text, warnings

NOTE_MAX = 120
ROUTES = ("Planet Hunters TESS", "TSTPC", "exofop-support@ipac.caltech.edu", "TFOP membership", "a paper")
REPORTING = ("ExoFOP accepts community candidates (CTOIs) only after they are published in a refereed journal, and an "
             "upload needs ExoFOP's approval. Until then, report the candidate through one of these routes:")


def md_table(head, rows):
    cell = lambda x: html.escape(str(x), quote=False).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    lines = ["| " + " | ".join(map(cell, head)) + " |", "|" + " --- |" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(map(cell, r)) + " |" for r in rows]) + "\n"


def exofop_row(item, today):
    """The ExoFOP header line and the candidate's row, both without a newline."""
    header = Path(__file__).with_name("exofop_header.txt").read_text(encoding="utf-8").strip()
    c, a = item.cand, item.a
    snr = f"{c.snr:.1f}"
    if c.kind == "periodic":
        notes = f"Periodic candidate, {len(c.events)} transits, SNR {snr}"
    elif c.kind == "duo":
        notes = f"Duo, SNR {snr}, P = dT/n: " + ", ".join(f"{p:.3f}" for p in c.aliases) + " d"
    else:
        notes = f"Single transit, SNR {snr}, period unknown"
    err = lambda x: "" if x is None else f"{x:.6f}"
    f = dict(target=f"TIC{c.tic}.01", flag="newctoi", disp="PC",
             period=f"{a['period']:.6f}" if c.kind == "periodic" else "",
             period_unc=err(a["period_err"]) if c.kind == "periodic" else "",
             epoch=f"{timeconv.btjd_to_bjd(a['epoch']):.6f}", epoch_unc=err(a["epoch_err"]),
             depth=f"{a['depth'] * 1e6:.1f}", duration=f"{a['T'] * 24:.3f}",
             tag=f"{today}_USERNAME_tess-search_00001", prop_period="0",
             notes=notes.encode("ascii", "replace").decode()[:NOTE_MAX])
    clean = lambda v: v.replace("|", " ").replace("\r", " ").replace("\n", " ")
    return header, "|".join(clean(f.get(k, "")) for k in header.split("|"))


def write_dossier(run_dir, cand_id):
    """Write run_dir/dossiers/{id}/ (report.md, the six PNGs, exofop_row.txt); returns the report path. ValueError
    when the candidate cannot be analysed."""
    run_dir = Path(run_dir)
    item = load_run(run_dir, only=cand_id)[0]
    if item.error:
        raise ValueError(f"{cand_id}: {item.error}")
    c, a = item.cand, item.a
    out = run_dir / "dossiers" / cand_id
    plots.draw_all(item.star, c, a, item.results, out)
    now = datetime.now(timezone.utc)
    header, row = exofop_row(item, now.strftime("%Y%m%d"))
    (out / "exofop_row.txt").write_text(header + "\n" + row + "\n", encoding="utf-8")

    cand_rows = [("Kind", c.kind)]
    if c.kind == "periodic":
        cand_rows.append(("Period (d)", period_text(item)))
    cand_rows += [("Epoch (BJD_TDB)", epoch_text(item)), ("Depth (ppm)", f"{a['depth'] * 1e6:.0f}"),
                  ("Duration (h)", f"{a['T'] * 24:.2f}"), ("SNR", f"{c.snr:.1f}"), ("SDE", num(c.sde, ".1f")),
                  ("Checks verdict", verdict_text(item)), ("Novelty label", item.label)]
    nov = (OFFSET_NOTE + "\n\n" + md_table(NOVELTY_HEAD, novelty_rows(item.matches)) if item.matches
           else NO_ROWS + "\n")
    parts = [f"# Evidence report: {cand_id}\n\nWritten {now.strftime('%Y-%m-%d')} (UTC) from run {run_dir.name}.\n",
             "## Reporting\n\n" + REPORTING + "\n\n" + "".join(f"- {r}\n" for r in ROUTES)
             + "\nBefore any upload, complete these fields of the ExoFOP row: `USERNAME` in `tag`, the `paper` URL, "
               "and the `.01` suffix of `target`, which must be checked against the TIC's existing CTOIs.\n",
             "## Identity\n\n" + md_table(["Field", "Value"], identity(item)),
             "## Candidate\n\n" + md_table(["Field", "Value"], cand_rows),
             f"## Novelty (catalog snapshot {item.catalog_day})\n\n" + nov,
             "## Transit events\n\n" + md_table(EVENT_HEAD, event_rows(item))]
    if c.kind == "duo":
        parts.append("## Possible periods\n\nP = dT/n, where dT is the time between the two transits and n a whole "
                     "number of cycles.\n\n" + "".join(f"- {p:.4f} d\n" for p in c.aliases))
    parts.append(f"## Checks (verdict: {item.verdict})\n\n" + md_table(CHECK_HEAD, check_rows(item.results)))
    parts.append("## Plots\n\n" + "\n".join(f"![{cap}]({n}.png)\n" for n, cap in FIGURES))
    parts.append("## ExoFOP row\n\n```text\n" + header + "\n" + row + "\n```\n")
    warn = warnings(item)
    if warn:
        parts.append("## Warnings\n\n" + "".join(f"- {w}\n" for w in warn))
    report = out / "report.md"
    report.write_text("\n".join(parts), encoding="utf-8")
    return report
