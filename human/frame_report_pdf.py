"""Render the VBL and independently decoded photodiode summary on one page."""

from html import escape

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle


INK = "#142c3d"
MUTED = "#536b79"
TEAL = "#087e87"
GRID = "#dfe8ea"


def optical_timing_summary(trials, events):
    decoded = trials.loc[trials.reliable] if len(trials) else trials
    result = dict(affected=0, decoded=len(decoded), elapsed=0, missed=0,
                  late_min=0, late_max=0, intervals=0, longest_gap=None)
    if decoded.empty:
        return result
    # Coverage end is exclusive. Both methods count elapsed periods between
    # the first and last included refresh starts.
    durations = decoded.coverageEndAdcSec - decoded.coverageStartAdcSec
    slots = (durations / decoded.gridPeriodSec).round()
    if slots.isna().any() or slots.lt(2).any():
        raise ValueError("Each decoded trial must cover at least two refresh starts")
    elapsed = int((slots - 1).sum())
    result.update(elapsed=elapsed, intervals=elapsed)
    if events.empty:
        return result
    joined = events.merge(decoded[["trialIndex", "gridPeriodSec"]], on="trialIndex", validate="many_to_one")
    expected = joined.expectedRunSlots.to_numpy(dtype=int)
    extra = joined.estimatedMissedSlots.to_numpy(dtype=int)
    if (len(joined) != len(events) or (expected < 1).any() or (extra < 1).any()
            or not (joined.observedRunSlots == expected + extra).all()):
        raise ValueError("Inconsistent detected optical runs")
    missed = int(extra.sum())
    if missed != int(decoded.nExtraSlots.sum()) or missed >= elapsed:
        raise ValueError("Optical trial and event counts differ")
    # The extras can all extend one intended bit, or spread across the run.
    period_ms = joined.gridPeriodSec.to_numpy() * 1000
    lower = ((1 + np.ceil(extra / expected)) * period_ms).max()
    upper = ((1 + extra) * period_ms).max()
    result.update(
        affected=joined.trialIndex.nunique(), elapsed=elapsed, missed=missed, late_min=len(joined),
        late_max=int(np.minimum(expected, extra).sum()), intervals=elapsed - missed,
        longest_gap=(lower, upper),
    )
    return result


def _format_range(low, high, format_value):
    a, b = format_value(low), format_value(high)
    return a if a == b else f"{a}-{b}"


def _style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=8)


def _save(fig, path):
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=200, facecolor="white")


def _vbl_raster(recordings, events, path, height):
    fig = Figure(figsize=(8, 8 * height / 520))
    if len(recordings) <= 3:
        axes = fig.subplots(1, len(recordings), sharex=True, squeeze=False)[0]
        for rec, axis in zip(recordings, axes):
            points = events.loc[events.session.eq(rec.label)]
            axis.scatter(points.startFromGoSec, points.trialIndex,
                         s=8 + 5 * points.estimatedMissedSlots, c=TEAL, alpha=.65, linewidths=0)
            axis.set_title(rec.label, loc="left", fontsize=10, color=INK, weight="bold")
            if len(points):
                axis.set_ylim(points.trialIndex.max() + 1, 0)
            axis.grid(alpha=.2)
            _style_axis(axis)
        axes[0].set_ylabel("Saved trial index", fontsize=9, color=INK)
    else:
        axis = fig.subplots()
        for row, rec in enumerate(recordings):
            points = events.loc[events.session.eq(rec.label)]
            axis.scatter(points.startFromGoSec, np.full(len(points), row),
                         s=7 + 4 * points.estimatedMissedSlots, c=TEAL, alpha=.55, linewidths=0)
        axis.set_yticks(range(len(recordings)), [rec.label for rec in recordings])
        axis.set_ylim(len(recordings) - .5, -.5)
        axis.set_ylabel("Recording", fontsize=9, color=INK)
        axis.grid(alpha=.2)
        _style_axis(axis)
    fig.supxlabel("Time from first active VBL (s)", y=.015, fontsize=9, color=INK)
    fig.tight_layout(rect=(0, .05, 1, 1), pad=.7)
    _save(fig, path)


class Report:
    def __init__(self, output, n_sessions, n_labels, raster_height):
        self.height = max(792, 365 + 58 * n_sessions + 28 * n_labels + raster_height)
        self.pdf = Canvas(str(output), pagesize=(612, self.height))
        self.pdf.setTitle("Missed display refreshes | CoPs")
        self.body = ParagraphStyle(
            "body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=colors.HexColor(INK)
        )
        self.small = ParagraphStyle(
            "note", parent=self.body, fontSize=9, leading=12.7, textColor=colors.HexColor(MUTED)
        )

    def header(self):
        self.pdf.setFillColor(colors.HexColor(MUTED))
        self.pdf.setFont("Helvetica-Bold", 9)
        self.pdf.drawString(46, self.height - 44, "CoPs HUMAN TASK  /  DISPLAY TIMING")
        self.pdf.setFillColor(colors.HexColor(INK))
        self.pdf.setFont("Helvetica-Bold", 25)
        self.pdf.drawString(46, self.height - 78, "Missed display refreshes")
        self.pdf.setStrokeColor(colors.HexColor(GRID))
        self.pdf.line(46, 42, 566, 42)
        self.pdf.setFont("Helvetica", 8)
        self.pdf.setFillColor(colors.HexColor(MUTED))
        self.pdf.drawString(46, 28, "Display timing audit  |  Completed and scored main trials")
        return self.height - 99

    def paragraph(self, text, y, small=False):
        item = Paragraph(text, self.small if small else self.body)
        _, h = item.wrap(520, 500)
        if y - h < 48:
            raise ValueError("Report text would overlap the footer")
        item.drawOn(self.pdf, 46, y - h)
        return y - h - 9

    def heading(self, label, y):
        self.pdf.setFillColor(colors.HexColor(TEAL))
        self.pdf.setFont("Helvetica-Bold", 12)
        self.pdf.drawString(46, y - 12, label)
        return y - 22

    def table(self, rows, optical, y):
        columns = ["Run", "Trials affected", "Late / intervals", "Missed / slots", "Missed rate", "Longest gap"]
        if optical:
            columns[2] += " (est.)"
        row_label = ParagraphStyle("run_label", parent=self.small, fontName="Helvetica-Bold", leading=11)
        rows = [[Paragraph(escape(row[0]), row_label), *row[1:]] for row in rows]
        table = Table([columns, *rows], colWidths=[94, 77, 108, 99, 65, 77],
                      minRowHeights=[26] + [20] * len(rows))
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef4f5")]),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9.2),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ]))
        _, h = table.wrap(520, self.height)
        if y - h < 48:
            raise ValueError("Report table would overlap the footer")
        table.drawOn(self.pdf, 46, y - h)
        return y - h - 7

    def image(self, path, y, height):
        if y - height < 48:
            raise ValueError("Report raster would overlap the footer")
        self.pdf.drawImage(str(path), 46, y - height, width=520, height=height, mask="auto")
        return y - height - 8


def write_frame_report(output, recordings, vbl_summary, vbl_events, diode_trials, diode_events):
    repeated = [rec for rec in recordings if rec.label != rec.subject]
    raster_height = max(172, 44 + 12 * len(recordings)) if len(vbl_events) else 0
    report = Report(output, len(recordings), len(repeated), raster_height)
    unavailable = ["Unavailable", "-", "-", "-", "-"]
    by_session = {row.session: row for row in vbl_summary.itertuples(index=False)}
    rows = []
    for rec in recordings:
        trial = by_session.get(rec.label)
        if trial is None or not trial.nUsableTrials:
            rows.append([rec.label, *unavailable])
            continue
        gap = f"{trial.longestGapMs:.2f} ms" if trial.nLateIntervals else "None detected"
        rows.append([
            rec.label, f"{trial.nTrialsAffected} / {trial.nUsableTrials}",
            f"{trial.nLateIntervals:,} / {trial.nOnGridIntervals:,}",
            f"{trial.nMissedSlots:,} / {trial.nElapsedSlots:,}", f"{trial.missedSlotFraction:.3%}", gap,
        ])
    y = report.heading("VBL timing", report.header())
    y = report.table(rows, False, y)
    vbl_note = "Denominators count usable trials, accepted GO flip intervals, and elapsed refresh slots."
    if not vbl_summary.empty:
        n_scored_target_trials = int(vbl_summary.nTrialsWithTargetSteps.sum())
        if n_scored_target_trials:
            n_skips = int(vbl_summary.nSkippedTargetSteps.sum())
            vbl_note += f" The logs show {n_skips:,} skipped target steps."
        n_off_grid = int(vbl_summary.nOffGridIntervals.sum())
        n_unavailable = int(vbl_summary.nUnavailableTrials.sum())
        if n_off_grid or n_unavailable:
            vbl_note += (
                f" Excluded {n_off_grid:,} off-grid intervals and "
                f"{n_unavailable:,} trials with unavailable VBL timing."
            )
    y = report.paragraph(vbl_note, y, small=True)

    y = report.heading("Independent photodiode timing", y - 5)
    rows = []
    n_decoded = 0
    for rec in recordings:
        trials = diode_trials.loc[diode_trials.recording.eq(rec.label)] if len(diode_trials) else diode_trials
        events = diode_events.loc[diode_events.recording.eq(rec.label)] if len(diode_events) else diode_events
        timing = optical_timing_summary(trials, events)
        n_decoded += timing["decoded"]
        if not timing["decoded"]:
            rows.append([rec.label, *unavailable])
            continue
        late = _format_range(timing["late_min"], timing["late_max"], lambda n: f"{n:,}")
        gap = "None detected"
        if timing["longest_gap"]:
            gap = _format_range(*timing["longest_gap"], lambda n: f"{n:.1f}") + " ms"
        rows.append([
            rec.label, f'{timing["affected"]} / {timing["decoded"]}',
            f'{late} / {timing["intervals"]:,}', f'{timing["missed"]:,} / {timing["elapsed"]:,}',
            f'{timing["missed"] / timing["elapsed"]:.3%}', gap,
        ])
    y = report.table(rows, True, y)
    y = report.paragraph(
        f"The diode decoded {n_decoded:,} of {len(diode_trials):,} main trials. Intervals are estimated from decoded "
        "updates. The rate uses extra slots divided by elapsed slots in the decoded coverage.", y, small=True)
    if raster_height:
        path = output.parent / "vbl_raster.png"
        _vbl_raster(recordings, vbl_events, path, raster_height)
        y = report.heading("Timing of VBL gaps", y - 5)
        y = report.image(path, y, raster_height)
        y = report.paragraph("Each dot marks a VBL gap. Larger dots indicate more missed slots.", y, small=True)
    for rec in repeated:
        short_name = rec.path.name.split(".t", 1)[0]
        date_folder = rec.path.parent.parent.name if rec.path.parent.name.casefold() == "experimental" else rec.path.parent.name
        y = report.paragraph(f"{escape(rec.label)}  |  {escape(date_folder)} / {escape(short_name)}", y, small=True)
    report.pdf.save()
