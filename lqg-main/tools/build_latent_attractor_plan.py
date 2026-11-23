from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "0.6_buildLatentAttract_analysis_plan.docx"


def set_cell_fill(cell, color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), color)


def set_cell_margins(cell, top=100, start=120, bottom=100, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start),
                          ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="D9D9D9", size="6"):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


def add_heading(doc, text, level=1):
    paragraph = doc.add_heading(text, level=level)
    keep_with_next(paragraph)
    return paragraph


def add_bullet(doc, text, level=0):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    paragraph = doc.add_paragraph(text, style=style)
    paragraph.paragraph_format.space_after = Pt(3)
    return paragraph


def add_number(doc, text, level=0):
    style = "List Number" if level == 0 else "List Number 2"
    paragraph = doc.add_paragraph(text, style=style)
    paragraph.paragraph_format.space_after = Pt(4)
    return paragraph


def format_table(table, widths=None):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            if widths:
                cell.width = Inches(widths[column_index])
            if row_index == 0:
                set_cell_fill(cell, "1F4E78")
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
            elif row_index % 2 == 0:
                set_cell_fill(cell, "EAF2F8")
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.05
                for run in paragraph.runs:
                    run.font.size = Pt(9.5)


doc = Document()
section = doc.sections[0]
section.top_margin = Inches(0.72)
section.bottom_margin = Inches(0.72)
section.left_margin = Inches(0.78)
section.right_margin = Inches(0.78)

styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"].font.size = Pt(10.5)
styles["Normal"].paragraph_format.space_after = Pt(6)
styles["Normal"].paragraph_format.line_spacing = 1.08
for name, size, before, after in (
    ("Title", 22, 0, 10),
    ("Heading 1", 15, 12, 5),
    ("Heading 2", 12, 9, 3),
):
    style = styles[name]
    style.font.name = "Aptos Display" if name != "Normal" else "Aptos"
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.font.bold = True
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)

title = doc.add_paragraph(style="Title")
title.alignment = WD_ALIGN_PARAGRAPH.LEFT
title.add_run("Latent Attractor Analysis Plan")

subtitle = doc.add_paragraph()
subtitle.paragraph_format.space_after = Pt(12)
run = subtitle.add_run("Design for 0.6 buildLatentAttract  |  19 September 2026")
run.font.size = Pt(11)
run.font.color.rgb = RGBColor(80, 80, 80)

intro = doc.add_paragraph()
intro.add_run("Decision. ").bold = True
intro.add_run(
    "The first implementation will reuse the transition hazards from "
    "0.5 as a state dependent gate and add transition specific saccade "
    "endpoint models. The two components will first be fitted separately "
    "and combined at prediction time. A later joint model may introduce a "
    "shared latent attraction field after the modular version establishes "
    "identifiability and predictive value."
)

add_heading(doc, "Current evidence", 1)
doc.add_paragraph(
    "The dynamic attractor analysis shows that a single Gaussian residual "
    "model attributes endpoint variation to reward and screen center pull, "
    "whereas a two component Gaussian mixture gives much better held out "
    "likelihood but drives those attractor weights nearly to zero. The mixture "
    "then fails to reproduce observed reward directed tracking bias. This "
    "combination indicates that a broad symmetric noise component is absorbing "
    "structured state changing movements rather than providing a sufficient "
    "mechanistic account of them."
)
doc.add_paragraph(
    "Observed bias is strongly concentrated in state changing saccades. "
    "Equal day estimates are approximately 0.47 and 0.48 degrees during "
    "maintain, 3.35 and 3.49 degrees during switch, 5.61 and 6.50 degrees "
    "during loss, and 2.01 and 2.65 degrees during ambiguous saccades for "
    "Kaki and Lychee respectively. Saccade endpoints should therefore be "
    "treated as indirect observations of attraction operating through more "
    "than one behavioral regime."
)

add_heading(doc, "Scientific target", 1)
doc.add_paragraph(
    "The target quantity is a latent directional tendency generated by the "
    "tracked target, untracked target, reward location, and screen center. "
    "This tendency may alter both the chance of entering a behavioral regime "
    "and the endpoint generated within that regime. Endpoint weights alone "
    "will not be interpreted as direct measurements of attraction."
)
add_bullet(doc, "Transition expression: attraction changes the probability and timing of maintain, switch, loss, acquisition, or continued nontracking.")
add_bullet(doc, "Endpoint expression: conditional on a regime, attraction changes saccade direction and endpoint displacement.")
add_bullet(doc, "Marginal expression: overall reward directed bias combines regime probabilities with regime specific endpoint bias.")

add_heading(doc, "Existing transition model assets", 1)
doc.add_paragraph(
    "Notebook 0.5 already provides most of the proposed gate. It creates "
    "pretransition risk sets and fits discrete time hazards for switch, loss, "
    "and candidate specific acquisition. Geometry is evaluated before the "
    "possible transition, and acquisition treats the two destination targets "
    "as competing causes. The fitted hazards also retain elapsed state duration "
    "through their baseline functions."
)
status = doc.add_paragraph()
status.add_run("Persistence audit. ").bold = True
status.add_run(
    "No complete transition model object is currently saved for either animal. "
    "The fitted transition_models mapping exists only in notebook memory. The "
    "transition_model_bootstrap directory contains three replicate CSV files, "
    "which cannot reconstruct the switch, loss, and acquisition fits or their "
    "risk sets. Before 0.6 can load the gate, 0.5 must save the complete fitted "
    "objects and their configuration."
)

doc.add_page_break()
table = doc.add_table(rows=1, cols=4)
headers = ("Asset", "Current state", "Use in 0.6", "Required action")
for cell, text in zip(table.rows[0].cells, headers):
    cell.text = text
rows = (
    ("transition_models", "Fitted in memory", "Primary pooled or random effect hazard gate", "Save one complete artifact per animal or a validated animal mapping"),
    ("transition_data", "Prepared in memory", "Risk rows and predictor alignment", "Save with the fits or rebuild with an exact configuration signature"),
    ("two stage transition models", "Fitted in memory", "Sensitivity and day level inference", "Save separately if they will be used by the gate"),
    ("bootstrap replicate CSVs", "Three partial files", "Not sufficient for gate prediction", "Retain as incomplete cache only"),
)
for row_values in rows:
    cells = table.add_row().cells
    for cell, text in zip(cells, row_values):
        cell.text = text
format_table(table, widths=(1.45, 1.35, 2.25, 2.55))

add_heading(doc, "Proposed model", 1)
add_heading(doc, "Part one transition gate", 2)
doc.add_paragraph(
    "The first version will reuse the existing 0.5 hazard models rather than "
    "fit a separate multinomial classifier. Hazards will be evaluated using "
    "predictors available immediately before each saccade. The resulting "
    "cause specific hazards will be converted into mutually exclusive regime "
    "probabilities over a defined saccade linked interval."
)

gate = doc.add_table(rows=1, cols=4)
for cell, text in zip(gate.rows[0].cells, ("Presaccadic state", "Regime", "Existing 0.5 component", "Endpoint role")):
    cell.text = text
gate_rows = (
    ("Tracking", "Maintain", "No switch or loss event", "Remain with the currently tracked target"),
    ("Tracking", "Switch", "Switch hazard", "Move toward the other target"),
    ("Tracking", "Loss", "Loss hazard", "Leave the tracked state without selecting the other target"),
    ("Nontracking", "Remain nontracking", "No acquisition event", "Continue without acquiring either target"),
    ("Nontracking", "Acquire target 1", "Candidate acquisition hazard", "Enter tracking of target 1"),
    ("Nontracking", "Acquire target 2", "Candidate acquisition hazard", "Enter tracking of target 2"),
)
for values in gate_rows:
    cells = gate.add_row().cells
    for cell, text in zip(cells, values):
        cell.text = text
format_table(gate, widths=(1.2, 1.45, 2.15, 2.8))

doc.add_paragraph(
    "Ambiguous transitions are not modeled in 0.5. The primary analysis will "
    "report them separately and exclude them from the normalized gate. A "
    "sensitivity analysis will test either an explicit ambiguous category or "
    "probability weighted state labels. This choice must be made before a "
    "fully joint likelihood is interpreted mechanistically."
)

add_heading(doc, "Part two endpoint experts", 2)
doc.add_paragraph(
    "A separate endpoint model will describe each well defined regime. Each "
    "expert will predict the two dimensional endpoint or reward directed bias "
    "conditional on presaccadic geometry and state. The first implementation "
    "will allow regime specific gain, attractor weights, and residual scale. "
    "It will not force reward or center attraction to have the same expression "
    "during maintain, loss, switch, and acquisition."
)
add_bullet(doc, "Tracking experts will use tracked, untracked, reward, and center geometry.")
add_bullet(doc, "Nontracking experts will keep target 1 and target 2 symmetric until acquisition destination is represented by the regime.")
add_bullet(doc, "Residual distributions will be checked within each regime before introducing an additional generic mixture component.")

add_heading(doc, "Combined prediction", 2)
doc.add_paragraph(
    "For a given presaccadic state and geometry, the marginal endpoint "
    "prediction will average the regime specific endpoint predictions using "
    "the transition gate probabilities. The same calculation will produce "
    "overall tracking bias. This decomposition will show whether reward changes "
    "bias through small maintain displacements, through the probability of "
    "state change, or through both routes."
)

add_heading(doc, "Implementation sequence", 1)
steps = (
    "Add explicit save and load cells to 0.5. Save the complete fitted object, risk sets, predictor scaling, baselines, random effect configuration, latency settings, background noise filter, animal, and date range.",
    "Create 0.6 buildLatentAttract with artifact loading and strict compatibility checks. Do not silently combine models and saccade data generated under different filters or latency settings.",
    "Align each saccade onset to the last causal risk set row. Verify day, block, trial, state, time, and candidate target identity before generating hazards.",
    "Evaluate switch, loss, and candidate acquisition hazards at each saccade and convert them into normalized regime probabilities over a prespecified interval.",
    "Plot gate calibration by presaccadic state, transition type, coherence, reward distance, and elapsed state duration. Compare predicted and observed regime frequencies.",
    "Fit transition specific endpoint experts, initially using the gain model structure and regime specific residual scales.",
    "Combine gate and expert predictions. Evaluate overall and transition stratified reward bias, endpoint likelihood, endpoint error, and calibration.",
    "Only after the modular model passes prediction checks, test a joint model with shared latent attraction parameters across the gate and endpoint components.",
)
for step in steps:
    add_number(doc, step)

add_heading(doc, "Validation and decision rules", 1)
validation = doc.add_table(rows=1, cols=3)
for cell, text in zip(validation.rows[0].cells, ("Question", "Primary check", "Decision criterion")):
    cell.text = text
validation_rows = (
    ("Does the gate predict regimes", "Held out transition log likelihood and calibration by regime", "Improves over state specific base rates without systematic calibration failure"),
    ("Do endpoint experts predict saccades", "Held out endpoint log likelihood, vector RMSE, and residual shape", "Improves over one pooled endpoint model and avoids regime structured residuals"),
    ("Does the combined model recover bias", "Posterior prediction of overall and transition specific reward bias", "Observed estimates fall within calibrated predictive intervals without sacrificing gate calibration"),
    ("Are latent effects interpretable", "Parameter recovery and sensitivity to state labels, latency, and aggregation", "Reward and center contributions are recoverable and stable across defensible specifications"),
)
for values in validation_rows:
    cells = validation.add_row().cells
    for cell, text in zip(cells, values):
        cell.text = text
format_table(validation, widths=(1.85, 2.75, 3.0))

doc.add_paragraph(
    "Held out negative log likelihood will remain the primary distributional "
    "score, but it will not be the only decision rule. A model that improves "
    "likelihood while missing reward directed bias or transition calibration "
    "will be treated as misspecified for the scientific target. Cross validation "
    "should hold out complete trials within day and, where feasible, report "
    "leave one day out performance."
)

add_heading(doc, "Artifact specification for 0.5", 1)
doc.add_paragraph(
    "The recommended primary artifact is a compressed joblib file for each "
    "animal under output transition. A manifest should accompany the files or "
    "be stored inside each object. Suggested names are "
    "transition_hazards_kaki.joblib and transition_hazards_lychee.joblib."
)
add_bullet(doc, "Required fitted content: switch, loss, and acquisition fits with prediction metadata and convergence status.")
add_bullet(doc, "Required data content: risk_set and acquisition_risk_set or a reproducible pointer plus a data fingerprint.")
add_bullet(doc, "Required configuration: date limits, positive background noise filter, latency center and spread, state confidence and stability thresholds, predictors, scaling, baselines, model type, effect grouping, random effect SD, and software schema version.")
add_bullet(doc, "Required validation: load the saved object in a fresh process and reproduce one stored prediction table or likelihood summary.")

add_heading(doc, "Open decisions", 1)
add_bullet(doc, "Define the interval that converts continuous time hazards into the probability of a saccade linked regime. Candidate choices are the observed saccade duration, one model time step, or the interval until the next state evaluation.")
add_bullet(doc, "Choose whether ambiguous saccades are excluded, modeled as a fourth outcome, or represented with soft SM3 state probabilities.")
add_bullet(doc, "Choose the first endpoint outcome: full two dimensional endpoint, target aligned radial and tangential displacement, or reward directed bias with a complementary orthogonal component.")
add_bullet(doc, "Decide which effects are shared across regimes. The initial model should favor partial pooling or explicit comparisons rather than forcing equality.")
add_bullet(doc, "Address circularity because postsaccadic gaze contributes to the SM3 transition label. The modular model is descriptive until a latent regime or soft label formulation is validated.")

add_heading(doc, "Later joint latent model", 1)
doc.add_paragraph(
    "A later extension may define a latent attraction vector from target, reward, "
    "and center geometry and allow it to load onto both transition hazards and "
    "conditional endpoints. That model should use more than endpoint data for "
    "identification, such as intersaccadic velocity or acceleration, state "
    "transition timing, and acquisition destination. The joint model should not "
    "be attempted until the modular gate and endpoint experts reveal which "
    "parameters can be recovered and which regimes carry the observed bias."
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)
