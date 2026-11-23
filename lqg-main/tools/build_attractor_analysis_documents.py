from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs"
OUTPUT.mkdir(parents=True, exist_ok=True)

NAVY = "244F73"
PALE_BLUE = "EAF2F8"
LIGHT_GRAY = "D9D9D9"


def set_cell_shading(cell, fill):
    properties = cell._tc.get_or_add_tcPr()
    shading = properties.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        properties.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_borders(cell, color=LIGHT_GRAY, size="6"):
    properties = cell._tc.get_or_add_tcPr()
    borders = properties.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        properties.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:color"), color)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110):
    properties = cell._tc.get_or_add_tcPr()
    margins = properties.find(qn("w:tcMar"))
    if margins is None:
        margins = OxmlElement("w:tcMar")
        properties.append(margins)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    properties = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    properties.append(header)


def set_font(run, name="Arial", size=None, bold=None, italic=None, color="000000"):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def remove_paragraph_borders(paragraph_or_style):
    element = paragraph_or_style._element
    properties = element.get_or_add_pPr()
    borders = properties.find(qn("w:pBdr"))
    if borders is not None:
        properties.remove(borders)


def configure_document(title, subtitle):
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.66)
    section.bottom_margin = Inches(0.66)
    section.left_margin = Inches(0.82)
    section.right_margin = Inches(0.82)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    normal.font.size = Pt(10.2)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.05

    for style_name, size, before, after in (
        ("Title", 24, 0, 8),
        ("Heading 1", 16, 11, 5),
        ("Heading 2", 12.5, 9, 3),
    ):
        style = styles[style_name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        remove_paragraph_borders(style)

    title_paragraph = doc.add_paragraph(style="Title")
    remove_paragraph_borders(title_paragraph)
    title_run = title_paragraph.add_run(title)
    set_font(title_run, size=24, bold=True)
    subtitle_paragraph = doc.add_paragraph()
    subtitle_paragraph.paragraph_format.space_after = Pt(15)
    subtitle_run = subtitle_paragraph.add_run(subtitle)
    set_font(subtitle_run, size=10.2, color="555555")
    return doc


def add_heading(doc, text, level=1):
    paragraph = doc.add_paragraph(text, style=f"Heading {level}")
    paragraph.paragraph_format.keep_with_next = True
    return paragraph


def add_paragraph(doc, text="", *, bold_lead=None):
    paragraph = doc.add_paragraph()
    if bold_lead and text.startswith(bold_lead):
        lead = paragraph.add_run(bold_lead)
        set_font(lead, bold=True)
        rest = paragraph.add_run(text[len(bold_lead):])
        set_font(rest)
    else:
        run = paragraph.add_run(text)
        set_font(run)
    return paragraph


def add_bullets(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(item)
        set_font(run)


def add_numbered(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(item)
        set_font(run)


def add_equation(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(7)
    run = paragraph.add_run(text)
    set_font(run, name="Cambria Math", size=10.5, italic=True)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    header = table.rows[0]
    set_repeat_table_header(header)
    for index, (cell, value) in enumerate(zip(header.cells, headers)):
        cell.text = str(value)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_shading(cell, NAVY)
        set_cell_borders(cell)
        set_cell_margins(cell)
        if widths:
            cell.width = Inches(widths[index])
        for paragraph in cell.paragraphs:
            paragraph.paragraph_format.space_after = Pt(0)
            for run in paragraph.runs:
                set_font(run, size=9, bold=True, color="FFFFFF")
    for row_index, values in enumerate(rows):
        row = table.add_row()
        for column_index, (cell, value) in enumerate(zip(row.cells, values)):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_borders(cell)
            set_cell_margins(cell)
            if row_index % 2:
                set_cell_shading(cell, PALE_BLUE)
            if widths:
                cell.width = Inches(widths[column_index])
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_font(run, size=8.8)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    return table


def save(doc, name):
    path = OUTPUT / name
    doc.save(path)
    return path


def build_conceptual():
    doc = configure_document(
        "Dynamic Attractor Gain Model Conceptual Overview",
        "Scientific interpretation of the tracking and nontracking saccade models",
    )
    add_paragraph(
        doc,
        "The analysis asks how the tracked target, the untracked target, the reward location, and the screen center jointly shape the endpoint of each saccade. The model treats these locations as competing attractors and separates their directional influence from a general movement gain. This makes the fitted quantities interpretable as components of a predicted movement rather than as labels for individual saccades.",
    )

    add_heading(doc, "Scientific question")
    add_paragraph(
        doc,
        "During tracking, gaze follows a moving target but may also be displaced toward the alternative target, the learned reward location, or the center of the display. During nontracking periods, neither target has a privileged identity. The model tests whether these external locations predict the direction and size of gaze shifts, whether their influence changes with target coherence, and whether the same description applies across experimental days.",
    )

    add_heading(doc, "Attraction as an equilibrium prediction")
    add_paragraph(
        doc,
        "For each saccade, the model assigns a nonnegative weight to every active attractor. The weights sum to one and define an equilibrium location as their weighted spatial average. A separate gain parameter determines how far gaze moves from its presaccadic position toward that equilibrium. A gain below one describes systematic undershoot; a gain above one describes overshoot. Separating gain from attraction prevents undershoot from being misinterpreted as a fictitious pull back toward the saccade starting point.",
    )
    add_equation(
        doc,
        "predicted endpoint = start + gain x (weighted attractor equilibrium - start)",
    )
    add_paragraph(
        doc,
        "An attractor can therefore have a high relative weight but produce little displacement when it lies close to the starting gaze position. Conversely, a modest weight can produce a visible contribution when the attractor is far away. The most direct physical summary is the model-implied pull in visual degrees, calculated from the attractor weight, its distance from the start, and movement gain.",
    )

    add_heading(doc, "Tracking and nontracking models")
    add_heading(doc, "Tracking model", 2)
    add_paragraph(
        doc,
        "For saccades beginning in a tracked state, the current target is the reference attractor. The remaining components are the untracked target, reward location, and screen center. The analysis includes saccades classified after onset as maintain, switch, loss, or ambiguous so that the endpoint model describes all movements that begin during tracking rather than only movements that preserve the tracked state.",
    )
    add_heading(doc, "Nontracking model", 2)
    add_paragraph(
        doc,
        "For saccades beginning outside a tracked state, target 1 and target 2 are constrained to share the same baseline and distance dependence. This symmetry prevents arbitrary left or right target labels from creating an apparent preference. Reward and center remain separate attractors. The fitted data include continued nontracking, acquisition, and ambiguous endpoints.",
    )

    add_heading(doc, "Coherence and distance")
    add_paragraph(
        doc,
        "Target coherence can change the balance among attractors. Coherence effects are expressed relative to the tracked target during tracking and relative to the symmetric target pair during nontracking. Positive moderation means that an attractor gains relative weight as coherence increases; negative moderation means that it loses relative weight. These coefficients describe competition within the softmax and do not represent an absolute force in isolation.",
    )
    add_paragraph(
        doc,
        "The model comparison also asks whether attractor weights need to change linearly with the distance between gaze and each attractor. The constant model assumes stable relative weights across distances, whereas the linear model allows distance-dependent logits. In the current tracking fits, the linear model improved held-out likelihood only slightly. The fit-quality analysis therefore uses the full constant model as a compact summary while retaining the distance-dependent analysis as a model-comparison result.",
    )

    add_heading(doc, "Why models are fitted separately by day")
    add_paragraph(
        doc,
        "The model is fitted independently within each experimental day. Day-level parameters are then combined using the number of eligible saccades as weights. This design allows the analysis to show how estimates vary across days and prevents a single pooled fit from treating all saccades as independent biological replicates. Held-out trials within each day provide the primary predictive assessment.",
    )

    add_heading(doc, "What the fit quality shows")
    add_paragraph(
        doc,
        "For tracking saccades, the selected constant full model explained about 21 percent of held-out two-dimensional displacement variance in Kaki and 23 percent in Lychee. Held-out endpoint RMSE was 3.25 and 2.97 degrees, respectively. The corresponding nontracking values were lower: approximately 14 and 17 percent explained variance, with RMSE values of 5.93 and 5.83 degrees. The model therefore captures a reproducible directional component while leaving substantial saccade-to-saccade variation unexplained.",
    )
    add_paragraph(
        doc,
        "The estimated tracking gain was similar across animals, approximately 0.61. Nontracking gain was lower, approximately 0.39 in Kaki and 0.44 in Lychee. These values indicate that predicted movements usually stop short of the weighted equilibrium, especially outside tracking. Posterior predictive checks showed substantially better recovery of horizontal and vertical dispersion than of amplitude dispersion. This distinction arises because amplitude is the nonnegative length of a noisy two-dimensional vector and must be evaluated with the residual distribution rather than from the deterministic endpoint alone.",
    )

    add_heading(doc, "Interpretation limits")
    add_bullets(doc, [
        "The fitted weights describe statistical contributions to saccade endpoints. They do not by themselves establish a causal neural force.",
        "Relative weights depend on the complete attractor set. Removing one attractor redistributes weight among the remaining components.",
        "Reward and center can point in similar directions. Parameter recovery is therefore required to show that their contributions can be separated under the observed geometry.",
        "The sensory-latency kernel changes the target geometry supplied to the model. Predictive fit and parameter stability must both inform the latency choice.",
        "The endpoint model describes movement conditional on the selected saccades. State-transition models are required to explain why a maintain, switch, loss, acquisition, or nontracking event occurs.",
    ])

    add_heading(doc, "Role in the broader analysis")
    add_paragraph(
        doc,
        "The attractor model provides a mechanistic description of movement endpoints. The transition models provide a complementary description of behavioral state changes. A later latent analysis can combine these components by allowing attraction to influence both the probability of entering a behavioral regime and the movement expressed within that regime. The current gain model supplies the endpoint component and establishes which quantities can be predicted and recovered before that joint model is attempted.",
    )
    return save(doc, "attractor_analysis_conceptual_overview.docx")


def build_methods():
    doc = configure_document(
        "Dynamic Attractor Gain Model Methods",
        "Methods text for the tracking and nontracking endpoint analyses",
    )
    add_paragraph(
        doc,
        "We modelled saccade endpoints as movements toward a weighted equilibrium defined by task-relevant spatial attractors. Analyses were performed separately for Kaki and Lychee and used held-out state estimates from the three-state SM3 model. The methods below describe the Gaussian endpoint model evaluated in the fit-quality analysis.",
    )

    add_heading(doc, "Data selection")
    add_paragraph(
        doc,
        "Experimental days from 2 July 2026 through the most recent available session were considered. All blocks and trials within the selected days were eligible. Trials were restricted to the experimental condition with positive background noise. SM3 smoothed state estimates were used to assign tracking state and transition type. A state label was accepted when its posterior probability was at least 0.5.",
    )

    add_heading(doc, "Saccade detection and state classification")
    add_paragraph(
        doc,
        "Saccades were detected from the native-resolution gaze trace using a speed threshold of 30 degrees per second. Movements were required to have an amplitude of at least 0.5 degrees and a duration between 8 and 300 ms. The presaccadic state was required to remain stable for 50 ms before onset. The endpoint state was evaluated over the 50 ms following the saccade. Endpoints that did not meet the posterior-probability and stability requirements were classified as ambiguous.",
    )
    add_paragraph(
        doc,
        "Saccades beginning in a tracked state were classified as maintain when the endpoint state matched the starting target, switch when it matched the alternative target, and loss when it entered the nontracking state. Saccades beginning in the nontracking state were classified as acquisition when the endpoint entered either target state and as nontracking when it remained outside both target states. The tracking analysis included maintain, switch, loss, and ambiguous events. The nontracking analysis included continued nontracking, acquisition, and ambiguous events.",
    )

    add_heading(doc, "Sensorimotor latency and planning geometry")
    add_paragraph(
        doc,
        "Target geometry was evaluated before saccade onset using the sensorimotor latency estimated for the corresponding SM3 block. No additional latency offset was applied. Target positions were averaged across a 25 ms half-window centred on the latency-adjusted planning time using Gaussian weights. The Gaussian standard deviation was half the specified spread. The upper edge of the averaging window was clipped at saccade onset, preventing post-onset target positions from contributing to the predictors.",
    )

    add_heading(doc, "Attractor geometry")
    add_paragraph(
        doc,
        "For tracking saccades, the active attractors were the target tracked immediately before the saccade, the other target, the reward location, and the centre of the display. For nontracking saccades, the active attractors were target 1, target 2, reward, and centre. Target 1 and target 2 shared their intercept and distance coefficients in the nontracking model because their numerical identities were arbitrary.",
    )

    add_heading(doc, "Endpoint model")
    add_paragraph(
        doc,
        "For saccade i and attractor k, a logit was calculated from an attractor-specific intercept, an optional linear distance term, and an optional coherence term. Logits were converted to nonnegative weights with a softmax transformation. The tracked target was the reference component in the tracking model, with its intercept and coherence coefficient fixed to zero. In the nontracking model, the symmetric target pair formed the reference. Coherence was centred and scaled across all eligible saccades for an animal before day-level fitting.",
    )
    add_equation(doc, "w_ik = exp(eta_ik) / sum_j exp(eta_ij)")
    add_equation(doc, "equilibrium_i = sum_k w_ik x attractor_location_ik")
    add_equation(doc, "predicted_endpoint_i = start_i + gain x (equilibrium_i - start_i)")
    add_paragraph(
        doc,
        "The gain was constrained to the interval 0.1 to 2.5 and was estimated on a logarithmic scale. The constant model contained no distance terms. The linear model added one distance coefficient per attractor. Endpoint residuals were assumed to follow an isotropic bivariate Gaussian distribution with a common within-day standard deviation. Model fitting minimized the saccade-weighted mean squared two-dimensional endpoint error, which determines the Gaussian mean parameters under this residual model.",
    )

    add_heading(doc, "Candidate models")
    add_table(
        doc,
        ("Analysis", "Candidate", "Attractors", "Distance form"),
        (
            ("Tracking", "Constant full", "Tracked other reward centre", "Constant"),
            ("Tracking", "Constant no reward", "Tracked other centre", "Constant"),
            ("Tracking", "Linear full", "Tracked other reward centre", "Linear"),
            ("Tracking", "Linear no reward", "Tracked other centre", "Linear"),
            ("Nontracking", "Constant full", "Target pair reward centre", "Constant"),
            ("Nontracking", "Linear full", "Target pair reward centre", "Linear"),
        ),
        widths=(1.05, 1.4, 2.35, 1.1),
    )
    add_paragraph(
        doc,
        "All candidate models included coherence moderation and movement gain. The constant full model was used for the detailed fit-quality analysis. Models were fitted separately for each animal.",
    )

    add_heading(doc, "Two stage estimation")
    add_paragraph(
        doc,
        "Stage one fitted an independent model to each experimental day. A day was eligible when it contained at least 100 saccades and 10 distinct block-by-trial combinations. Each saccade received equal weight. Model parameters were initialized from multiple attractor-intercept and distance-slope starting values, optimized with bounded L-BFGS-B, and retained from the solution with the smallest objective value.",
    )
    add_paragraph(
        doc,
        "Stage two combined day-level parameter estimates using the number of eligible saccades in each day as weights. Across-day standard deviations and standard errors were calculated from the weighted dispersion of day-level estimates and the effective number of days. Residual variance was aggregated as the saccade-weighted mean of the day-level residual variances. Reported sample sizes were 85,035 tracking saccades from 11 days for Kaki and 83,605 tracking saccades from 12 days for Lychee. The nontracking analyses included 16,718 saccades from 11 days for Kaki and 10,362 saccades from 12 days for Lychee.",
    )

    add_heading(doc, "Cross validation and model comparison")
    add_paragraph(
        doc,
        "Within each day, five-fold cross-validation held out complete trials. Trials were assigned to folds so that saccades from one trial did not enter both training and test data. Candidate models were compared using held-out negative log likelihood per saccade and two-dimensional endpoint RMSE. Comparisons were paired by day and summarized with 10,000 bootstrap resamples of days using a fixed random seed of 2026.",
    )

    add_heading(doc, "Fit quality measures")
    add_paragraph(
        doc,
        "Held-out two-dimensional R squared was defined as one minus the model sum of squared endpoint errors divided by the sum of squared errors from the corresponding training-fold mean displacement. RMSE was calculated from horizontal and vertical endpoint errors jointly. Negative log likelihood evaluated the same held-out endpoints under the day-specific Gaussian residual scale. Predictive plots compared observed and predicted horizontal displacement, vertical displacement, and amplitude.",
    )
    add_paragraph(
        doc,
        "Deterministic amplitude was the norm of the predicted two-dimensional displacement. For summaries intended to predict mean observed amplitude, the expected amplitude was adjusted for the fitted two-dimensional residual variance because the norm is nonnegative. Endpoint predictions themselves remained deterministic conditional means. Mean differences and prediction correlations were summarized with 2,000 bootstrap resamples and 90 percent intervals using seed 2026. Posterior predictive dispersion was assessed from 500 simulations per saccade and 90 percent predictive intervals.",
    )

    add_heading(doc, "Primary fit quality results")
    add_table(
        doc,
        ("State", "Animal", "Days", "Saccades", "CV R squared", "CV RMSE degrees"),
        (
            ("Tracking", "Kaki", "11", "85035", "0.209", "3.254"),
            ("Tracking", "Lychee", "12", "83605", "0.232", "2.967"),
            ("Nontracking", "Kaki", "11", "16718", "0.145", "5.934"),
            ("Nontracking", "Lychee", "12", "10362", "0.172", "5.834"),
        ),
        widths=(1.05, 0.8, 0.65, 0.95, 1.15, 1.3),
    )
    add_paragraph(
        doc,
        "For tracking, the linear full model had a slightly lower held-out negative log likelihood than the constant full model in both animals. For nontracking, the constant full model ranked first. Detailed diagnostic and posterior predictive analyses used the constant full model in both states to retain a common and readily interpretable parameterization.",
    )
    return save(doc, "attractor_analysis_methods.docx")


def build_supplement():
    doc = configure_document(
        "Dynamic Attractor Gain Model Supplementary Validation",
        "Sensory latency sensitivity and reward centre parameter recovery",
    )
    add_paragraph(
        doc,
        "Two validation analyses tested whether the fitted attractor decomposition depended on sensory-latency choices and whether reward and screen-centre contributions could be recovered separately. Both analyses used two-stage gain models fitted independently by day unless otherwise stated. Parameter recovery targeted the linear distance and coherence model because it contains the most demanding reward and centre parameterization.",
    )

    add_heading(doc, "Sensory latency sensitivity")
    add_heading(doc, "Latency specifications", 2)
    add_paragraph(
        doc,
        "The sensitivity analysis used maintain saccades beginning and ending in the tracked state. Saccades required 100 ms of stable state before onset and 100 ms after the endpoint, a minimum state probability of 0.5, a speed threshold of 30 degrees per second, and an amplitude of at least 0.5 degrees. The fitted SM3 sensorimotor latency supplied the centre of each specification.",
    )
    add_paragraph(
        doc,
        "Twelve latency specifications were evaluated. Four point estimates shifted the fitted latency by -25, 0, 25, or 50 ms. Eight windowed specifications used half-widths of 25, 50, 75, or 100 ms and either uniform or Gaussian averaging. Gaussian kernels used a standard deviation equal to half the specified half-width. Every specification was fitted with the linear distance and coherence gain model using days as the stage-one unit, at least 100 saccades and 10 trials per day, and saccade-count weighting at stage two.",
    )

    add_heading(doc, "Native and common geometry summaries", 2)
    add_paragraph(
        doc,
        "Native weights were evaluated on the geometry produced by each latency specification. They combine changes in fitted coefficients with changes in the target positions supplied to the model. Common-geometry weights re-evaluated every fitted model on one shared event geometry and therefore isolated coefficient differences. Both summaries were inspected because a stable coefficient can produce a different physical pull when the geometry changes, and different coefficients can compensate for a changed geometry.",
    )

    add_heading(doc, "Latency results", 2)
    add_paragraph(
        doc,
        "Point offsets and uniform averaging produced similar native attractor weights across most specifications. Gaussian averaging was more sensitive to window width. At the 25 ms half-window, Gaussian averaging assigned markedly more weight to the tracked target and less to the screen centre than uniform averaging in both animals. The table reports native sample-averaged weights.",
    )
    add_table(
        doc,
        ("Animal", "Kernel", "Tracked", "Other", "Reward", "Centre", "Gain"),
        (
            ("Kaki", "25 ms uniform", "0.903", "0.004", "0.013", "0.081", "0.622"),
            ("Kaki", "25 ms Gaussian", "0.976", "0.000", "0.007", "0.017", "0.638"),
            ("Lychee", "25 ms uniform", "0.892", "0.005", "0.009", "0.095", "0.645"),
            ("Lychee", "25 ms Gaussian", "0.967", "0.000", "0.021", "0.012", "0.649"),
        ),
        widths=(0.75, 1.45, 0.8, 0.72, 0.8, 0.8, 0.7),
    )
    add_paragraph(
        doc,
        "Despite this parameter shift, Gaussian averaging predicted held-out endpoints better at the 25 ms half-window. In Kaki, weighted held-out NLL per saccade was 3.618 for Gaussian averaging and 3.674 for uniform averaging; RMSE was 2.104 versus 2.162 degrees. The uniform-minus-Gaussian NLL difference was 0.0554 with a 95 percent bootstrap interval of 0.0480 to 0.0631 across 11 paired days. In Lychee, NLL was 3.385 versus 3.444 and RMSE was 1.880 versus 1.933 degrees. The NLL difference was 0.0594 with a 95 percent interval of 0.0471 to 0.0739 across 12 paired days.",
    )
    add_paragraph(
        doc,
        "The predictive comparison supports a zero-offset 25 ms Gaussian window for the primary analysis, but the weight decomposition is not invariant to the kernel. Results should therefore distinguish evidence about endpoint prediction from evidence about the allocation of pull among tracked target, reward, and centre. Uniform-window estimates provide a useful sensitivity bound.",
    )

    add_heading(doc, "Parameter recovery")
    add_heading(doc, "Generating model and weight grid", 2)
    add_paragraph(
        doc,
        "Synthetic endpoints retained the observed saccade starts, target and reward geometry, coherence values, days, blocks, and trials. The generating coefficients, scaling values, gain, and residual variance came from the sample-weighted day-level aggregate of the saved linear distance and coherence model. Reward and centre intercepts were then solved jointly so that their sample-averaged attractor weights matched each combination in a 4 by 4 grid. Target weights were 0.01, 0.05, 0.10, and 0.25 for reward and independently for centre, yielding 16 scenarios per animal. All other generating parameters remained fixed.",
    )
    add_paragraph(
        doc,
        "The completed recovery run generated endpoints with isotropic Gaussian noise from the reference model. Each synthetic dataset was fitted independently using either day or block as the stage-one unit. Both estimators received the same synthetic endpoints, making the comparison paired. Units required at least 100 saccades and 10 trials. Stage-two intervals used 500 bootstrap resamples at 95 percent confidence with seed 2026.",
    )

    add_heading(doc, "Recovery of average attractor weights", 2)
    add_paragraph(
        doc,
        "Mean reward and centre weights were recovered accurately across the grid. Calibration intercepts were close to zero, slopes were close to one, and correlations between true and recovered weights exceeded 0.996 for every animal, attractor, and inference unit. Day-level estimates showed slightly smaller calibration distortions than block-level estimates overall.",
    )
    add_table(
        doc,
        ("Animal", "Unit", "Attractor", "Intercept", "Slope", "Correlation"),
        (
            ("Kaki", "Day", "Reward", "-0.0013", "1.013", "0.9998"),
            ("Kaki", "Day", "Centre", "-0.0050", "1.015", "0.9997"),
            ("Kaki", "Block", "Reward", "-0.0040", "1.040", "0.9995"),
            ("Kaki", "Block", "Centre", "-0.0170", "1.040", "0.9967"),
            ("Lychee", "Day", "Reward", "-0.0011", "1.008", "0.9999"),
            ("Lychee", "Day", "Centre", "-0.0034", "1.024", "0.9989"),
            ("Lychee", "Block", "Reward", "-0.0022", "1.021", "0.9997"),
            ("Lychee", "Block", "Centre", "-0.0108", "1.044", "0.9990"),
        ),
        widths=(0.75, 0.7, 0.85, 0.9, 0.78, 0.95),
    )

    add_heading(doc, "Reward and centre separation", 2)
    add_paragraph(
        doc,
        "Recovery errors were negatively correlated when one component partly compensated for the other. For day-level recovery, the reward-centre error correlation was -0.344 in Kaki and -0.456 in Lychee. Block-level correlations were -0.019 and -0.482, respectively. These results do not indicate complete confounding: average weights remained strongly calibrated across the full grid. They do show that reward and centre estimates can trade off, particularly for Lychee, and should be interpreted jointly rather than as independent measurements.",
    )

    add_heading(doc, "Raw coefficients and functional quantities", 2)
    add_paragraph(
        doc,
        "Raw softmax intercepts were less directly calibrated than the resulting average weights. Their magnitudes depend nonlinearly on the other logits and on the empirical geometry, so a modest error in a low true weight can correspond to a large change on the logit scale. The primary recovery target was therefore the sample-averaged reward or centre weight. Distance and coherence coefficients were retained as secondary diagnostics. Recovery of model-implied endpoint contributions, ablation effects, and tracking-bias curves was deferred.",
    )

    add_heading(doc, "Limitations of the completed recovery run")
    add_bullets(doc, [
        "The completed grid used one synthetic repetition per scenario. Calibration across the 16 scenarios measures systematic recovery over the weight grid but does not estimate Monte Carlo variability within a scenario.",
        "The completed run used noise generated from the fitted isotropic Gaussian model. Empirical residual-vector resampling was implemented but was not included in the reported run.",
        "The observed geometry was preserved, so the results address identifiability under the sampled task configurations rather than every possible reward and target arrangement.",
        "The recovery model was the linear distance and coherence formulation. The results validate separation of reward and centre in that flexible model but should not be treated as a direct recovery experiment for the selected constant full fit.",
        "Average attractor weights were the recovery target. A later functional recovery should test displacement in degrees and posterior predictions of tracking bias.",
    ])

    add_heading(doc, "Validation conclusion")
    add_paragraph(
        doc,
        "The recovery analysis supports the identifiability of average reward and centre weights under the observed geometry, with day-level aggregation providing the most consistent calibration. The latency analysis supports a zero-offset 25 ms window on predictive grounds but also shows that Gaussian and uniform averaging can allocate pull differently among attractors. The primary analysis should report the chosen Gaussian-window estimates together with the uniform-window sensitivity and should emphasize model-implied pull in degrees alongside relative softmax weights.",
    )
    return save(doc, "attractor_analysis_supplementary_validation.docx")


if __name__ == "__main__":
    for output in (build_conceptual(), build_methods(), build_supplement()):
        print(output)
