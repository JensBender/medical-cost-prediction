"""Generate the presentation from the storyboard and image assets."""

import argparse
from copy import deepcopy
from pathlib import Path
import re

from PIL import Image
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


SLIDES_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SLIDES_DIR.parent.parent
TITLE_ONLY_LAYOUT = 5  # Index in python-pptx's default template
FONT = "Arial"
BACKGROUND = "FFFFFF"
INK = "163846"
TEAL = "167F83"
SECONDARY = "4B626B"
PALE = "EAF4F3"
RULE = "D8E5E5"


def pixels(value):
    """Convert 96-DPI layout coordinates on a 1280×720 slide to slide units."""
    return Inches(value / 96)


def font_size(value):
    return Pt(value * 72 / 96)


def style_font(font, size, *, color=INK, bold=False, underline=False):
    font.name = FONT
    font.size = font_size(size)
    font.color.rgb = RGBColor.from_string(color)
    font.bold = bold
    font.underline = underline


def text(slide, name, value, x, y, width, height, size, *, color=INK,
         bold=False, alignment=PP_ALIGN.LEFT, underline=False):
    shape = slide.shapes.add_textbox(0, 0, 0, 0)
    return fill_text(shape, name, value, x, y, width, height, size, color=color,
                     bold=bold, alignment=alignment, underline=underline)


def fill_text(shape, name, value, x, y, width, height, size, *, color=INK,
              bold=False, alignment=PP_ALIGN.LEFT, underline=False):
    """Place a text shape and give it unpadded, top-anchored, styled text."""
    shape.left, shape.top = pixels(x), pixels(y)
    shape.width, shape.height = pixels(width), pixels(height)
    shape.name = name
    frame = shape.text_frame
    frame.clear()
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = MSO_ANCHOR.TOP
    paragraphs = value.split("\n") if isinstance(value, str) else [value]
    for index, content in enumerate(paragraphs):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = alignment
        paragraph.space_before = paragraph.space_after = Pt(0)
        style_font(paragraph.font, size, color=color, bold=bold, underline=underline)
        runs = [content] if isinstance(content, str) else content
        for item in runs:
            run = paragraph.add_run()
            run.text = item if isinstance(item, str) else item[0]
            style_font(run.font, size, color=color,
                       bold=bold if isinstance(item, str) else item[1],
                       underline=underline)
    return shape


def storyboard_section(storyboard, slide_id):
    start = re.search(rf"^### {re.escape(slide_id)} ", storyboard, re.MULTILINE)
    if start is None:
        raise ValueError(f"Storyboard section missing for {slide_id}.")
    return re.split(r"\n### ", storyboard[start.start():], maxsplit=1)[0]


def storyboard_title(storyboard, slide_id):
    heading = storyboard_section(storyboard, slide_id).split("\n", 1)[0]
    return heading.split(" — ", 1)[1]


def notes_for(storyboard, slide_id):
    section = storyboard_section(storyboard, slide_id)
    notes = re.search(
        r"\*\*Speaker notes[^\n]*\*\*\n\n([\s\S]*?)\n\n\*\*(?:Transition|Close)",
        section,
    )
    if notes is None:
        raise ValueError(f"Speaker notes missing for {slide_id}.")
    paragraphs = re.split(r"\n\s*\n", notes[1].replace("“", "").replace("”", ""))
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)


def new_slide(presentation, storyboard, slide_id, title=None, *, two_lines=False):
    """Add a slide whose title placeholder serves screen readers and navigation.

    Without a visible title, the storyboard heading goes in an off-slide title
    that the slide show does not display.
    """
    slide = presentation.slides.add_slide(presentation.slide_layouts[TITLE_ONLY_LAYOUT])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(BACKGROUND)
    height = 112 if two_lines else 66
    fill_text(slide.shapes.title, f"{slide_id} title",
              title or storyboard_title(storyboard, slide_id),
              72, 48 if title else -height - 48, 1136, height, 44, bold=True)
    if slide_id != "1":
        text(slide, "Slide ID", slide_id, 1166, 675, 42, 22, 16,
             color=SECONDARY, alignment=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = notes_for(storyboard, slide_id)
    return slide


def add_bullet(paragraph, char="•"):
    """Add a native bullet so wrapped lines stay aligned with the text."""
    properties = paragraph._p.get_or_add_pPr()
    properties.set("marL", str(pixels(24)))
    properties.set("indent", str(-pixels(16)))
    bullet_font = OxmlElement("a:buFont")
    bullet_font.set("typeface", FONT)
    bullet = OxmlElement("a:buChar")
    bullet.set("char", char)
    properties.append(bullet_font)
    properties.append(bullet)


def labeled_bullets(slide, name, items, x, y, width, height, size, space_after):
    """Add a bulleted list of (bold label, regular text) pairs."""
    shape = text(slide, name, "", x, y, width, height, size)
    for index, (label, value) in enumerate(items):
        paragraph = (shape.text_frame.paragraphs[0] if index == 0
                     else shape.text_frame.add_paragraph())
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(space_after)
        style_font(paragraph.font, size)
        add_bullet(paragraph)
        for content, bold in ((label, True), (value, False)):
            run = paragraph.add_run()
            run.text = content
            style_font(run.font, size, bold=bold)
    return shape


def back_link(slide, target, x=72, y=674, size=18, height=24):
    link = text(slide, "Back link", "Back", x, y, 100, height, size,
                color=SECONDARY, underline=True)
    link.click_action.target_slide = target
    return link


def rect(slide, name, x, y, width, height, fill=None):
    """Add a filled rectangle, or a thin outline when no fill is given."""
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, pixels(x), pixels(y), pixels(width), pixels(height)
    )
    shape.name = name
    if fill is None:
        shape.fill.background()
        shape.line.color.rgb = RGBColor.from_string(RULE)
        shape.line.width = Pt(1)
        shape._element.spPr.append(OxmlElement("a:effectLst"))
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill)
        shape.line.fill.background()
    return shape


def picture(slide, path, alt, x, y, width, height):
    with Image.open(path) as image:
        image_width, image_height = image.size
    scale = min(width / image_width, height / image_height)
    fitted_width, fitted_height = image_width * scale, image_height * scale
    shape = slide.shapes.add_picture(
        str(path), pixels(x + (width - fitted_width) / 2),
        pixels(y + (height - fitted_height) / 2),
        width=pixels(fitted_width), height=pixels(fitted_height),
    )
    shape.name = path.stem
    shape._element.nvPicPr.cNvPr.set("descr", alt)
    return shape


def figure_slide(presentation, storyboard, slide_id, path, alt, back_to, *,
                 box=(0, 0, 1280, 720), top=None, back_x=20):
    """Add an appendix slide showing one figure with a Back link."""
    slide = new_slide(presentation, storyboard, slide_id)
    figure = picture(slide, path, alt, *box)
    if top is not None:
        figure.top = pixels(top)
    back_link(slide, back_to, x=back_x)
    return slide


def cell_borders(cell, visible=True):
    # python-pptx does not expose table-cell borders through its public API.
    properties = cell._tc.get_or_add_tcPr()
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        line = OxmlElement(f"a:{edge}")
        if visible:
            line.set("w", str(font_size(1)))
            fill = OxmlElement("a:solidFill")
            color = OxmlElement("a:srgbClr")
            color.set("val", RULE)
            fill.append(color)
            line.append(fill)
            dash = OxmlElement("a:prstDash")
            dash.set("val", "solid")
            line.append(dash)
        else:
            line.append(OxmlElement("a:noFill"))
        properties.append(line)


def bold_estimates(cells, size=26):
    """Bold each cell's estimate and leave its bracketed interval regular."""
    for cell in cells:
        paragraph = cell.text_frame.paragraphs[0]
        estimate, interval = paragraph.text.split(" [", 1)
        paragraph.clear()
        for content, bold in ((estimate, True), (f" [{interval}", False)):
            run = paragraph.add_run()
            run.text = content
            style_font(run.font, size, bold=bold)


def native_table(slide, values, y, widths, row_height=66, *, result_column=False,
                 borders=True):
    table = slide.shapes.add_table(
        len(values), len(widths), pixels(72), pixels(y), pixels(sum(widths)),
        pixels(48 + row_height * (len(values) - 1)),
    ).table
    table.first_row = False
    table.horz_banding = False
    for column, width in zip(table.columns, widths):
        column.width = pixels(width)
    for row_index, row_values in enumerate(values):
        table.rows[row_index].height = pixels(48 if row_index == 0 else row_height)
        for column_index, value in enumerate(row_values):
            cell = table.cell(row_index, column_index)
            cell.text = value
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(
                PALE if row_index == 0 else BACKGROUND
            )
            cell.margin_left = cell.margin_right = pixels(18)
            cell.margin_top = cell.margin_bottom = pixels(10)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.auto_size = MSO_AUTO_SIZE.NONE
            cell.text_frame.word_wrap = True
            is_result = result_column and row_index > 0 and column_index == 1
            size = 23 if row_index == 0 else 32 if is_result else 26
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.space_before = paragraph.space_after = Pt(0)
            style_font(paragraph.font, size, bold=row_index == 0 or is_result,
                       color=TEAL if is_result else INK)
            for run in paragraph.runs:
                style_font(run.font, size, bold=row_index == 0 or is_result,
                           color=TEAL if is_result else INK)
            cell_borders(cell, borders)
    return table


def plain_table(slide, name, rows, x, y, widths, row_height):
    """Add a header-less, borderless table with right-aligned values."""
    table = native_table(slide, rows, y, widths, row_height, borders=False)
    slide.shapes[-1].name = name
    slide.shapes[-1].left = pixels(x)
    table.rows[0].height = pixels(row_height)
    for row in table.rows:
        for column_index, cell in enumerate(row.cells):
            cell.fill.fore_color.rgb = RGBColor.from_string(BACKGROUND)
            cell.margin_left = cell.margin_right = 0
            cell.margin_top = cell.margin_bottom = pixels(4)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.RIGHT if column_index else PP_ALIGN.LEFT
            style_font(paragraph.font, 26)
            for run in paragraph.runs:
                style_font(run.font, 26)
    return table


def build_presentation():
    storyboard = (SLIDES_DIR / "storyboard.md").read_text(encoding="utf-8")
    presentation = Presentation()
    presentation.slide_width = pixels(1280)
    presentation.slide_height = pixels(720)

    # Match hyperlink theme colors to the appendix links.
    theme_part = presentation.slide_master.part.part_related_by(RT.THEME)
    theme = etree.fromstring(theme_part.blob)
    color_scheme = theme.find(".//" + qn("a:clrScheme"))
    for color_name in ("a:hlink", "a:folHlink"):
        color_scheme.find(qn(color_name) + "/" + qn("a:srgbClr")).set("val", SECONDARY)
    theme_part._blob = etree.tostring(
        theme, xml_declaration=True, encoding="UTF-8", standalone=True,
    )

    cover = new_slide(presentation, storyboard, "1")
    picture(cover, WORKSPACE_DIR / "assets/header.png",
            "Medical Cost Planner project header.", 72, 72, 1136, 422)
    text(cover, "Subtitle", "Predicting Out-of-Pocket Healthcare Costs with Machine Learning",
         72, 522, 1136, 56, 34, bold=True)
    text(cover, "Presenter", "Jens Bender", 72, 594, 400, 36, 28)
    text(cover, "Event details", "[Event / setting] · [Date]", 72, 632, 1000, 32, 24,
         color=SECONDARY)

    problem = new_slide(presentation, storyboard, "2",
                        "How much should I set aside for healthcare?")
    text(problem, "Challenge label", "The challenge", 72, 520, 556, 36, 30, bold=True)
    text(problem, "Budgeting challenge", "Difficult to plan yearly out-of-pocket\n"
         "costs and HSA/FSA contributions.", 72, 560, 556, 72, 30)
    text(problem, "Aim label", "The aim", 652, 520, 556, 36, 30, bold=True)
    text(problem, "Intended estimate", "A useful ballpark estimate from questions "
         "people can answer from memory.", 652, 560, 556, 72, 30)
    picture(problem, SLIDES_DIR / "assets/budget-planning.jpg",
            "Illustration of an adult considering a budget with a planner and calculator.",
            72, 120, 1136, 379)
    text(problem, "Problem statement appendix label", "Appendix:",
         72, 674, 90, 24, 18, color=SECONDARY)
    healthcare_appendix_link = text(
        problem, "Healthcare costs appendix link", "U.S. healthcare cost explainer",
        168, 674, 704, 24, 18, color=SECONDARY, underline=True,
    )

    data = new_slide(presentation, storyboard, "3",
                     "MEPS links accessible inputs to observed spending")
    labeled_bullets(data, "Survey and project data", [
        ("MEPS:", " Medical Expenditure Panel Survey"),
        ("Data:", " 2023 Household Component (HC-251)"),
        ("Sample:", " 14,768 representing ~260 million U.S. adults"),
        ("Target:", " Annual out-of-pocket healthcare costs"),
        ("Features:", " 26 inputs across demographics, socioeconomics, "
         "health profile, chronic conditions, and limitations"),
        ("Survey weights:", " Used in EDA, model training, and evaluation "
         "to reflect the population"),
    ], 72, 148, 744, 500, 30, space_after=18)
    picture(data, SLIDES_DIR / "assets/household-survey.png",
            "Illustration of a household survey interview: a respondent shows an empty "
            "wallet beside bills, while an interviewer listens with a laptop.",
            868, 148, 340, 453.333)
    text(data, "Data appendix label", "Appendix:",
         72, 674, 90, 24, 18, color=SECONDARY)
    appendix_link = text(data, "MEPS appendix link", "MEPS overview",
                         168, 674, 135, 24, 18, color=SECONDARY, underline=True)
    text(data, "Data appendix separator", "|", 314, 674, 12, 24, 18,
         color=SECONDARY, alignment=PP_ALIGN.CENTER)
    features_appendix_link = text(data, "Input features appendix link", "Features",
                                  340, 674, 90, 24, 18,
                                  color=SECONDARY, underline=True)

    distribution = new_slide(presentation, storyboard, "4",
                             "Out-of-pocket costs: 20% of adults account for ~80%")
    lorenz_path = WORKSPACE_DIR / "figures/eda/lorenz_curve.png"
    with Image.open(lorenz_path) as lorenz_image:
        image_width, image_height = lorenz_image.size
    # Crop the embedded title while preserving the axes and annotations.
    title_crop = 70
    chart_height = 580
    chart_width = image_width / (image_height - title_crop) * chart_height
    lorenz = distribution.shapes.add_picture(
        str(lorenz_path), pixels((1280 - chart_width) / 2 + 64), pixels(120),
        pixels(chart_width), pixels(chart_height),
    )
    lorenz.crop_top = title_crop / image_height
    lorenz.name = "Survey-weighted Lorenz curve"
    lorenz._element._nvXxPr.cNvPr.set(
        "descr", "Lorenz curve of annual out-of-pocket costs: 22.3% of adults "
        "have zero costs; the highest-spending 20% account for 79.3% of costs "
        "and the highest-spending 1% for 20.6%.",
    )
    metrics = text(distribution, "Evaluation metrics",
                   "Primary metric\nMdAE\nSupporting\nMAE",
                   75.8, 126.9, 184, 170, 24)
    for paragraph, heading, spacing in zip(
        metrics.text_frame.paragraphs, (True, False, True, False), (4, 18, 4, 0),
    ):
        paragraph.space_after = font_size(spacing)
        for run in paragraph.runs:
            style_font(run.font, 24, bold=heading)
    text(distribution, "EDA appendix label", "Appendix:", 72, 588, 164, 22, 18,
         color=SECONDARY)
    outlier_appendix_link = text(
        distribution, "Outlier appendix link", "Outlier analysis",
        72, 614, 164, 24, 18, color=SECONDARY, underline=True,
    )
    distributions_appendix_link = text(
        distribution, "Distributions appendix link", "Distributions",
        72, 640, 164, 24, 18, color=SECONDARY, underline=True,
    )
    relationships_appendix_link = text(
        distribution, "Feature-target relationships appendix link",
        "Feature–target relations",
        72, 666, 240, 24, 18, color=SECONDARY, underline=True,
    )

    preprocessing = new_slide(presentation, storyboard, "5")
    preprocessing.background.fill.fore_color.rgb = RGBColor.from_string("020617")
    for shape in preprocessing.shapes:
        if shape.name == "Slide ID":
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.color.rgb = RGBColor.from_string("94A3B8")
    picture(preprocessing, SLIDES_DIR / "assets/preprocessing-pipeline.png",
            "Preprocessing pipeline fitted on training data: categorical input "
            "standardization, missing-value validation and imputation, health-burden "
            "feature derivation, scaling, and encoding.", 0, 0, 1280, 720)
    text(preprocessing, "Preprocessing appendix label", "Appendix:",
         20, 648, 200, 22, 18, color="94A3B8")
    preparation_appendix_link = text(
        preprocessing, "Data preparation appendix link", "Data preparation",
        20, 674, 200, 24, 18, color="94A3B8", underline=True,
    )

    selection = new_slide(presentation, storyboard, "6",
                          "Model selection: median error was not enough")
    model_table = native_table(selection, [
        ["Tuned model", "MdAE", "Overfitting", "MAE"],
        ["Elastic Net", "$159", "+7.9%", "$1,051"],
        ["Random Forest", "$228", "+3.8%", "$964"],
        ["XGBoost", "$242", "+6.2%", "$954"],
    ], 142, [420, 216, 250, 250])
    for row, column in ((1, 1), (2, 2), (3, 3)):
        for run in model_table.cell(row, column).text_frame.paragraphs[0].runs:
            run.font.bold = True
    text(selection, "Validation note", "Note: Survey-weighted validation metrics. "
         "Overfitting is the percentage change in MdAE from training to validation.",
         72, 402, 1136, 24, 18, color=SECONDARY)
    labeled_bullets(selection, "Model selection rationale", [
        ("Elastic Net:", " Lowest MdAE, but increasingly underpredicts and never "
         "predicts over ~$217."),
        ("Choose XGBoost:", " Less systematic underprediction and predicts up to ~$2,100."),
        ("Switch to quantile regression:", " Errors generally widen at higher predicted "
         "costs, so add budgeting ranges to communicate that uncertainty."),
    ], 72, 456, 1136, 180, 26, space_after=10)
    text(selection, "Model selection appendix label", "Appendix:",
         72, 674, 90, 24, 18, color=SECONDARY)
    baseline_appendix_link = text(
        selection, "Baseline models appendix link", "Baseline models",
        168, 674, 140, 24, 18, color=SECONDARY, underline=True,
    )
    text(selection, "Model selection appendix separator", "|", 314, 674, 12, 24, 18,
         color=SECONDARY, alignment=PP_ALIGN.CENTER)
    tuning_appendix_link = text(
        selection, "Hyperparameter tuning appendix link", "Hyperparameter tuning",
        342, 674, 210, 24, 18, color=SECONDARY, underline=True,
    )
    text(selection, "Model diagnostics appendix separator", "|",
         540, 674, 12, 24, 18, color=SECONDARY, alignment=PP_ALIGN.CENTER)
    residuals_appendix_link = text(
        selection, "Heteroscedasticity appendix link", "Heteroscedasticity",
        568, 674, 190, 24, 18, color=SECONDARY, underline=True,
    )
    text(selection, "Subgroup reliability appendix separator", "|",
         738, 674, 12, 24, 18, color=SECONDARY, alignment=PP_ALIGN.CENTER)
    reliability_appendix_link = text(
        selection, "Subgroup reliability appendix link", "Subgroup reliability",
        766, 674, 205, 24, 18, color=SECONDARY, underline=True,
    )

    quantiles = new_slide(presentation, storyboard, "7",
                          "Quantile regression: budgeting for uncertainty")
    text(quantiles, "Plan-around label", "Plan-around estimate (q50)",
         166, 204, 500, 42, 30,
         bold=True, alignment=PP_ALIGN.CENTER)
    text(quantiles, "Safety label", "Safety cushion (q90)", 848, 204, 360, 42, 30,
         bold=True, alignment=PP_ALIGN.CENTER)
    # This axis is conceptual; positions do not encode a person's dollar values.
    rect(quantiles, "Cost axis", 100, 304, 1080, 2, INK)
    rect(quantiles, "Typical range q25 to q75", 250, 282, 440, 44, PALE)
    for x, label in ((250, "q25"), (416, "q50"), (690, "q75"), (1028, "q90")):
        rect(quantiles, f"Quantile marker {label}", x, 274, 3, 60, INK)
        text(quantiles, label, label, x - 45, 353, 93, 42, 30, alignment=PP_ALIGN.CENTER)
    brace = quantiles.shapes.add_shape(
        MSO_SHAPE.RIGHT_BRACE, pixels(459), pixels(200), pixels(22), pixels(440)
    )
    brace.name = "Typical range brace"
    brace.rotation = 90
    brace.fill.background()
    brace.line.color.rgb = RGBColor.from_string(SECONDARY)
    brace.line.width = Pt(1.2)
    brace._element.spPr.append(OxmlElement("a:effectLst"))
    text(quantiles, "Range label", "Typical range (q25–q75)", 200, 450, 540, 42, 30,
         bold=True, alignment=PP_ALIGN.CENTER)
    text(quantiles, "Coverage target", "Targets 50% coverage", 250, 496, 440, 40, 28,
         color=SECONDARY, alignment=PP_ALIGN.CENTER)
    text(quantiles, "Upper coverage target", "Targets 90% coverage", 848, 496, 360, 40, 28,
         color=SECONDARY, alignment=PP_ALIGN.CENTER)

    results = new_slide(presentation, storyboard, "8",
                        "XGBoost quantile audit: all release gates passed")
    results_table = native_table(results, [
        ["Test metric", "Estimate (95% CI)", "Release gate"],
        ["Plan-around estimate (q50): MdAE", "$240 [$215, $279]", "< $500"],
        ["Typical range (q25–q75): coverage", "47.3% [44.0%, 50.6%]", "45%–55%"],
        ["Safety cushion (q90): coverage", "91.0% [89.2%, 92.6%]", "85%–95%"],
        ["Typical range (q25–q75): mean width", "$912 [$875, $955]", "< $1,500"],
        ["Safety cushion (q50–q90): mean width", "$2,032 [$1,964, $2,108]", "< $3,500"],
    ], 136, [568, 336, 232], row_height=58, result_column=True)
    bold_estimates(row.cells[1] for row in list(results_table.rows)[1:])
    text(results, "Test metrics note", "Note: Survey-weighted test metrics. "
         "95% percentile bootstrap confidence intervals from 1,000 resamples of "
         "test-set rows.", 72, 486, 1136, 24, 18, color=SECONDARY)
    audit_summary_items = [
        ("Value over population and age-group baselines:",
         " better typical range and safety cushion."),
        ("Subgroup reliability and fairness:",
         " add planning notes for groups at risk of underbudgeting."),
    ]
    for index, (label, detail) in enumerate(audit_summary_items):
        bullet_shape = text(results, f"Audit summary {index + 1}",
                            [(label, True), detail], 72, 542 + index * 58,
                            1136, 36, 26)
        add_bullet(bullet_shape.text_frame.paragraphs[0])
    text(results, "Audit appendix label", "Appendix:",
         72, 674, 88, 24, 18, color=SECONDARY)
    audit_appendix_links = text(
        results, "Audit appendix links",
        ["Value over simple baselines", "  |  ", "Subgroup reliability",
         "  |  ", "Subgroup fairness"],
        160, 674, 960, 24, 18, color=SECONDARY,
    )
    (comparison_appendix_link, _, final_reliability_appendix_link,
     _, final_fairness_appendix_link) = (
        audit_appendix_links.text_frame.paragraphs[0].runs
    )
    comparison_appendix_link.font.underline = True
    final_reliability_appendix_link.font.underline = True
    final_fairness_appendix_link.font.underline = True

    example = new_slide(presentation, storyboard, "9", "Example prediction output")
    expanded = new_slide(presentation, storyboard, "10", "Example prediction output")
    for slide, slide_id in ((example, "9"), (expanded, "10")):
        next(shape for shape in slide.shapes if shape.name == f"{slide_id} title").width = pixels(568)
        text(slide, "Example profile", "(high cost profile: 69 years, arthritis)", 642, 66, 578, 36, 26, color=SECONDARY)
        picture(slide, SLIDES_DIR / "assets/example-user.png",
                "Close-up illustration of the example user reacting wryly to a medical "
                "bill on the right, with a pharmacy bag on the left.",
                992.428, 496.668, 139.956, 139.956)
        rect(slide, "Prediction output border", 48, 118, 1184, 520)
    text(example, "Output heading", "Your estimated yearly out-of-pocket costs",
         72, 132, 1136, 38, 28, bold=True)
    for slide, label_y, value_y, value_size in (
        (example, 190, 228, 42),
        (expanded, 150, 186, 34),
    ):
        for label, value, x, width in (
            ("Plan around", "$895", 72, 320),
            ("Typical range", "$400–$2,025", 464, 352),
            ("Safety cushion", "$3,852", 888, 320),
        ):
            text(slide, f"{label} label", label, x, label_y, width, 32, 24, bold=True)
            text(slide, f"{label} value", value, x, value_y, width, 54, value_size,
                 color=TEAL, bold=True)
    text(example, "Output interpretation", "Plan around gives you an estimate of your "
         "typical costs. The typical range shows how much those costs usually vary. "
         "The safety cushion helps you budget for a higher-cost year. Costs can still be higher.",
         72, 294, 1136, 76, 22)
    text(example, "Planning note heading", "Planning note",
         72, 378, 1136, 32, 24, bold=True)
    text(example, "Planning note", "Costs for profiles like yours can vary a lot. "
         "To reduce the risk of underbudgeting, consider planning closer to the "
         "safety cushion.", 72, 414, 1136, 56, 22)
    for index, label in enumerate((
        "Which answers shaped your estimate?", "How you compare to others",
    )):
        expand_link = text(example, f"Expand details {index + 1}",
                           [(label, True), " (click to expand)"],
                           72, 510 + index * 54, 1136, 32, 24)
        label_run, hint_run = expand_link.text_frame.paragraphs[0].runs
        label_run.font.underline = True
        hint_run.font.color.rgb = RGBColor.from_string(SECONDARY)
        expand_link.click_action.target_slide = expanded
    text(expanded, "Comparison heading", "How you compare to others",
         720, 272, 488, 36, 26, bold=True)
    plain_table(expanded, "Cost comparison table", [
        ("Your plan-around estimate", "$895"),
        ("Typical American", "$268"),
        ("Typical for ages 65+", "$657"),
    ], 720, 316, [350, 138], row_height=46)

    text(expanded, "SHAP heading", "Which answers shaped your estimate?",
         72, 272, 536, 36, 26, bold=True)
    shap_table = plain_table(expanded, "SHAP contributions table", [
        ("Arthritis: Yes", "↑ +$124"),
        ("Joint pain: Yes", "↑ +$110"),
        ("High blood pressure: Yes", "↑ +$94"),
        ("Age: 69", "↑ +$92"),
        ("Insurance: Any private", "↑ +$80"),
    ], 72, 316, [350, 138], row_height=52)
    for row in shap_table.rows:
        paragraph = row.cells[0].text_frame.paragraphs[0]
        feature, answer = paragraph.text.split(":", 1)
        paragraph.clear()
        for content, bold in ((f"{feature}:", True), (answer, False)):
            run = paragraph.add_run()
            run.text = content
            style_font(run.font, 26, bold=bold)

    text(expanded, "SHAP appendix label", "Appendix:",
         72, 674, 86, 24, 18, color=SECONDARY)
    shap_details_link = text(expanded, "SHAP details appendix link", "SHAP details",
                             160, 674, 112, 24, 18, color=SECONDARY, underline=True)
    text(expanded, "SHAP appendix separator", "|", 280, 674, 12, 24, 18,
         color=SECONDARY, alignment=PP_ALIGN.CENTER)
    shap_benchmark_link = text(
        expanded, "SHAP benchmarking appendix link", "SHAP benchmarking",
        306, 674, 174, 24, 18, color=SECONDARY, underline=True,
    )
    text(expanded, "Feature importance appendix separator", "|", 488, 674, 12, 24, 18,
         color=SECONDARY, alignment=PP_ALIGN.CENTER)
    feature_importance_link = text(
        expanded, "Feature importance appendix link", "Feature importance",
        514, 674, 220, 24, 18, color=SECONDARY, underline=True,
    )

    next_steps = new_slide(presentation, storyboard, "11",
                           "Next step: an API and web interface")
    for name, content, y, height, level in (
        ("Implemented heading", "Implemented", 132, 40, 0),
        ("Preprocessing pipeline and trained model", "Preprocessing pipeline and trained model",
         174, 38, 1),
        ("SHAP explanations", "SHAP explanations", 208, 38, 1),
        ("Cost comparisons and inflation adjustment", "Cost comparisons and inflation adjustment",
         242, 38, 1),
        ("Deployment heading", "Planned deployment", 370, 40, 0),
        ("Application deployment", "API and web UI on Hugging Face Spaces",
         412, 38, 1),
        ("Model deployment", "Model and pipeline on Hugging Face Hub",
         446, 38, 1),
        ("Future work heading", "Future work", 536, 40, 0),
        ("Newer data evaluation", "Evaluate on newer MEPS data", 578, 38, 1),
        ("User testing", "Test usability and understanding", 612, 38, 1),
    ):
        section = text(next_steps, name, content, 72 + 32 * level, y,
                       696 - 32 * level, height, 30 if level else 32, bold=not level)
        paragraph = section.text_frame.paragraphs[0]
        paragraph.level = level
        add_bullet(paragraph, "◦" if level else "•")

    for badge_names, y in (
        (("python", "pandas", "matplotlib", "scikit-learn"), 286),
        (("xgboost", "shap", "dvc", "mlflow"), 324),
        (("fastapi", "gradio", "hugging-face", "pytest"), 490),
    ):
        badge_x = 128
        for badge_name in badge_names:
            badge_path = SLIDES_DIR / f"assets/badge-{badge_name}.png"
            with Image.open(badge_path) as badge_image:
                badge_width = 32 * badge_image.width / badge_image.height
            picture(next_steps, badge_path, f"{badge_name} technology badge.",
                    badge_x, y, badge_width, 32)
            badge_x += badge_width + 4

    picture(next_steps, SLIDES_DIR / "assets/planned-deployment.png",
            "Planned deployment: a laptop showing Medical Cost Planner in a "
            "Hugging Face Spaces page with Gradio-style controls, connected to "
            "a cloud-hosting symbol centered above the laptop.", 829, 134, 350, 492)

    closing = new_slide(presentation, storyboard, "12",
                        "Medical cost planning needs more than one estimate")
    picture(closing, SLIDES_DIR / "assets/example-user-planning.png",
            "The example user smiles beside a computer showing Medical Cost "
            "Planner in a Hugging Face Spaces page with Gradio-style controls "
            "and three abstract estimate graphics.",
            894, 178, 280, 468)
    text(closing, "Questions", "Thank you. Let’s discuss.", 72, 170, 800, 54, 38)
    text(closing, "Presenter", "Jens Bender", 380, 334.901, 480, 42, 30, bold=True)
    repository_url = "https://github.com/JensBender/medical-cost-prediction"
    repository_link = text(
        closing, "GitHub profile", "github.com/JensBender",
        380, 390.913, 540, 34, 24, color=SECONDARY, underline=True,
    )
    repository_link.click_action.hyperlink.address = "https://github.com/JensBender"
    linkedin_link = text(
        closing, "LinkedIn profile", "linkedin.com/in/jensbender",
        380, 436.910, 540, 34, 24, color=SECONDARY, underline=True,
    )
    linkedin_link.click_action.hyperlink.address = "https://linkedin.com/in/jensbender"
    repository_qr = picture(
        closing, SLIDES_DIR / "assets/project-github-qr.png",
        "QR code linking to the Medical Cost Planner GitHub repository.",
        72, 320, 220, 220,
    )
    repository_qr.click_action.hyperlink.address = repository_url
    text(closing, "QR code label", "Project on GitHub",
         60, 536, 244, 30, 20, color=SECONDARY, alignment=PP_ALIGN.CENTER)
    data_credit = text(
        closing, "Data credit",
        [("Data: ", False), ("MEPS 2023", False), (" by ", False), ("AHRQ", False),
         ("  |  ", False), ("Medical Care series", False), (" by ", False),
         ("Bureau of Labor Statistics", False)],
        72, 674, 1070, 24, 18, color=SECONDARY,
    )
    data_runs = data_credit.text_frame.paragraphs[0].runs
    data_runs[1].hyperlink.address = (
        "https://meps.ahrq.gov/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251"
    )
    data_runs[3].hyperlink.address = "https://www.ahrq.gov/"
    data_runs[5].hyperlink.address = "https://data.bls.gov/timeseries/CUUR0000SAM"
    data_runs[7].hyperlink.address = "https://www.bls.gov/cpi/"
    for run_index in (1, 3, 5, 7):
        data_runs[run_index].font.underline = True

    healthcare_overview = figure_slide(
        presentation, storyboard, "A1",
        WORKSPACE_DIR / "assets/infographic_healthcare_costs.png",
        "Overview of U.S. healthcare payments, out-of-pocket costs, insurance "
        "terms, HSA/FSA planning, and the project target.", problem,
        box=(20, 0, 1240, 660), back_x=72,
    )
    healthcare_appendix_link.click_action.target_slide = healthcare_overview

    meps_overview = figure_slide(
        presentation, storyboard, "A2", WORKSPACE_DIR / "assets/infographic_meps_data.jpg",
        "MEPS household, provider, and employer survey components and the 2023 "
        "data used in this project.", data, box=(20, 0, 1240, 660), back_x=72,
    )
    appendix_link.click_action.target_slide = meps_overview

    feature_values = new_slide(presentation, storyboard, "A3",
                               "Preprocessor input features")
    feature_values_table = native_table(feature_values, [
        ["Feature", "Type", "Possible values"],
        ["Age", "Numerical", "18\u201385 years"],
        ["Sex", "Binary", "Male, female"],
        ["Region", "Categorical", "Northeast, Midwest, South, West"],
        ["Marital status", "Categorical", "Married, widowed, divorced, separated, never married"],
        ["Family income", "Numerical", "1 = Poor/Negative, 2 = Near Poor, 3 = Low, 4 = Middle, 5 = High"],
        ["Family size", "Numerical", "1\u201314"],
        ["Education", "Categorical", "None, GED, high school, bachelor's, master's, doctorate, other"],
        ["Employment status", "Binary", "Employed, not employed"],
        ["Insurance", "Categorical", "Any private, public only, uninsured"],
        ["Physical health", "Numerical", "1 = Excellent, 2 = Very good, 3 = Good, 4 = Fair, 5 = Poor"],
        ["Mental health", "Numerical", "1 = Excellent, 2 = Very good, 3 = Good, 4 = Fair, 5 = Poor"],
    ], 142, [270, 160, 706], row_height=42)

    feature_answers = new_slide(presentation, storyboard, "A4",
                                "Preprocessor input features: yes/no")
    feature_answers_table = native_table(feature_answers, [
        ["Feature group", "Features"],
        ["Chronic conditions", "High blood pressure, high cholesterol, diabetes,\n"
         "coronary heart disease, stroke, cancer, arthritis, asthma"],
        ["Limitations", "ADL help: personal care, such as bathing or dressing\n"
         "IADL help: daily tasks, such as managing bills or medication\n"
         "Walking limitation, cognitive limitation, joint pain"],
        ["Other", "Smoker\n"
         "Usual source of care: regular doctor or clinic\n"
         "Recent life transition: marital or employment changes"],
    ], 142, [280, 856], row_height=120)
    for row, height in zip(feature_answers_table.rows, [48, 120, 156, 156]):
        row.height = pixels(height)
    for feature_table in (feature_values_table, feature_answers_table):
        for row_index, row in enumerate(feature_table.rows):
            for column_index, cell in enumerate(row.cells):
                cell.margin_left = cell.margin_right = pixels(12)
                cell.margin_top = cell.margin_bottom = pixels(6)
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.space_before = paragraph.space_after = Pt(0)
                    is_group = feature_table is feature_answers_table and column_index == 0
                    style_font(paragraph.font, 24, bold=row_index == 0 or is_group)
                    for run in paragraph.runs:
                        style_font(run.font, 24, bold=row_index == 0 or is_group)
    for feature_slide in (feature_values, feature_answers):
        back_link(feature_slide, data)
    features_appendix_link.click_action.target_slide = feature_values

    outliers = new_slide(
        presentation, storyboard, "A5",
        "Outliers: greater health burden and higher cost risk",
    )
    text(outliers, "Outlier detection",
         [("Detection: ", True), ("Isolation Forest (flagging 5%)", False)],
         72, 142, 1136, 42, 30)
    profile_table = native_table(outliers, [
        ["Profiling", "Inliers", "Outliers"],
        ["In top 1% of spenders", "0.9%", "3.5%"],
        ["Age (median)", "47", "66"],
        ["Chronic conditions (median)", "1", "4"],
        ["Functional limitations (median)", "0", "3"],
        ["Private insurance", "68%", "32%"],
        ["Walking limitations", "9%", "75%"],
        ["Cognitive limitations", "3%", "61%"],
    ], 206, [680, 228, 228], row_height=42)
    for row_index in range(len(profile_table.rows)):
        for column_index in range(len(profile_table.columns)):
            cell = profile_table.cell(row_index, column_index)
            cell.margin_top = cell.margin_bottom = pixels(6)
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.LEFT if column_index == 0 else PP_ALIGN.CENTER
            style_font(paragraph.font, 26, bold=row_index == 0)
            for run in paragraph.runs:
                style_font(run.font, 26, bold=row_index == 0)
    text(outliers, "Outlier treatment",
         [("Treatment: ", True),
          ("Retained all outliers as plausible, valuable training examples.", False)],
         72, 583.56, 1136, 42, 30)
    back_link(outliers, distribution)
    outlier_appendix_link.click_action.target_slide = outliers
    eda_slides = {
        slide_id: figure_slide(presentation, storyboard, slide_id,
                               WORKSPACE_DIR / "figures/eda" / filename,
                               description, distribution)
        for slide_id, filename, description in [
            ("A6", "numerical_distributions.png", "Population distributions of age, "
             "family size, physical health, and mental health."),
            ("A7", "categorical_distributions.png", "Population distributions of "
             "region, marital status, employment, insurance, education, and family income."),
            ("A8", "binary_distributions.png", "Population distributions of binary "
             "features, including chronic conditions, limitations, and access to care."),
            ("A9", "correlation_heatmap.png", "Population Spearman rank correlations "
             "between out-of-pocket costs and numerical, ordinal, and binary features."),
            ("A10", "numerical_feature_target_relationships.png", "Relationships between "
             "out-of-pocket costs and age, family size, physical health, and mental health."),
            ("A11", "categorical_feature_target_relationships.png", "Out-of-pocket cost "
             "distributions by region, marital status, employment, insurance, education, "
             "and family income."),
            ("A12", "binary_feature_target_relationships.png", "Out-of-pocket cost "
             "distributions by binary features, including chronic conditions, limitations, "
             "and access to care."),
        ]
    }
    distributions_appendix_link.click_action.target_slide = eda_slides["A6"]
    relationships_appendix_link.click_action.target_slide = eda_slides["A9"]

    preparation = new_slide(presentation, storyboard, "A13", "Data preparation")
    text(preparation, "Preparation heading", "Prepare MEPS data",
         72, 148, 1136, 42, 30, bold=True)
    text(preparation, "Preparation steps", "Select variables and adults, "
         "standardize missing values, and group sparse categories.",
         72, 195, 1136, 42, 28)
    text(preparation, "Split heading", "Stratified split by out-of-pocket costs",
         72, 283.31, 1136, 42, 30, bold=True)
    text(preparation, "Split rationale", "Keep zero-cost and rare high-cost cases "
         "represented across splits.", 72, 329.31, 1136, 42, 28)
    text(preparation, "Zero-cost group label", "Zero costs",
         72, 391.33, 140, 36, 25, alignment=PP_ALIGN.CENTER)
    text(preparation, "Lower-cost groups", "Lower costs",
         218, 391.33, 210, 36, 25)
    text(preparation, "Extreme-cost groups", "Extreme costs",
         995, 391.33, 213, 36, 25, alignment=PP_ALIGN.RIGHT)
    rect(preparation, "Separate zero-cost group", 72, 435.33, 140, 54, INK)
    group_x = 218
    for index, width in enumerate((290, 240, 180, 126, 80, 44)):
        rect(preparation, f"Positive-cost percentile group {index + 1}",
             group_x, 435.33, width, 54, INK)
        group_x += width + 6
    text(preparation, "Tail grouping", "Finer percentile groups toward the expensive tail",
         218, 503.32, 990, 36, 25)
    text(preparation, "Split allocation",
         "Random split within each group: 80% train, 10% validation, 10% test",
         72, 554.31, 1136, 38, 25)
    back_link(preparation, preprocessing)
    preparation_appendix_link.click_action.target_slide = preparation

    baselines = new_slide(presentation, storyboard, "A14", "Baseline models")
    baseline_table = native_table(baselines, [
        ["Model", "MdAE", "Overfitting", "MAE"],
        ["Elastic Net", "$163", "+6.6%", "$1,044"],
        ["Linear Regression", "$219", "+4.8%", "$998"],
        ["Random Forest", "$232", "+9.6%", "$958"],
        ["Median (benchmark)", "$248", "0.0%", "$1,041"],
        ["Decision Tree", "$271", "+1.5%", "$971"],
        ["XGBoost", "$281", "+98.0%", "$961"],
        ["Support Vector Machine", "$291", "+190.7%", "$1,027"],
        ["LLM (benchmark)", "$518", "N/A", "$1,168"],
    ], 142, [420, 216, 250, 250], row_height=48)
    for row in baseline_table.rows:
        for cell in row.cells:
            cell.margin_top = cell.margin_bottom = pixels(6)
    for row in (1, 3, 6):
        for run in baseline_table.cell(row, 0).text_frame.paragraphs[0].runs:
            run.font.bold = True
    for row, column in ((1, 1), (3, 3), (5, 2)):
        for run in baseline_table.cell(row, column).text_frame.paragraphs[0].runs:
            run.font.bold = True
    for row in (4, 8):
        for cell in baseline_table.rows[row].cells:
            for run in cell.text_frame.paragraphs[0].runs:
                run.font.italic = True
    text(baselines, "Validation note", "Note: Survey-weighted validation metrics. "
         "Overfitting is the percentage change in MdAE from training to validation.",
         72, 602, 1136, 24, 18, color=SECONDARY)
    back_link(baselines, selection)
    baseline_appendix_link.click_action.target_slide = baselines

    tuning = new_slide(presentation, storyboard, "A15", "Hyperparameter tuning")
    text(tuning, "Search and selection", "50 configurations per model; "
         "select the lowest weighted validation MdAE", 72, 142, 1136, 42, 28)
    tuning_columns = [
        ("Elastic Net", 72, 300, [
            "Squared terms: on/off",
            "Regularization: 0.01–1.0",
            "L1/L2 mix: 0–1",
        ]),
        ("Random Forest", 428, 348, [
            "Trees: 200, 300, 400",
            "Depth: 8–24",
            "Min. split size: 20–149",
            "Min. leaf size: 10–79",
            "Features: sqrt, log2, 30/50/70%",
            "Row sampling: 60%–100%",
        ]),
        ("XGBoost", 860, 348, [
            "Trees: 400, 600, 800",
            "Depth: 3–9",
            "Learning rate: 0.01–0.2",
            "Min. child weight: 1–19",
            "Row sampling: 60%–100%",
            "Feature sampling: 50%–100%",
            "L1 penalty: 0–5",
            "L2 penalty: 0–5",
        ]),
    ]
    for model, x, width, parameters in tuning_columns:
        text(tuning, f"{model} heading", model, x, 222, width, 42, 32, bold=True)
        for index, parameter in enumerate(parameters):
            text(tuning, f"{model} parameter {index + 1}", parameter,
                 x, 280 + index * 44, width, 34, 24)
    back_link(tuning, selection)
    tuning_appendix_link.click_action.target_slide = tuning
    residuals_appendix_link.click_action.target_slide = figure_slide(
        presentation, storyboard, "A16",
        WORKSPACE_DIR / "figures/evaluation/tuned_models_validation_heteroscedasticity.png",
        "Validation residuals versus predicted costs for tuned Elastic Net, "
        "Random Forest, and XGBoost, with survey-weighted median residuals "
        "and interquartile ranges.", selection,
    )
    reliability_appendix_link.click_action.target_slide = figure_slide(
        presentation, storyboard, "A17",
        SLIDES_DIR / "assets/tuned_models_validation_subgroup_reliability.png",
        "Survey-weighted validation median absolute errors for tuned Elastic "
        "Net, Random Forest, and XGBoost across cost tiers, physical health, "
        "insurance types, and chronic condition counts.", selection, top=32,
    )

    comparison = new_slide(presentation, storyboard, "A18",
                           "XGBoost quantile: value over simple baselines")
    text(comparison, "Baseline comparison introduction", "Compared XGBoost with "
         "population and age-group baselines based on training quantiles.\n"
         "The clearest gains were in the typical range and safety cushion.",
         72, 116, 1136, 70, 26)
    comparison_table = native_table(comparison, [
        ["Metric", "Versus population\nbaseline (95% CI)",
         "Versus age-group\nbaseline (95% CI)"],
        ["Plan-around estimate (q50):\nMdAE reduction", "3.4% [-12.7%, 13.1%]",
         "21.5% [10.1%, 30.1%]"],
        ["Plan-around estimate (q50):\nquantile skill score", "9.8% [7.8%, 11.9%]",
         "7.6% [5.9%, 9.6%]"],
        ["Typical range (q25–q75):\ninterval skill score", "11.2% [8.6%, 13.8%]",
         "9.0% [6.9%, 11.3%]"],
        ["Safety cushion (q90):\nquantile skill score", "15.6% [10.8%, 21.1%]",
         "14.3% [9.7%, 19.0%]"],
    ], 202, [536, 300, 300], row_height=76)
    comparison_table.rows[0].height = pixels(68)
    for row_index, row in enumerate(comparison_table.rows):
        for cell in row.cells:
            cell.margin_top = cell.margin_bottom = pixels(6)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.space_before = paragraph.space_after = Pt(0)
                style_font(paragraph.font, 23 if row_index == 0 else 26,
                           bold=row_index == 0)
                for run in paragraph.runs:
                    style_font(run.font, 23 if row_index == 0 else 26,
                               bold=row_index == 0)
    bold_estimates(cell for row in list(comparison_table.rows)[1:]
                   for cell in list(row.cells)[1:])
    text(comparison, "Comparison note", "Note: Survey-weighted test metrics. "
         "Skill scores measure the percentage reduction in quantile or interval "
         "loss compared with each baseline.\n"
         "95% percentile bootstrap confidence intervals from 1,000 paired "
         "resamples of test-set rows.",
         72, 594, 1136, 48, 18, color=SECONDARY)
    back_link(comparison, results)

    final_reliability = figure_slide(
        presentation, storyboard, "A19",
        SLIDES_DIR / "assets/xgb_quantile_test_subgroup_reliability.png",
        "Survey-weighted test median absolute error, coverage, and mean width "
        "for XGBoost quantile regression across actual-cost and predicted-Q90 tiers.",
        results, box=(0, 0, 1280, 660), top=32,
    )
    final_fairness = new_slide(presentation, storyboard, "A20")
    final_fairness_plot = picture(final_fairness, SLIDES_DIR / "assets/"
            "xgb_quantile_test_subgroup_fairness.png",
            "Survey-weighted test median absolute error, coverage, and mean width "
            "for XGBoost quantile regression across mental health, family income, "
            "and education groups.", 32, 0, 1216, 704)
    final_fairness_plot.top = pixels(16)
    # The tall figure leaves room for a smaller footer only.
    back_link(final_fairness, results, x=20, y=684, size=14, height=18)
    fairness_slide_id = next(shape for shape in final_fairness.shapes if shape.name == "Slide ID")
    fairness_slide_id.top = pixels(684)
    fairness_slide_id.height = pixels(18)
    for run in fairness_slide_id.text_frame.paragraphs[0].runs:
        style_font(run.font, 14, color=SECONDARY)
    for run, target in (
        (comparison_appendix_link, comparison),
        (final_reliability_appendix_link, final_reliability),
        (final_fairness_appendix_link, final_fairness),
    ):
        hyperlink = OxmlElement("a:hlinkClick")
        hyperlink.set(qn("r:id"), results.part.relate_to(target.part, RT.SLIDE))
        hyperlink.set("action", "ppaction://hlinksldjump")
        run._r.get_or_add_rPr().append(hyperlink)

    shap_details = new_slide(presentation, storyboard, "A21",
                             "SHAP explains how answers shape predictions")
    for heading, description, y, height in (
        ("Background data", "A reference sample drawn from training data. Its average "
         "plan-around estimate provides the starting point.", 148, 112),
        ("Feature contributions", "Show how each of the 27 answers moves the "
         "plan-around estimate up or down.", 264, 112),
        ("Why permutation SHAP", "Explains the full prediction pipeline using "
         "answers before preprocessing.", 380, 112),
        ("Limitations", "Predicted rather than actual costs,\n"
         "no causal interpretation, correlated features,\n"
         "background data dependence.", 496, 112),
    ):
        lines = description.split("\n")
        section = text(shap_details, heading, [(f"{heading}:", True), f" {lines[0]}"],
                       72, y, 680, height, 28)
        paragraph = section.text_frame.paragraphs[0]
        add_bullet(paragraph)
        for line in lines[1:]:
            paragraph.add_line_break()
            run = paragraph.add_run()
            run.text = line
            style_font(run.font, 28)
    rect(shap_details, "SHAP example border", 784, 148, 448, 276)
    shap_example = deepcopy(next(shape for shape in expanded.shapes
                                if shape.name == "SHAP contributions table")._element)
    shap_details.shapes._spTree.insert_element_before(shap_example, "p:extLst")
    shap_example_shape = shap_details.shapes[-1]
    shap_example_shape.left = pixels(808)
    shap_example_shape.top = pixels(156)
    shap_example_shape.width = pixels(400)
    shap_example_shape.table.columns[0].width = pixels(292)
    shap_example_shape.table.columns[1].width = pixels(108)
    for row in shap_example_shape.table.rows:
        for cell in row.cells:
            for paragraph in cell.text_frame.paragraphs:
                style_font(paragraph.font, 24)
                for run in paragraph.runs:
                    style_font(run.font, 24, bold=bool(run.font.bold))
    picture(shap_details, SLIDES_DIR / "assets/example-user.png",
            "The same example user shown on slides 9 and 10, holding a medical bill "
            "and pharmacy bag.", 992.428, 456, 140, 140)
    back_link(shap_details, expanded)
    shap_details_link.click_action.target_slide = shap_details

    shap_benchmark = new_slide(
        presentation, storyboard, "A22",
        "SHAP benchmarking: fastest configuration passing quality checks",
    )
    benchmark_title = next(shape for shape in shap_benchmark.shapes
                           if shape.name == "A22 title")
    benchmark_title.width = pixels(1160)
    for paragraph in benchmark_title.text_frame.paragraphs:
        for run in paragraph.runs:
            style_font(run.font, 36, bold=True)
    for heading, description, y, height, level in (
        ("Configurations", "Tested 50–300 background data rows and 1–12 permutation rounds "
         "against a larger reference configuration (500 rows, 24 rounds).", 148, 112, 0),
        ("Winner", "225 background rows and 1 permutation round.", 260, 40, 0),
        ("Quality checks", "Passed.", 312, 40, 0),
        ("Background validation", "8.8% difference from full training data (limit: 10%).",
         356, 76, 1),
        ("Explanation stability", "Minimum 4 of 5 top features matched the reference "
         "configuration. Median absolute contribution difference was $6.47 (limit: $25).",
         436, 112, 1),
        ("SHAP explanation latency", "P95 was 0.20 seconds.", 552, 40, 0),
    ):
        section = text(shap_benchmark, heading, [(f"{heading}:", True), f" {description}"],
                       72 + 32 * level, y, 804 - 32 * level, height, 28)
        paragraph = section.text_frame.paragraphs[0]
        paragraph.level = level
        add_bullet(paragraph, "◦" if level else "•")
    picture(shap_benchmark, SLIDES_DIR / "assets/shap-benchmarking.png",
            "Illustrated homage to Lloyd Shapley adjusting two knobs while holding "
            "a stopwatch, with labelled background data and permutation rounds knobs "
            "and a PASS card on the test bench.", 928, 148, 280, 444)
    shap_benchmark_link.click_action.target_slide = shap_benchmark
    back_link(shap_benchmark, expanded)

    importance_slides = [
        figure_slide(presentation, storyboard, slide_id,
                     WORKSPACE_DIR / "figures/evaluation" / filename, description, expanded)
        for slide_id, filename, description in [
            ("A23", "shap_feature_importance.png",
             "SHAP feature importance: top 15 features on the test set, ranked by "
             "survey-weighted mean absolute contribution to plan-around estimates."),
            ("A24", "shap_contribution_distributions.png",
             "SHAP contribution distributions: top 15 features on the test set, "
             "showing the direction and size of contributions to plan-around estimates."),
            ("A25", "shap_categorical_contributions.png",
             "SHAP contributions by category on the test set for insurance, education, "
             "and marital status, showing medians and contribution ranges."),
            ("A26", "shap_ordered_feature_contributions.png",
             "SHAP contributions across ordered values on the test set for age, "
             "family income, and family size."),
            ("A27", "xgb_quantile_consolidated_feature_importance.png",
             "XGBoost native feature importance: top 15 features ranked by total "
             "gain across all four quantiles on the training data."),
        ]
    ]
    feature_importance_link.click_action.target_slide = importance_slides[0]
    return presentation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", help="New revision name, for example v4")
    args = parser.parse_args()
    if re.fullmatch(r"[a-zA-Z0-9_-]+", args.revision) is None:
        parser.error("Revision names can contain only letters, numbers, underscores and hyphens.")
    output_dir = SLIDES_DIR / "exports" / args.revision
    if output_dir.exists():
        parser.error(f"Revision already exists: {output_dir}. Choose a new name.")
    presentation = build_presentation()
    output_dir.mkdir(parents=True)
    pptx_path = output_dir / f"medical-cost-planner-{args.revision}.pptx"
    presentation.save(pptx_path)
    print(f"PowerPoint: {pptx_path}")


if __name__ == "__main__":
    main()
