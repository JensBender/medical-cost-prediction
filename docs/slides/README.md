# Presentation files

`storyboard.md` holds the slide content, speaker notes, timings, and sources.
`generate_slides.py` implements the slide text and layout and creates an editable
PowerPoint. It reads slide titles and speaker notes from the storyboard, so change
those only there. The exception is the shorter title on slides 9 and 10, which is
set in the generator. Update both files when changing other slide content.

The deck contains 12 main slides and 27 appendix slides. The cover is unnumbered;
the remaining main slides display 2–12, and appendix slides display A1–A27.
Main slides link to related appendix topics, which link back to the referring
main slide. The storyboard lists the topics and presentation order.

Every slide has a PowerPoint title for screen readers and slide navigation.
Slides whose image already shows a title place the storyboard heading off-slide,
where the slide show does not display it.

Most slides use a white background, dark blue text, teal highlights, and muted
gray supporting information. The preprocessing slide uses the diagram's dark
navy background.

## Generate a revision

Install the training dependencies, which include `python-pptx`, and run the
Python generator from the repository root:

```bash
./.venv-train/Scripts/python -m pip install -r requirements-train.txt
./.venv-train/Scripts/python docs/slides/generate_slides.py v4
```

The script writes `medical-cost-planner-v4.pptx` under `exports/v4/`. It uses
the storyboard and tracked images in `assets/`, `../../assets/`, and
`../../figures/`. Generating the PowerPoint does not load model artifacts or
survey data.

Slide 11 uses tracked `assets/badge-*.png` files rendered from the Shields.io
badge URLs in the project README and the [profile README](https://github.com/JensBender/JensBender).
Badge images are embedded locally; generating slides needs no network access.

The preprocessing slide uses the tracked `assets/preprocessing-pipeline.png`.
Its editable source is `../../assets/preprocessing_pipeline.svg`. When changing
the SVG, regenerate the PNG and include both files in the same commit. The slide
generator embeds the PNG directly.

Choose a new revision name for each run. The Python generator refuses to overwrite
an existing revision and keeps previous exports. Generated files remain ignored
by Git. After reviewing a new export, keep it and the previous complete export,
remove older draft exports, and preserve named presentation milestones. The
generator does not perform this cleanup automatically. To recreate an older
version, restore the generator, storyboard, and images from the same Git commit.
