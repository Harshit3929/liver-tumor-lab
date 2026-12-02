"""Local, one-page research export. Does not infer diagnosis or treatment."""
from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
from PIL import Image


def overlay_image(image, mask=None, level=80, width=300, alpha=0.35):
    gray = np.clip((image - (level - width / 2)) / width, 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    if mask is not None:
        for value, color in ((1, (0.12, 0.80, 0.76)), (2, (1.0, 0.64, 0.20))):
            region = mask == value
            rgb[region] = rgb[region] * (1 - alpha) + np.array(color) * alpha
    return (np.rot90(rgb) * 255).astype(np.uint8)


def make_pdf(report, views, source_label="Model prediction"):
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(595.28, 841.89))
    canvas.setTitle("Liver Tumor Lab - Research segmentation report")
    canvas.setFillColor(HexColor("#10212e"))
    canvas.rect(0, 718, 596, 124, fill=1, stroke=0)
    canvas.setFillColor(HexColor("#51d9c5"))
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(36, 798, "HEPATIC / RESEARCH WORKSPACE")
    canvas.setFillColor(white)
    canvas.setFont("Helvetica-Bold", 26)
    canvas.drawString(36, 759, "Liver & tumor analysis")
    canvas.setFont("Helvetica", 10)
    canvas.drawString(36, 736, source_label[:90])
    canvas.setFillColor(HexColor("#10212e"))
    canvas.setFont("Helvetica", 9)
    canvas.drawString(36, 695, "Generated " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    values = [("Whole liver", f"{report['liver_ml']:.2f} mL"), ("Tumor volume", f"{report['tumor_ml']:.2f} mL"),
              ("Detected components", str(report["lesion_count"])),
              ("Tumor burden", "N/A" if report["tumor_burden_percent"] is None else f"{report['tumor_burden_percent']:.2f}%")]
    for i, (label, value) in enumerate(values):
        x = 36 + i * 135
        canvas.setFillColor(HexColor("#617382"))
        canvas.setFont("Helvetica", 9)
        canvas.drawString(x, 655, label)
        canvas.setFillColor(HexColor("#10212e"))
        canvas.setFont("Helvetica-Bold", 18)
        canvas.drawString(x, 629, value)
    for i, (label, array) in enumerate(views):
        x = 36 + i * 177
        canvas.setFont("Helvetica-Bold", 10)
        canvas.drawString(x, 583, label)
        canvas.drawImage(ImageReader(Image.fromarray(array)), x, 402, width=165, height=165,
                         preserveAspectRatio=True, anchor="c", mask="auto")
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(HexColor("#617382"))
    canvas.drawString(36, 377, "Teal: liver parenchyma    /    Amber: tumor segmentation")
    canvas.setFillColor(HexColor("#10212e"))
    canvas.setFont("Helvetica-Bold", 12)
    canvas.drawString(36, 337, "Measurement definitions")
    canvas.setFont("Helvetica", 10)
    lines = ["Whole-liver volume includes tumor. Volumes use the NIfTI affine in millimeters.",
             "Lesion count uses 26-connected components; touching tumors can merge.",
             "Tumor burden = segmented tumor volume / segmented whole-liver volume.",
             "Segmentation measurements do not determine tumor type or treatment."]
    for i, text in enumerate(lines):
        canvas.drawString(36, 312 - i * 18, text)
    canvas.setFont("Helvetica-Bold", 12)
    canvas.drawString(36, 210, "Provenance")
    canvas.setFont("Helvetica", 9)
    fingerprint = report.get("model_sha256")
    canvas.drawString(36, 187, "Model: " + (fingerprint[:40] + "..." if fingerprint else "No trained model; " + source_label[:50]))
    canvas.drawString(36, 170, "Training step: " + str(report.get("training_step", "not applicable")))
    canvas.drawString(36, 153, "Voxel threshold: " + str(report.get("tumor_threshold", "not applicable")) +
                      "    Component seed: " + str(report.get("component_seed_threshold", "not applicable")))
    canvas.setStrokeColor(HexColor("#d9e3e8"))
    canvas.line(36, 94, 559, 94)
    canvas.setFillColor(HexColor("#617382"))
    canvas.setFont("Helvetica", 9)
    canvas.drawString(36, 76, "Research prototype. Refer to independent evaluation results for measured quality.")
    if report.get("synthetic_only"):
        canvas.drawString(36, 59, "SYNTHETIC WALKTHROUGH: these shapes and measurements are simulated.")
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()
