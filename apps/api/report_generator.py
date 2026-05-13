"""
PDF report generator using Jinja2 + WeasyPrint.

Generates a bilingual (Hindi/English) district-level crop report.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from jinja2 import Environment, PackageLoader, select_autoescape

log = logging.getLogger(__name__)

CROP_COLORS = {
    0: "#4CAF50",  # rice — green
    1: "#FFC107",  # wheat — amber
    2: "#9C27B0",  # cotton — purple
    3: "#FF5722",  # sugarcane — deep orange
    4: "#2196F3",  # maize — blue
    5: "#FF9800",  # mustard — orange
    6: "#9E9E9E",  # other — grey
}
CROP_NAMES_EN = ["Rice", "Wheat", "Cotton", "Sugarcane", "Maize", "Mustard", "Other"]
CROP_NAMES_HI = ["धान", "गेहूँ", "कपास", "गन्ना", "मक्का", "सरसों", "अन्य"]


def crop_map_to_png(crop_map: list[list[int]], size: int = 400) -> str:
    """Convert crop class map to a base64-encoded PNG for embedding in HTML."""
    arr = np.array(crop_map, dtype=np.uint8)
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, hex_color in CROP_COLORS.items():
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        rgb[arr == cls] = [r, g, b]

    fig, ax = plt.subplots(figsize=(5, 5), dpi=80)
    ax.imshow(rgb)
    ax.axis("off")
    patches = [mpatches.Patch(color=CROP_COLORS[i], label=CROP_NAMES_EN[i])
               for i in range(7)]
    ax.legend(handles=patches, loc="lower right", fontsize=7, framealpha=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def compute_crop_areas(crop_map: list[list[int]], resolution_m: float = 10.0) -> dict:
    """Return area in hectares per crop class."""
    arr = np.array(crop_map, dtype=np.uint8)
    pixel_area_ha = (resolution_m ** 2) / 10000
    areas = {}
    for cls, name in enumerate(CROP_NAMES_EN):
        areas[name] = float((arr == cls).sum() * pixel_area_ha)
    return areas


def generate_report_html(
    job_id: str,
    payload: dict,
    crop_map: list[list[int]],
    yield_results: dict | None,
    change_results: dict | None,
) -> str:
    bbox = payload["bbox"]
    season = payload["season"].capitalize()
    year = payload["year"]

    crop_areas = compute_crop_areas(crop_map)
    dominant_crop = max(crop_areas, key=lambda k: crop_areas[k])
    map_png = crop_map_to_png(crop_map)

    total_ha = sum(crop_areas.values())
    crop_pct = {k: (v / total_ha * 100) if total_ha > 0 else 0 for k, v in crop_areas.items()}

    yield_rows = []
    if yield_results:
        for crop, data in yield_results.items():
            yield_rows.append({
                "crop": crop,
                "mean": f"{data.get('mean_kg_ha', 0):.0f}",
                "lower": f"{data.get('lower_kg_ha', 0):.0f}",
                "upper": f"{data.get('upper_kg_ha', 0):.0f}",
            })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; color: #222; }}
  h1 {{ color: #2E7D32; border-bottom: 3px solid #2E7D32; padding-bottom: 8px; }}
  h2 {{ color: #1565C0; margin-top: 24px; }}
  .header-meta {{ background: #F1F8E9; padding: 12px 20px; border-radius: 8px; margin-bottom: 20px; }}
  .map-container {{ text-align: center; margin: 20px 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
  th {{ background: #2E7D32; color: white; padding: 8px 12px; text-align: left; }}
  td {{ padding: 7px 12px; border-bottom: 1px solid #ddd; }}
  tr:nth-child(even) {{ background: #F5F5F5; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
            background: #E8F5E9; color: #1B5E20; font-weight: bold; font-size: 0.9em; }}
  .footer {{ margin-top: 40px; font-size: 0.8em; color: #777; border-top: 1px solid #ddd; padding-top: 12px; }}
  .hindi {{ font-size: 0.88em; color: #555; }}
</style>
</head>
<body>
<h1>KhetSAR — Crop Monitoring Report<br>
<span class="hindi">कृषि निगरानी रिपोर्ट</span></h1>

<div class="header-meta">
  <b>Job ID:</b> {job_id[:8]}... &nbsp;|&nbsp;
  <b>Season / मौसम:</b> {season} &nbsp;|&nbsp;
  <b>Year / वर्ष:</b> {year} &nbsp;|&nbsp;
  <b>AOI:</b> [{bbox['min_lon']:.3f}, {bbox['min_lat']:.3f}] → [{bbox['max_lon']:.3f}, {bbox['max_lat']:.3f}]<br>
  <b>Dominant crop / प्रमुख फसल:</b> <span class="badge">{dominant_crop}</span>
</div>

<h2>Crop Type Map / फसल प्रकार मानचित्र</h2>
<div class="map-container">
  <img src="data:image/png;base64,{map_png}" style="max-width:480px;border-radius:8px;box-shadow:0 2px 8px #ccc;">
</div>

<h2>Area by Crop Class / फसल वर्ग के अनुसार क्षेत्र</h2>
<table>
  <tr><th>Crop / फसल</th><th>Area (ha)</th><th>Coverage (%)</th></tr>
  {"".join(f"<tr><td>{k} / {CROP_NAMES_HI[CROP_NAMES_EN.index(k)]}</td><td>{v:.1f}</td><td>{crop_pct[k]:.1f}%</td></tr>" for k, v in sorted(crop_areas.items(), key=lambda x: -x[1]) if v > 0)}
</table>
"""

    if yield_rows:
        html += """<h2>Yield Forecast / उपज पूर्वानुमान</h2>
<p style="font-size:0.85em;color:#555;">90% confidence interval. Values in kg/hectare.</p>
<table>
  <tr><th>Crop</th><th>Mean (kg/ha)</th><th>Lower CI</th><th>Upper CI</th></tr>
"""
        for row in yield_rows:
            html += f"<tr><td>{row['crop']}</td><td>{row['mean']}</td><td>{row['lower']}</td><td>{row['upper']}</td></tr>"
        html += "</table>"

    html += f"""
<div class="footer">
  Generated by KhetSAR v0.1.0 &nbsp;|&nbsp; Model: U-TAE + ViT-S/16 MAE &nbsp;|&nbsp;
  Data: Sentinel-1/2 © ESA / Copernicus &nbsp;|&nbsp;
  Disclaimer: forecasts are model estimates, not official agricultural statistics.
</div>
</body></html>"""

    return html


def generate_pdf(html: str, out_path: str) -> None:
    try:
        from weasyprint import HTML
        HTML(string=html).write_pdf(out_path)
        log.info("PDF saved → %s", out_path)
    except ImportError:
        # Fallback: save as HTML if WeasyPrint not available (common on Windows)
        html_path = out_path.replace(".pdf", ".html")
        Path(html_path).write_text(html, encoding="utf-8")
        log.warning("WeasyPrint not available — saved HTML instead → %s", html_path)
