# SPDX-License-Identifier: MIT
"""Read existing application results, separate from isolated plugin validation."""
import json
import math
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from checks import require

GB7 = {"Background Blur", "Face Tracking", "Super Resolution", "Horizon Detection", "Photo Filter",
       "Video Filter", "RAW", "Feature Matching", "Path Tracer", "Particle Physics", "Fluid Simulation"}


def geekbench(log):
    text = log.read_text(errors="replace")
    version = re.search(r"Geekbench (7[.][0-9.]+) :", text)
    require(version and "Metal Information" in text and "Qualcomm Adreno 829" in text, "expected Geekbench 7 Metal on A829")
    names = re.findall(r"Running ([^\r\n]+)", text)
    scores = re.findall(r"GPU Score\s+(\d+)", text)
    require(not re.search(r"failed validation|validation failed|workload .* failed", text, re.I),
            "Geekbench validation failure")
    require(len(scores) == 1 and int(scores[0]) > 0 and len(names) == len(GB7)
            and {s.strip() for s in names} == GB7, "expected exactly one complete Metal run")
    return {"workload": "Geekbench 7 Metal", "version": version[1], "score": int(scores[0]), "cases": len(names)}


def mark(path):
    with ZipFile(path) as archive:
        data = json.loads(archive.read("Result.json"))
        xml = ET.fromstring(archive.read("Arielle.xml"))
        info = json.loads(archive.read("SI.json"))
    require(data["status"]["statusCode"] == "SUCCESS", "incomplete 3DMark workload")
    workload = data["workload"]
    resolution = data.get("settings", {}).get("rendering_resolution") or xml.findtext(".//setting[name='rendering_resolution']/value")
    expected = {"SteelNomadGt1LT": [2560, 1440], "WildLifeGt1X": [3840, 2160]}
    if isinstance(resolution, str):
        resolution = [int(i) for i in re.findall(r"\d+", resolution)]
    require(workload["name"] in expected and resolution == expected[workload["name"]], "unexpected scene or resolution")
    fps, = [float(o["value"]) for o in data["outputs"] if o["outputType"] == "TYPED_RESULT"]
    scores = {int(float(o.findtext("value"))) for o in xml.iter() if "OverallScore" in o.findtext("name", "")}
    require(len(scores) == 1 and min(scores) > 0 and math.isfinite(fps) and fps > 0
            and abs(float(xml.findtext(".//primary_result")) - fps) < .0001, "inconsistent 3DMark result")
    events = {e["eventType"]: e["msSinceStart"] for e in data["events"]}
    elapsed = events["WORKLOAD_COMPLETED"] - events["WORKLOAD_STARTED"]
    require(elapsed > 0, "invalid workload interval")
    return {"workload": workload["name"], "version": workload["version"], "pixels": resolution,
            "score": scores.pop(), "fps": fps, "ms_per_frame": 1000 / fps, "active_s": elapsed / 1000,
            "system_info": info is not None}


def read_file(path):
    row = mark(path) if path.suffix == ".3dmark-result" else geekbench(path)
    return dict(row, file=str(path), scope="external, local only")
