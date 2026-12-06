"""VLM 2D grounding. The trusted geometry writer computes all world coordinates."""

import base64
import io
import json

import requests
from PIL import Image

VISION_PROMPT = """Describe up to 10 clearly visible navigation landmarks in this image.
Return ONLY a JSON array. Each item: {"label":"building|bridge|car|tree|sign|person|road",
"color":"red|yellow|blue|green|white|gray|black|brown|null",
"bbox":[x1,y1,x2,y2],"confidence":0.0}.
Bounding boxes use integer coordinates on a 0..1000 normalized image grid.
Use generic labels; do not infer invisible objects or world coordinates.
confidence is a rough detector score, not a calibrated probability. Do not label the sky or ground as buildings.
"""


def detect(endpoint, image_path):
    with Image.open(image_path) as image:
        width, height = image.size
        rgb = image.convert("RGB")
        rgb.thumbnail((640, 640))
        buffer = io.BytesIO()
        rgb.save(buffer, format="PNG")
    response = requests.post(
        endpoint.rstrip("/") + "/generate",
        json={
            "messages": [{"role": "user", "content": VISION_PROMPT}],
            "image_b64": base64.b64encode(buffer.getvalue()).decode(),
            "max_new_tokens": 900,
        },
        timeout=180,
    )
    response.raise_for_status()
    result = response.json()
    text = result["text"]
    left, right = text.find("["), text.rfind("]")
    if left < 0 or right <= left:
        raise ValueError("Vision model did not return a JSON array")
    parsed = json.loads(text[left : right + 1])
    if not isinstance(parsed, list):
        raise TypeError("Vision response must be a list")
    detections, rejected = [], []
    allowed_labels = {"building", "bridge", "car", "tree", "sign", "person", "road"}
    for item in parsed[:20]:
        try:
            if item["label"] not in allowed_labels:
                raise ValueError("Unsupported label")
            x1, y1, x2, y2 = map(float, item["bbox"])
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                raise ValueError("Invalid normalized bbox")
            confidence = float(item["confidence"])
            if not 0.25 <= confidence <= 1.0:
                raise ValueError("Low/invalid score")
            color = item.get("color")
            if color == "null":
                color = None
            if color is not None and color not in {
                "red",
                "yellow",
                "blue",
                "green",
                "white",
                "gray",
                "black",
                "brown",
            }:
                raise ValueError("Unsupported color")
            detections.append(
                {
                    "label": item["label"],
                    "color": color,
                    "bbox": [x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000],
                    "confidence": confidence,
                    "source": "qwen_vlm_2d_grounding",
                }
            )
        except (ValueError, TypeError, KeyError) as exc:
            rejected.append(str(exc))
    return detections, {"raw": text, "usage": result.get("usage"), "rejected": rejected}
