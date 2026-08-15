import base64
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import runpod

from panorama_engine import build_equirectangular, save_photo_sphere


def _decode_image(value: str) -> np.ndarray:
    if "," in value and value.lstrip().startswith("data:"):
        value = value.split(",", 1)[1]
    raw = base64.b64decode(value, validate=True)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("One of the supplied images is invalid")
    return image


def handler(job):
    payload = job.get("input") or {}
    encoded_images = payload.get("images") or []
    targets = payload.get("targets") or []
    if isinstance(targets, str):
        targets = json.loads(targets)
    if not 20 <= len(encoded_images) <= 40:
        raise ValueError("Supply between 20 and 40 guided captures")
    if len(encoded_images) != len(targets):
        raise ValueError("Image and direction counts do not match")

    images = [_decode_image(value) for value in encoded_images]
    latitude = payload.get("latitude")
    longitude = payload.get("longitude")
    latitude = float(latitude) if latitude not in (None, "") else None
    longitude = float(longitude) if longitude not in (None, "") else None

    panorama = build_equirectangular(images, targets, width=4096)
    with tempfile.TemporaryDirectory() as directory:
        result = Path(directory) / "photo-sphere.jpg"
        save_photo_sphere(result, panorama, latitude, longitude)
        encoded = base64.b64encode(result.read_bytes()).decode("ascii")
    return {
        "image_base64": encoded,
        "mime_type": "image/jpeg",
        "width": 4096,
        "height": 2048,
    }


runpod.serverless.start({"handler": handler})
