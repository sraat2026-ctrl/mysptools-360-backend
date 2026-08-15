from __future__ import annotations

import json
import math
import os
import secrets
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse

router = APIRouter(prefix="/api/panorama", tags=["photo-sphere"])
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "panorama_results"
RESULTS.mkdir(parents=True, exist_ok=True)
FRONTEND_URL = os.getenv("PANORAMA_FRONTEND_URL", "https://mysptools.com/tools/mobile-360-photo-sphere.html")
CLIENT_ID = os.getenv("GOOGLE_STREETVIEW_CLIENT_ID", "").strip()
CLIENT_SECRET = os.getenv("GOOGLE_STREETVIEW_CLIENT_SECRET", "").strip()
REDIRECT_URI = os.getenv("GOOGLE_STREETVIEW_REDIRECT_URI", "").strip()
SCOPE = "https://www.googleapis.com/auth/streetviewpublish"

_results: dict[str, dict[str, Any]] = {}
_sessions: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def _targets(raw: str) -> list[dict[str, float]]:
    try:
        data = json.loads(raw)
        out = [{"yaw": float(x["yaw"]), "pitch": float(x["pitch"])} for x in data]
    except Exception as exc:
        raise HTTPException(400, "Invalid capture directions") from exc
    if not 20 <= len(out) <= 40:
        raise HTTPException(400, "Expected between 20 and 40 capture directions")
    return out


async def _decode(files: list[UploadFile]) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    total = 0
    for item in files:
        raw = await item.read()
        total += len(raw)
        if total > 100 * 1024 * 1024:
            raise HTTPException(413, "Capture set exceeds 100 MB")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 240:
            raise HTTPException(400, f"Could not decode {item.filename or 'capture'}")
        images.append(image)
    return images


def _rotation(yaw: float, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, p = math.radians(yaw), math.radians(pitch)
    forward = np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)], np.float32)
    right = np.array([math.cos(y), 0.0, -math.sin(y)], np.float32)
    up = np.cross(forward, right)
    return right, up, forward


def build_equirectangular(images: list[np.ndarray], directions: list[dict[str, float]], width: int = 4096) -> np.ndarray:
    """Project known, guided perspective captures into one 2:1 equirectangular image."""
    height = width // 2
    accum = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width), np.float32)
    for source, direction in zip(images, directions):
        ih, iw = source.shape[:2]
        # Phone wide camera estimate. Overlap from the 40-degree guide absorbs device differences.
        hfov = math.radians(72.0)
        vfov = 2 * math.atan(math.tan(hfov / 2) * ih / iw)
        fx, fy = iw / (2 * math.tan(hfov / 2)), ih / (2 * math.tan(vfov / 2))
        yaw0, pitch0 = float(direction["yaw"]), float(direction["pitch"])
        col0 = int(((yaw0 - 52) % 360) / 360 * width)
        cols = max(8, int(104 / 360 * width))
        xs = (np.arange(cols, dtype=np.int32) + col0) % width
        row_top = max(0, int((90 - min(90, pitch0 + 52)) / 180 * height))
        row_bottom = min(height, int((90 - max(-90, pitch0 - 52)) / 180 * height) + 1)
        ys = np.arange(row_top, row_bottom, dtype=np.int32)
        lon = (xs.astype(np.float32) / width * 2 * np.pi) - np.pi
        lat = (np.pi / 2) - (ys.astype(np.float32) / height * np.pi)
        lon_grid, lat_grid = np.meshgrid(lon, lat)
        clat = np.cos(lat_grid)
        rays = np.stack((clat * np.sin(lon_grid), np.sin(lat_grid), clat * np.cos(lon_grid)), axis=-1)
        right, up, forward = _rotation(yaw0, pitch0)
        xc = rays @ right
        yc = rays @ up
        zc = rays @ forward
        map_x = fx * (xc / np.maximum(zc, 1e-5)) + iw / 2
        map_y = ih / 2 - fy * (yc / np.maximum(zc, 1e-5))
        valid = (zc > 0) & (map_x >= 1) & (map_x < iw - 2) & (map_y >= 1) & (map_y < ih - 2)
        sampled = cv2.remap(source, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        edge_x = 1 - np.abs(map_x - iw / 2) / (iw / 2)
        edge_y = 1 - np.abs(map_y - ih / 2) / (ih / 2)
        alpha = np.clip(np.minimum(edge_x, edge_y), 0, 1) ** 1.6
        alpha *= valid.astype(np.float32)
        view_acc = accum[row_top:row_bottom][:, xs]
        view_w = weights[row_top:row_bottom][:, xs]
        view_acc += sampled.astype(np.float32) * alpha[..., None]
        view_w += alpha
        accum[row_top:row_bottom][:, xs] = view_acc
        weights[row_top:row_bottom][:, xs] = view_w
    pano = np.divide(accum, np.maximum(weights[..., None], 1e-5))
    missing = (weights < 0.02).astype(np.uint8) * 255
    pano = np.clip(pano, 0, 255).astype(np.uint8)
    if missing.mean() > 0:
        pano = cv2.inpaint(pano, missing, 5, cv2.INPAINT_TELEA)
    return pano


def _xmp_segment(width: int, height: int, lat: float | None, lng: float | None) -> bytes:
    gps = ""
    if lat is not None and lng is not None:
        gps = f'<exif:GPSLatitude>{lat:.8f}</exif:GPSLatitude><exif:GPSLongitude>{lng:.8f}</exif:GPSLongitude>'
    packet = f'''<?xpacket begin="\ufeff"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:GPano="http://ns.google.com/photos/1.0/panorama/" xmlns:exif="http://ns.adobe.com/exif/1.0/" GPano:UsePanoramaViewer="True" GPano:ProjectionType="equirectangular" GPano:FullPanoWidthPixels="{width}" GPano:FullPanoHeightPixels="{height}" GPano:CroppedAreaImageWidthPixels="{width}" GPano:CroppedAreaImageHeightPixels="{height}" GPano:CroppedAreaLeftPixels="0" GPano:CroppedAreaTopPixels="0">{gps}</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'''.encode("utf-8")
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + packet
    return b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload


def save_photo_sphere(path: Path, image: np.ndarray, lat: float | None, lng: float | None) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise RuntimeError("Could not encode panorama")
    raw = encoded.tobytes()
    path.write_bytes(raw[:2] + _xmp_segment(image.shape[1], image.shape[0], lat, lng) + raw[2:])


@router.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "engine": "guided-spherical-projection", "google_oauth_configured": bool(CLIENT_ID and CLIENT_SECRET and REDIRECT_URI)}


@router.post("/stitch")
async def stitch(
    images: list[UploadFile] = File(...),
    targets: str = Form(...),
    latitude: str = Form(""),
    longitude: str = Form(""),
):
    directions = _targets(targets)
    if len(images) != len(directions):
        raise HTTPException(400, "The number of photos does not match the capture directions")
    decoded = await _decode(images)
    try:
        lat = float(latitude) if latitude else None
        lng = float(longitude) if longitude else None
    except ValueError as exc:
        raise HTTPException(400, "Invalid GPS coordinates") from exc
    job_id = uuid.uuid4().hex
    path = RESULTS / f"{job_id}.jpg"
    try:
        pano = build_equirectangular(decoded, directions)
        save_photo_sphere(path, pano, lat, lng)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(500, f"Panorama stitching failed: {exc}") from exc
    with _lock:
        _results[job_id] = {"path": str(path), "lat": lat, "lng": lng, "created": time.time()}
    return {"job_id": job_id, "width": 4096, "height": 2048, "download_url": f"/api/panorama/result/{job_id}", "publish_ready": bool(lat is not None and lng is not None)}


@router.get("/result/{job_id}")
def result(job_id: str):
    with _lock:
        item = _results.get(job_id)
    path = Path(item["path"]) if item else RESULTS / f"{job_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "Panorama not found")
    return FileResponse(path, media_type="image/jpeg", filename="mysptools-photo-sphere.jpg")


def _oauth_ready() -> None:
    if not (CLIENT_ID and CLIENT_SECRET and REDIRECT_URI):
        raise HTTPException(503, "Google Street View OAuth is not configured on the server")


def _session(request: Request) -> tuple[str, dict[str, Any] | None]:
    sid = request.cookies.get("mysp_panorama_session", "")
    with _lock:
        return sid, _sessions.get(sid)


@router.get("/google/status")
def google_status(request: Request) -> dict[str, Any]:
    _, session = _session(request)
    return {"configured": bool(CLIENT_ID and CLIENT_SECRET and REDIRECT_URI), "connected": bool(session and session.get("access_token"))}


@router.get("/google/connect")
def google_connect(request: Request):
    _oauth_ready()
    sid = secrets.token_urlsafe(24)
    state = secrets.token_urlsafe(24)
    with _lock:
        _sessions[sid] = {"state": state, "created": time.time()}
    query = urllib.parse.urlencode({"client_id": CLIENT_ID, "redirect_uri": REDIRECT_URI, "response_type": "code", "scope": SCOPE, "access_type": "offline", "include_granted_scopes": "true", "prompt": "consent", "state": state})
    response = RedirectResponse("https://accounts.google.com/o/oauth2/v2/auth?" + query)
    # The API and mysptools.com may use different domains, so this OAuth session
    # must be usable by credentialed cross-site fetches after Google redirects back.
    response.set_cookie("mysp_panorama_session", sid, httponly=True, secure=True, samesite="none", max_age=3600)
    return response


def _post_json(url: str, token: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    body = json.dumps(data).encode() if data is not None else b""
    req = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=45) as res:
        return json.loads(res.read() or b"{}")


@router.get("/google/callback")
def google_callback(request: Request, code: str = "", state: str = ""):
    _oauth_ready()
    sid, session = _session(request)
    if not session or not code or not secrets.compare_digest(state, session.get("state", "")):
        raise HTTPException(400, "Invalid or expired Google authorization")
    payload = urllib.parse.urlencode({"code": code, "client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "redirect_uri": REDIRECT_URI, "grant_type": "authorization_code"}).encode()
    req = urllib.request.Request("https://oauth2.googleapis.com/token", data=payload, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            tokens = json.loads(res.read())
    except Exception as exc:
        raise HTTPException(502, "Google token exchange failed") from exc
    with _lock:
        _sessions[sid].update(tokens)
    return RedirectResponse(FRONTEND_URL + "?google=connected")


@router.post("/google/publish/{job_id}")
def google_publish(job_id: str, request: Request):
    _, session = _session(request)
    if not session or not session.get("access_token"):
        raise HTTPException(401, "Connect your Google account first")
    with _lock:
        item = _results.get(job_id)
    if not item or not Path(item["path"]).exists():
        raise HTTPException(404, "Panorama not found")
    if item.get("lat") is None or item.get("lng") is None:
        raise HTTPException(400, "Location is required before publishing")
    token = session["access_token"]
    try:
        upload = _post_json("https://streetviewpublish.googleapis.com/v1/photo:startUpload", token)
        upload_url = upload["uploadUrl"]
        raw = Path(item["path"]).read_bytes()
        req = urllib.request.Request(upload_url, data=raw, headers={"Authorization": f"Bearer {token}", "Content-Type": "image/jpeg", "X-Goog-Upload-Protocol": "raw"}, method="POST")
        with urllib.request.urlopen(req, timeout=120):
            pass
        photo = _post_json("https://streetviewpublish.googleapis.com/v1/photo", token, {"uploadReference": {"uploadUrl": upload_url}, "pose": {"latLngPair": {"latitude": item["lat"], "longitude": item["lng"]}}, "captureTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(item["created"]))})
        return {"status": "published", "photo": photo}
    except Exception as exc:
        raise HTTPException(502, f"Google Street View publishing failed: {exc}") from exc
