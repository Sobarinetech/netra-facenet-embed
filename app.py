import base64
import binascii
import hmac
import ipaddress
import os
import socket
import time
from io import BytesIO
from typing import List, Literal, Optional
from urllib.parse import urljoin, urlparse

import httpx
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

API_KEY = os.environ.get("API_KEY", "")
PRETRAINED_WEIGHTS = os.environ.get("PRETRAINED_WEIGHTS", "vggface2")
MIN_FACE_PROB = float(os.environ.get("MIN_FACE_PROB", "0.90"))
MAX_IMAGE_MB = float(os.environ.get("MAX_IMAGE_MB", "10"))
MAX_IMAGE_BYTES = int(MAX_IMAGE_MB * 1024 * 1024)
URL_FETCH_TIMEOUT_S = float(os.environ.get("URL_FETCH_TIMEOUT_S", "10"))
ALLOW_IMAGE_URLS = os.environ.get("ALLOW_IMAGE_URLS", "true").lower() == "true"
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_REDIRECTS = 3
Image.MAX_IMAGE_PIXELS = 25_000_000
if not API_KEY:
    raise RuntimeError("API_KEY environment variable is required")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mtcnn = MTCNN(keep_all=True, image_size=160, margin=14, device=device)
resnet = InceptionResnetV1(pretrained=PRETRAINED_WEIGHTS).eval().to(device)
app = FastAPI(title="Netra AI - InceptionResnetV1 Embedding Service")

def verify_api_key(authorization: Optional[str] = Header(default=None)) -> None:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_or_invalid_auth")
    token = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(token, API_KEY):
        raise HTTPException(status_code=401, detail="invalid_api_key")

def _assert_public_host(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="invalid_url_scheme")
    hostname = parsed.hostname
    if not hostname:
        raise HTTPException(status_code=400, detail="invalid_url_host")
    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        raise HTTPException(status_code=400, detail="dns_resolution_failed")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            raise HTTPException(status_code=400, detail="disallowed_url_host")

async def _fetch_image_bytes(url: str) -> bytes:
    if not ALLOW_IMAGE_URLS:
        raise HTTPException(status_code=403, detail="image_urls_disabled")
    current = url
    async with httpx.AsyncClient(timeout=URL_FETCH_TIMEOUT_S, follow_redirects=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _assert_public_host(current)
            async with client.stream("GET", current) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("location")
                    if not loc:
                        raise HTTPException(status_code=400, detail="invalid_redirect")
                    current = urljoin(current, loc)
                    continue
                if resp.status_code != 200:
                    raise HTTPException(status_code=400, detail=f"image_fetch_failed_{resp.status_code}")
                chunks, total = [], 0
                async for chunk in resp.aiter_bytes():
                    total += len(chunk)
                    if total > MAX_IMAGE_BYTES:
                        raise HTTPException(status_code=413, detail="image_too_large")
                    chunks.append(chunk)
                return b"".join(chunks)
    raise HTTPException(status_code=400, detail="too_many_redirects")

def _decode_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="image_too_large")
    try:
        img = Image.open(BytesIO(raw))
        if img.format not in ALLOWED_FORMATS:
            raise HTTPException(status_code=415, detail="unsupported_image_format")
        return img.convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="invalid_image_data")
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="image_dimensions_too_large")

def _extract_embeddings(img: Image.Image, mode: Literal["largest", "all"] = "largest"):
    boxes, probs = mtcnn.detect(img)
    if boxes is None or probs is None:
        raise HTTPException(status_code=422, detail="no_face_detected")
    valid = [(i, box, float(prob)) for i, (box, prob) in enumerate(zip(boxes, probs)) if prob is not None and float(prob) >= MIN_FACE_PROB]
    if not valid:
        raise HTTPException(status_code=422, detail="no_face_detected")
    if mode == "largest":
        valid.sort(key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1]), reverse=True)
        valid = [valid[0]]
    kept_boxes = np.array([v[1] for v in valid], dtype=np.float32)
    face_tensors = mtcnn.extract(img, kept_boxes, save_path=None)
    if face_tensors is None:
        raise HTTPException(status_code=422, detail="no_face_detected")
    if face_tensors.ndim == 3:
        face_tensors = face_tensors.unsqueeze(0)
    with torch.no_grad():
        embeddings = resnet(face_tensors.to(device)).cpu().numpy()
    faces = []
    for (_, box, prob), emb in zip(valid, embeddings):
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        faces.append({"bbox": [round(float(c), 2) for c in box], "confidence": round(prob, 4), "embedding": emb.tolist()})
    return faces

@app.get("/health")
def health():
    return {"status": "ok", "model": "inception_resnet_v1", "pretrained": PRETRAINED_WEIGHTS, "embedding_dim": 512, "device": str(device)}

@app.post("/embed", dependencies=[Depends(verify_api_key)])
async def embed(request: Request):
    started = time.perf_counter()
    content_type = request.headers.get("content-type", "")
    mode: Literal["largest", "all"] = "largest"
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        file = form.get("file")
        if file is None or not hasattr(file, "read"):
            raise HTTPException(status_code=400, detail="missing_file")
        raw_mode = str(form.get("mode", "largest"))
        if raw_mode in {"largest", "all"}:
            mode = raw_mode  # type: ignore[assignment]
        raw_bytes = await file.read()
    elif content_type.startswith("application/json"):
        body = await request.json()
        raw_mode = body.get("mode", "largest")
        if raw_mode in {"largest", "all"}:
            mode = raw_mode
        if body.get("image_url"):
            raw_bytes = await _fetch_image_bytes(body["image_url"])
        elif body.get("image_base64"):
            b64 = body["image_base64"]
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64, validate=True)
            except (binascii.Error, ValueError):
                raise HTTPException(status_code=400, detail="invalid_base64")
        else:
            raise HTTPException(status_code=400, detail="provide_image_url_or_image_base64")
    else:
        raise HTTPException(status_code=415, detail="unsupported_content_type")
    faces = _extract_embeddings(_decode_image(raw_bytes), mode=mode)
    return {"model": f"inception_resnet_v1_{PRETRAINED_WEIGHTS}", "embedding_dim": 512, "face_count": len(faces), "faces": faces, "processing_ms": int((time.perf_counter() - started) * 1000)}

class CompareRequest(BaseModel):
    embedding_a: List[float]
    embedding_b: List[float]
    threshold: float = 0.65

@app.post("/compare", dependencies=[Depends(verify_api_key)])
def compare(payload: CompareRequest):
    if len(payload.embedding_a) != 512 or len(payload.embedding_b) != 512:
        raise HTTPException(status_code=400, detail="embeddings_must_be_512_dim")
    a = np.asarray(payload.embedding_a, dtype=np.float32)
    b = np.asarray(payload.embedding_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        raise HTTPException(status_code=400, detail="zero_vector")
    sim = float(np.dot(a, b) / denom)
    return {"cosine_similarity": round(sim, 6), "distance": round(1.0 - sim, 6), "threshold": payload.threshold, "match": sim >= payload.threshold}
