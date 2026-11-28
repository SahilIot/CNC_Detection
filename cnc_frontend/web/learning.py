"""AI Model Management page and proxy to the backend's /learning API.

Browser -> /ai-models/api/<path> -> backend /learning/<path>

There is no login (like the rest of the dashboard). The name the
administrator types in the page is forwarded as X-Admin-User so approvals,
rejections and deployments are attributed in the audit log.

State-changing calls must carry ``X-Requested-With: fetch``. Browsers do not
let other websites set that header on cross-site requests, so a malicious
page cannot make a visitor's browser approve or deploy a model.
"""
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request as UrlRequest, urlopen

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates

from database.db import list_machines

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")
router = APIRouter()
PASSTHROUGH_TYPES = ("image/", "application/zip")


def backend_url():
    return os.getenv("CNC_BACKEND_URL", "http://127.0.0.1:9000").rstrip("/")


@router.get("/ai-models", response_class=HTMLResponse)
def ai_models_page(request: Request):
    cameras = {f"camera_{m['id']:02d}": m["name"] for m in list_machines()}
    return templates.TemplateResponse(request, "ai_models.html", {"cameras": cameras},
                                      headers={"Cache-Control": "no-store"})


@router.api_route("/ai-models/api/{path:path}", methods=["GET", "POST", "PUT"])
async def proxy(path: str, request: Request):
    if request.method != "GET" and request.headers.get("x-requested-with") != "fetch":
        raise HTTPException(403, "Missing X-Requested-With header")
    query = urlencode(list(request.query_params.multi_items()))
    url = f"{backend_url()}/learning/{quote(path, safe='/')}" + (f"?{query}" if query else "")
    body = (await request.body() or b"{}") if request.method != "GET" else None
    headers = {"Content-Type": "application/json"}
    actor = (request.headers.get("x-admin-user") or "").strip()
    if actor:
        headers["X-Admin-User"] = actor[:80]
    upstream = UrlRequest(url, data=body, method=request.method, headers=headers)
    try:
        response = urlopen(upstream, timeout=120)
    except HTTPError as exc:
        return Response(exc.read(), status_code=exc.code,
                        media_type=exc.headers.get("content-type", "application/json"))
    except OSError as exc:  # URLError, timeouts, connection resets
        raise HTTPException(502, f"CNC backend unavailable: {exc}") from exc
    content_type = response.headers.get("content-type", "application/json")
    if content_type.startswith(PASSTHROUGH_TYPES):
        extra = {"Cache-Control": "private, max-age=300"}
        if response.headers.get("content-disposition"):
            extra["Content-Disposition"] = response.headers["content-disposition"]

        def stream():
            try:
                while chunk := response.read(64 * 1024):
                    yield chunk
            finally:
                response.close()
        return StreamingResponse(stream(), media_type=content_type, headers=extra)
    with response:
        return Response(response.read(), status_code=response.status, media_type=content_type)
