"""Marketing Agent — FastAPI web application."""
from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import Annotated, Optional
import uvicorn

from config import get_settings
from publishers import MetaPublisher, XPublisher, PostResult

app = FastAPI(title="Marketing Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


def _meta() -> MetaPublisher:
    s = get_settings()
    return MetaPublisher(s.META_ACCESS_TOKEN, s.META_PAGE_ID, s.META_IG_ACCOUNT_ID)


def _x() -> XPublisher:
    s = get_settings()
    return XPublisher(
        s.X_API_KEY, s.X_API_SECRET,
        s.X_ACCESS_TOKEN, s.X_ACCESS_TOKEN_SECRET,
        s.X_BEARER_TOKEN,
    )


# ── Pages ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    s = get_settings()
    return templates.TemplateResponse(request, "settings.html", {
        "settings": {
            "META_APP_ID": s.META_APP_ID,
            "META_PAGE_ID": s.META_PAGE_ID,
            "META_IG_ACCOUNT_ID": s.META_IG_ACCOUNT_ID,
            "META_ACCESS_TOKEN": "***" if s.META_ACCESS_TOKEN else "",
            "X_API_KEY": "***" if s.X_API_KEY else "",
            "X_ACCESS_TOKEN": "***" if s.X_ACCESS_TOKEN else "",
            "X_BEARER_TOKEN": "***" if s.X_BEARER_TOKEN else "",
        },
    })


# ── API endpoints ─────────────────────────────────────────────────────

@app.post("/api/publish/facebook")
async def publish_facebook(
    message: Annotated[str, Form()],
    image_url: Annotated[Optional[str], Form()] = None,
    link: Annotated[Optional[str], Form()] = None,
):
    result = await _meta().post_facebook(message, image_url or None, link or None)
    return _result_json(result)


@app.post("/api/publish/instagram")
async def publish_instagram(
    caption: Annotated[str, Form()],
    image_url: Annotated[str, Form()],
):
    result = await _meta().post_instagram(caption, image_url)
    return _result_json(result)


@app.post("/api/publish/twitter")
async def publish_twitter(
    text: Annotated[str, Form()],
    image_url: Annotated[Optional[str], Form()] = None,
):
    result = await _x().post_tweet(text, image_url or None)
    return _result_json(result)


@app.post("/api/publish/all")
async def publish_all(
    message: Annotated[str, Form()],
    image_url: Annotated[Optional[str], Form()] = None,
    link: Annotated[Optional[str], Form()] = None,
    facebook: Annotated[bool, Form()] = False,
    instagram: Annotated[bool, Form()] = False,
    twitter: Annotated[bool, Form()] = False,
):
    """Publish to multiple platforms at once."""
    import asyncio

    tasks = []
    if facebook:
        tasks.append(_meta().post_facebook(message, image_url or None, link or None))
    if instagram:
        if not image_url:
            raise HTTPException(400, "Instagram requires an image_url")
        tasks.append(_meta().post_instagram(message, image_url))
    if twitter:
        tasks.append(_x().post_tweet(message, image_url or None))

    if not tasks:
        raise HTTPException(400, "Select at least one platform")

    results: list[PostResult] = await asyncio.gather(*tasks)
    return {"results": [vars(r) for r in results]}


@app.get("/api/facebook/info")
async def facebook_info():
    try:
        data = await _meta().get_page_info()
        return data
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── helpers ───────────────────────────────────────────────────────────

def _result_json(r: PostResult):
    if r.success:
        return {"success": True, "post_id": r.post_id, "url": r.url}
    raise HTTPException(status_code=502, detail=r.error)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
