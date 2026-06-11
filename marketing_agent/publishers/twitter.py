"""X (Twitter) API v2 publisher."""
import httpx
import hashlib, hmac, time, urllib.parse, base64, os, secrets
from dataclasses import dataclass
from typing import Optional
from .meta import PostResult


UPLOAD_URL = "https://upload.twitter.com/1.1/media/upload.json"
TWEET_URL  = "https://api.twitter.com/2/tweets"


class XPublisher:
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        access_token: str,
        access_token_secret: str,
        bearer_token: str,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.access_token = access_token
        self.access_token_secret = access_token_secret
        self.bearer_token = bearer_token

    # ── OAuth 1.0a header (needed for v1.1 media upload + v2 tweets) ──

    def _oauth1_header(self, method: str, url: str, params: dict) -> str:
        nonce = secrets.token_hex(16)
        ts = str(int(time.time()))

        oauth = {
            "oauth_consumer_key": self.api_key,
            "oauth_nonce": nonce,
            "oauth_signature_method": "HMAC-SHA1",
            "oauth_timestamp": ts,
            "oauth_token": self.access_token,
            "oauth_version": "1.0",
        }
        all_params = {**params, **oauth}
        sorted_params = "&".join(
            f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(str(v), safe='')}"
            for k, v in sorted(all_params.items())
        )
        base = "&".join([
            method.upper(),
            urllib.parse.quote(url, safe=""),
            urllib.parse.quote(sorted_params, safe=""),
        ])
        signing_key = f"{urllib.parse.quote(self.api_secret, safe='')}&{urllib.parse.quote(self.access_token_secret, safe='')}"
        sig = base64.b64encode(
            hmac.new(signing_key.encode(), base.encode(), hashlib.sha1).digest()
        ).decode()
        oauth["oauth_signature"] = sig

        return "OAuth " + ", ".join(
            f'{urllib.parse.quote(k, safe="")}="{urllib.parse.quote(v, safe="")}"'
            for k, v in sorted(oauth.items())
        )

    # ── Media upload (v1.1) ───────────────────────────────────────────

    async def _upload_media(self, image_bytes: bytes, mime: str = "image/jpeg") -> Optional[str]:
        b64 = base64.b64encode(image_bytes).decode()
        params: dict = {}
        auth = self._oauth1_header("POST", UPLOAD_URL, params)
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                UPLOAD_URL,
                data={"media_data": b64},
                headers={"Authorization": auth},
            )
        data = r.json()
        return str(data.get("media_id_string")) if r.is_success else None

    # ── Tweet ─────────────────────────────────────────────────────────

    async def post_tweet(
        self,
        text: str,
        image_url: Optional[str] = None,
    ) -> PostResult:
        if not self.api_key or not self.access_token:
            return PostResult("twitter", False, error="API credentials missing")

        media_id = None
        if image_url:
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.get(image_url)
            if r.is_success:
                content_type = r.headers.get("content-type", "image/jpeg").split(";")[0]
                media_id = await self._upload_media(r.content, content_type)

        body: dict = {"text": text}
        if media_id:
            body["media"] = {"media_ids": [media_id]}

        auth = self._oauth1_header("POST", TWEET_URL, {})
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(
                TWEET_URL,
                json=body,
                headers={
                    "Authorization": auth,
                    "Content-Type": "application/json",
                },
            )
        data = r.json()
        if r.is_success and "data" in data:
            tweet_id = data["data"]["id"]
            return PostResult(
                "twitter", True, post_id=tweet_id,
                url=f"https://x.com/i/web/status/{tweet_id}",
            )
        return PostResult("twitter", False, error=str(data.get("errors") or data.get("detail") or data))
