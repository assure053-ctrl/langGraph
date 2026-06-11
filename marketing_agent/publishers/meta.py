"""Meta Graph API publisher — Facebook Page & Instagram Business."""
import httpx
from dataclasses import dataclass
from typing import Optional

GRAPH = "https://graph.facebook.com/v20.0"


@dataclass
class PostResult:
    platform: str
    success: bool
    post_id: str = ""
    url: str = ""
    error: str = ""


class MetaPublisher:
    def __init__(self, access_token: str, page_id: str, ig_account_id: str):
        self.token = access_token
        self.page_id = page_id
        self.ig_account_id = ig_account_id

    # ── Facebook ──────────────────────────────────────────────────────

    async def post_facebook(
        self,
        message: str,
        image_url: Optional[str] = None,
        link: Optional[str] = None,
    ) -> PostResult:
        """Publish a post to a Facebook Page."""
        if not self.page_id or not self.token:
            return PostResult("facebook", False, error="PAGE_ID or ACCESS_TOKEN missing")

        async with httpx.AsyncClient(timeout=30) as client:
            if image_url:
                # Photo post
                payload = {
                    "url": image_url,
                    "caption": message,
                    "access_token": self.token,
                }
                resp = await client.post(f"{GRAPH}/{self.page_id}/photos", data=payload)
            else:
                payload = {
                    "message": message,
                    "access_token": self.token,
                }
                if link:
                    payload["link"] = link
                resp = await client.post(f"{GRAPH}/{self.page_id}/feed", data=payload)

        data = resp.json()
        if resp.is_success and ("id" in data or "post_id" in data):
            post_id = data.get("post_id") or data.get("id", "")
            return PostResult(
                "facebook", True, post_id=post_id,
                url=f"https://www.facebook.com/{post_id.replace('_', '/posts/')}",
            )
        return PostResult("facebook", False, error=str(data.get("error", data)))

    # ── Instagram ─────────────────────────────────────────────────────

    async def post_instagram(
        self,
        caption: str,
        image_url: str,
    ) -> PostResult:
        """Publish a single-image post to Instagram Business account.

        Instagram requires a publicly accessible image URL.
        """
        if not self.ig_account_id or not self.token:
            return PostResult("instagram", False, error="IG_ACCOUNT_ID or ACCESS_TOKEN missing")
        if not image_url:
            return PostResult("instagram", False, error="image_url is required for Instagram")

        async with httpx.AsyncClient(timeout=30) as client:
            # Step 1: create media container
            r1 = await client.post(
                f"{GRAPH}/{self.ig_account_id}/media",
                data={
                    "image_url": image_url,
                    "caption": caption,
                    "access_token": self.token,
                },
            )
            d1 = r1.json()
            if not r1.is_success or "id" not in d1:
                return PostResult("instagram", False, error=str(d1.get("error", d1)))

            container_id = d1["id"]

            # Step 2: publish container
            r2 = await client.post(
                f"{GRAPH}/{self.ig_account_id}/media_publish",
                data={
                    "creation_id": container_id,
                    "access_token": self.token,
                },
            )
            d2 = r2.json()

        if r2.is_success and "id" in d2:
            post_id = d2["id"]
            return PostResult(
                "instagram", True, post_id=post_id,
                url=f"https://www.instagram.com/p/{post_id}/",
            )
        return PostResult("instagram", False, error=str(d2.get("error", d2)))

    async def get_page_info(self) -> dict:
        """Fetch page name and follower count for dashboard."""
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                f"{GRAPH}/{self.page_id}",
                params={"fields": "name,fan_count", "access_token": self.token},
            )
        return r.json()
