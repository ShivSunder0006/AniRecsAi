"""
MAL API PKCE OAuth flow + add to 'Plan to Watch'
"""

import base64, hashlib, os, secrets
from typing import List, Tuple, Dict, Any
import requests

MAL_AUTH_URL = "https://myanimelist.net/v1/oauth2/authorize"
MAL_TOKEN_URL = "https://myanimelist.net/v1/oauth2/token"
MAL_API_BASE = "https://api.myanimelist.net/v2"
_PKCE_STORE: Dict[str, str] = {}


def _require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise EnvironmentError(f"Missing env var: {name}")
    return val


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_code_verifier() -> str:
    return _b64url(os.urandom(64))


def _generate_code_challenge(verifier: str) -> str:
    return _b64url(hashlib.sha256(verifier.encode()).digest())


def generate_authorization_url() -> Tuple[str, str]:
    client_id = _require_env("MAL_CLIENT_ID")
    redirect_uri = _require_env("MAL_REDIRECT_URI")

    verifier = _generate_code_verifier()
    challenge = _generate_code_challenge(verifier)
    state = secrets.token_urlsafe(16)
    _PKCE_STORE["code_verifier"] = verifier
    _PKCE_STORE["state"] = state

    params = {
        "response_type": "code",
        "client_id": client_id,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "redirect_uri": redirect_uri,
        "state": state,
    }
    query = "&".join([f"{k}={requests.utils.quote(str(v))}" for k, v in params.items()])
    return f"{MAL_AUTH_URL}?{query}", state


def exchange_code_for_token(auth_code: str) -> Dict[str, Any]:
    client_id = _require_env("MAL_CLIENT_ID")
    redirect_uri = _require_env("MAL_REDIRECT_URI")
    verifier = _PKCE_STORE.get("code_verifier")
    if not verifier:
        raise RuntimeError("No code_verifier stored. Generate URL again.")

    data = {
        "client_id": client_id,
        "code": auth_code,
        "code_verifier": verifier,
        "grant_type": "authorization_code",
        "redirect_uri": redirect_uri,
    }
    resp = requests.post(MAL_TOKEN_URL, data=data, timeout=30)
    resp.raise_for_status()
    return resp.json()


def add_plan_to_watch(access_token: str, anime_ids: List[int]) -> Tuple[List[int], List[Tuple[int, str]]]:
    headers = {"Authorization": f"Bearer {access_token}"}
    successes, failures = [], []
    for aid in anime_ids:
        url = f"{MAL_API_BASE}/anime/{int(aid)}/my_list_status"
        try:
            resp = requests.patch(url, headers=headers, data={"status": "plan_to_watch"}, timeout=30)
            if resp.status_code in (200, 201):
                successes.append(int(aid))
            else:
                failures.append((int(aid), f"{resp.status_code}: {resp.text}"))
        except requests.RequestException as e:
            failures.append((int(aid), str(e)))
    return successes, failures
