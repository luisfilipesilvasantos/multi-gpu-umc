#!/usr/bin/env python3
"""UMC service client (stdlib only — no installs required).

Talks to the localhost UMC API at 127.0.0.1:8745.
Degrades gracefully: if the service is not reachable, every call
returns a fallback payload with degraded=True instead of raising.

Usage:
    from umc_service_client import UMCClient
    c = UMCClient()
    print(c.health())
    print(c.pools())
    print(c.status())
"""

import json
import urllib.error
import urllib.request

HOST = "127.0.0.1"
PORT = 8745
BASE_URL = f"http://{HOST}:{PORT}"
TIMEOUT_S = 2.0  # short timeout so degraded mode is quick


class ServiceUnavailable(Exception):
    """Raised internally when the service cannot be reached."""

class UMCClient:
    """Client for the UMC service API with graceful degradation."""

    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = TIMEOUT_S):
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Low-level request
    # ------------------------------------------------------------------
    def _get(self, path: str) -> dict:
        url = self.base_url + path
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ConnectionRefusedError,
                OSError, TimeoutError) as exc:
            raise ServiceUnavailable(str(exc)) from exc
        except json.JSONDecodeError as exc:
            raise ServiceUnavailable(f"bad JSON from {path}: {exc}") from exc

    # ------------------------------------------------------------------
    # Degraded-mode fallback payloads
    # ------------------------------------------------------------------
    @staticmethod
    def _degraded(reason: str, **extra) -> dict:
        payload = {
            "degraded": True,
            "reason": reason,
            "available": False,
        }
        payload.update(extra)
        return payload
