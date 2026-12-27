"""RunPod REST API v2 client (https://api.runpod.io/v2)."""

from __future__ import annotations

from typing import Any

import httpx

GPU_HOURLY_RATES: dict[str, dict[str, float]] = {
    "NVIDIA GeForce RTX 4090": {"COMMUNITY": 0.34, "SECURE": 0.89},
    "NVIDIA RTX A6000": {"COMMUNITY": 0.49, "SECURE": 0.79},
    "NVIDIA L40S": {"COMMUNITY": 0.79, "SECURE": 1.14},
    "NVIDIA A100 80GB PCIe": {"COMMUNITY": 1.19, "SECURE": 1.64},
    "NVIDIA L4": {"COMMUNITY": 0.32, "SECURE": 0.44},
}


def estimate_hourly_rate(gpu_id: str, cloud: str) -> float:
    tier = cloud.upper()
    rates = GPU_HOURLY_RATES.get(gpu_id)
    if not rates:
        return 0.50 if tier == "COMMUNITY" else 0.99
    return rates.get(tier, rates.get("COMMUNITY", 0.50))


def build_proxy_urls(pod_id: str) -> tuple[str, str]:
    clean_id = str(pod_id).strip()
    return (
        f"https://{clean_id}-8188.proxy.runpod.net",
        f"https://{clean_id}-8189.proxy.runpod.net",
    )


class RunPodError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"RunPod API error ({status_code}): {message}")
        self.status_code = status_code
        self.message = message


class RunPodClient:
    """Thin wrapper strictly targeting RunPod REST API v2 schemas."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.runpod.io/v2",
        transport: httpx.BaseTransport | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RunPodError(401, "RUNPOD_API_KEY is not configured in .env")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, json_body: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
            resp = client.request(method, url, headers=self._headers(), json=json_body)
        if resp.status_code >= 400:
            raise RunPodError(resp.status_code, resp.text[:400])
        if resp.status_code == 204 or not resp.content:
            return {"ok": True}
        return resp.json()

    def create_pod(
        self,
        *,
        name: str,
        image: str,
        gpu_id: str,
        cloud: str,
        disk_gb: int,
        stop_at: str,
        env: dict[str, str],
        ports: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": name,
            "image": image,
            "cloud": cloud.upper(),
            "gpu": {"id": gpu_id, "count": 1},
            "disk": int(disk_gb),
            "stopAt": stop_at,
            "ports": ports or ["8188/http", "8189/http"],
            "env": env,
        }
        return self._request("POST", "/pods", json_body=payload)

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._request("GET", f"/pods/{pod_id}")

    def list_pods(self) -> Any:
        return self._request("GET", "/pods")

    def stop_pod(self, pod_id: str) -> Any:
        return self._request("POST", f"/pods/{pod_id}/stop")

    def terminate_pod(self, pod_id: str) -> Any:
        return self._request("DELETE", f"/pods/{pod_id}")
