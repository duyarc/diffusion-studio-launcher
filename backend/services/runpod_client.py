"""RunPod REST API v2 client (https://api.runpod.io/v2)."""

from __future__ import annotations

import time
from typing import Any

import httpx

GPU_HOURLY_RATES: dict[str, dict[str, float]] = {
    "NVIDIA RTX A5000": {"COMMUNITY": 0.16, "SECURE": 0.27},
    "NVIDIA GeForce RTX 4090": {"COMMUNITY": 0.34, "SECURE": 0.89},
    "NVIDIA A40": {"COMMUNITY": 0.39, "SECURE": 0.59},
    "NVIDIA RTX A6000": {"COMMUNITY": 0.49, "SECURE": 0.79},
    "NVIDIA RTX PRO 4000 Blackwell": {"COMMUNITY": 0.44, "SECURE": 0.57},
    "NVIDIA RTX PRO 4500 Blackwell": {"COMMUNITY": 0.58, "SECURE": 0.72},
    "NVIDIA RTX PRO 4500 Blackwell Server Edition": {"COMMUNITY": 0.58, "SECURE": 0.72},
    "NVIDIA L40S": {"COMMUNITY": 0.79, "SECURE": 1.09},
    "NVIDIA A100 80GB PCIe": {"COMMUNITY": 1.19, "SECURE": 1.64},
    "NVIDIA GeForce RTX 5090": {"COMMUNITY": 0.99, "SECURE": 1.39},
    "NVIDIA L4": {"COMMUNITY": 0.32, "SECURE": 0.44},
}

_AVAILABILITY_CACHE: dict[str, Any] = {"ts": 0.0, "items": []}
_AVAILABILITY_TTL_S = 30.0
_UNAVAILABLE_PHRASES = (
    "no longer any instances available",
    "no instances available",
    "out of stock",
    "not available",
    "insufficient",
    "no supply",
)

_GRAPHQL_GPU_STOCK_QUERY = """
query GpuTypes {
  gpuTypes {
    id
    displayName
    memoryInGb
    secureCloud
    communityCloud
    communityPrice
    securePrice
    commStock: lowestPrice(input: {gpuCount: 1, secureCloud: false}) {
      uninterruptablePrice
      stockStatus
    }
    secStock: lowestPrice(input: {gpuCount: 1, secureCloud: true}) {
      uninterruptablePrice
      stockStatus
    }
  }
}
"""


def estimate_hourly_rate(gpu_id: str, cloud: str) -> float:
    tier = cloud.upper()
    rates = GPU_HOURLY_RATES.get(gpu_id)
    if not rates:
        return 0.50 if tier == "COMMUNITY" else 0.99
    return rates.get(tier, rates.get("COMMUNITY", 0.50))


def extract_pod_hourly_rate(pod: dict[str, Any] | None) -> float | None:
    """Extract RunPod's actual billed hourly rate from a REST v2 pod payload."""
    if not isinstance(pod, dict):
        return None
    for key in ("cost", "costPerHr", "cost_per_hr"):
        val = pod.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        if num > 0:
            return round(num, 4)
    return None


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


def is_gpu_unavailable_error(exc: RunPodError) -> bool:
    if exc.status_code not in (400, 404, 503):
        return False
    low = (exc.message or "").lower()
    return any(p in low for p in _UNAVAILABLE_PHRASES)


def _static_gpu_fallback(min_vram_gb: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    vram_map = {
        "NVIDIA RTX A5000": 24,
        "NVIDIA GeForce RTX 4090": 24,
        "NVIDIA A40": 48,
        "NVIDIA RTX A6000": 48,
        "NVIDIA RTX PRO 4000 Blackwell": 24,
        "NVIDIA RTX PRO 4500 Blackwell": 32,
        "NVIDIA RTX PRO 4500 Blackwell Server Edition": 32,
        "NVIDIA L40S": 48,
        "NVIDIA A100 80GB PCIe": 80,
        "NVIDIA GeForce RTX 5090": 32,
        "NVIDIA L4": 24,
    }
    for gpu_id, rates in GPU_HOURLY_RATES.items():
        vram = vram_map.get(gpu_id, 24)
        if vram < min_vram_gb:
            continue
        for cloud, price in rates.items():
            items.append(
                {
                    "gpu_id": gpu_id,
                    "display_name": gpu_id,
                    "memory_gb": vram,
                    "cloud": cloud,
                    "price_per_hr": float(price),
                    "stock_status": "Unknown",
                    "is_mig": False,
                }
            )
    items.sort(key=lambda x: x["price_per_hr"])
    return items


def fetch_available_gpus(
    *,
    min_vram_gb: int = 24,
    nvidia_only: bool = True,
    refresh: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Fetch live per-cloud GPU stock via RunPod's public GraphQL endpoint (no extra key scope needed)."""
    now = time.monotonic()
    raw_items: list[dict[str, Any]]
    if not refresh and transport is None and _AVAILABILITY_CACHE["items"] and (now - _AVAILABILITY_CACHE["ts"]) < _AVAILABILITY_TTL_S:
        raw_items = list(_AVAILABILITY_CACHE["items"])
    else:
        raw_items = []
        try:
            with httpx.Client(timeout=8.0, transport=transport) as client:
                resp = client.post(
                    "https://api.runpod.io/graphql",
                    json={"query": _GRAPHQL_GPU_STOCK_QUERY},
                )
            if resp.status_code == 200:
                gpu_types = ((resp.json().get("data") or {}).get("gpuTypes")) or []
                for g in gpu_types:
                    if not isinstance(g, dict):
                        continue
                    gid = str(g.get("id") or "").strip()
                    if not gid:
                        continue
                    mem = int(g.get("memoryInGb") or 0)
                    disp = str(g.get("displayName") or gid)
                    is_mig = "mig " in gid.lower() or "mig " in disp.lower()
                    for cloud_key, stock_key, price_key in (
                        ("COMMUNITY", "commStock", "communityPrice"),
                        ("SECURE", "secStock", "securePrice"),
                    ):
                        stock_obj = g.get(stock_key) or {}
                        stock_status = stock_obj.get("stockStatus")
                        if not stock_status:
                            continue
                        price = stock_obj.get("uninterruptablePrice")
                        if price is None:
                            price = g.get(price_key)
                        if price is None or float(price) <= 0:
                            continue
                        raw_items.append(
                            {
                                "gpu_id": gid,
                                "display_name": disp,
                                "memory_gb": mem,
                                "cloud": cloud_key,
                                "price_per_hr": round(float(price), 3),
                                "stock_status": str(stock_status),
                                "is_mig": is_mig,
                            }
                        )
                if transport is None and raw_items:
                    _AVAILABILITY_CACHE["ts"] = now
                    _AVAILABILITY_CACHE["items"] = list(raw_items)
        except Exception:
            raw_items = []

    if not raw_items:
        return _static_gpu_fallback(min_vram_gb)

    filtered = [
        it
        for it in raw_items
        if it["memory_gb"] >= min_vram_gb
        and (not nvidia_only or "nvidia" in it["gpu_id"].lower())
    ]
    filtered.sort(key=lambda x: (x["price_per_hr"], x["gpu_id"], x["cloud"]))
    return filtered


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
        entrypoint: list[str] | None = None,
        cmd: list[str] | None = None,
        network_volume_id: str | None = None,
        network_volume_mount_path: str = "/workspace",
        datacenter_ids: list[str] | None = None,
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
        if entrypoint is not None:
            payload["entrypoint"] = entrypoint
        if cmd is not None:
            payload["cmd"] = cmd
        if network_volume_id and network_volume_id.strip():
            payload["mounts"] = {
                "network": [
                    {
                        "volumeId": network_volume_id.strip(),
                        "path": (network_volume_mount_path or "/workspace").strip(),
                    }
                ]
            }
        if datacenter_ids:
            clean_dcs = [d.strip() for d in datacenter_ids if d and d.strip()]
            if clean_dcs:
                payload["dataCenterIds"] = clean_dcs
        return self._request("POST", "/pods", json_body=payload)

    def get_pod(self, pod_id: str) -> dict[str, Any]:
        return self._request("GET", f"/pods/{pod_id}")

    def list_pods(self) -> Any:
        return self._request("GET", "/pods")

    def stop_pod(self, pod_id: str) -> Any:
        return self._request("POST", f"/pods/{pod_id}/stop")

    def terminate_pod(self, pod_id: str) -> Any:
        return self._request("DELETE", f"/pods/{pod_id}")
