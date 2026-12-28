"""Unit tests for RunPod REST API v2 client."""

from __future__ import annotations

import json

import httpx
import pytest

from backend.services.runpod_client import (
    RunPodClient,
    RunPodError,
    build_proxy_urls,
    estimate_hourly_rate,
    fetch_available_gpus,
    is_gpu_unavailable_error,
)


def test_create_pod_uses_strict_v2_schema() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"id": "pod123abc", "desiredStatus": "RUNNING"})

    client = RunPodClient(
        api_key="rp_test_secret",
        base_url="https://api.runpod.io/v2",
        transport=httpx.MockTransport(handler),
    )
    res = client.create_pod(
        name="studio-moss",
        image="ghcr.io/user/diffusion-studio-pod:latest",
        gpu_id="NVIDIA GeForce RTX 4090",
        cloud="community",
        disk_gb=45,
        stop_at="2026-12-27T17:00:00Z",
        env={"POD_AGENT_TOKEN": "tok", "HF_XET_HIGH_PERFORMANCE": "1"},
    )

    assert res["id"] == "pod123abc"
    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.runpod.io/v2/pods"
    assert captured["auth"] == "Bearer rp_test_secret"

    body = captured["body"]
    assert body["image"] == "ghcr.io/user/diffusion-studio-pod:latest"
    assert body["cloud"] == "COMMUNITY"
    assert body["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1}
    assert body["disk"] == 45
    assert body["stopAt"] == "2026-12-27T17:00:00Z"
    assert body["ports"] == ["8188/http", "8189/http"]
    assert body["env"]["POD_AGENT_TOKEN"] == "tok"
    # Ensure deprecated v1 keys are never sent
    assert "imageName" not in body
    assert "containerDiskInGb" not in body
    assert "cloudType" not in body
    assert "gpuTypeIds" not in body


def test_lifecycle_endpoints_and_error_handling() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "DELETE":
            return httpx.Response(204)
        if request.url.path.endswith("/bad"):
            return httpx.Response(422, text="Invalid payload")
        return httpx.Response(200, json={"id": "p1", "status": "RUNNING"})

    client = RunPodClient(api_key="rp_key", transport=httpx.MockTransport(handler))
    client.get_pod("p1")
    client.stop_pod("p1")
    client.terminate_pod("p1")

    assert calls == [
        ("GET", "/v2/pods/p1"),
        ("POST", "/v2/pods/p1/stop"),
        ("DELETE", "/v2/pods/p1"),
    ]

    with pytest.raises(RunPodError) as exc_info:
        client.get_pod("bad")
    assert exc_info.value.status_code == 422


def test_proxy_urls_and_rates() -> None:
    comfy, agent = build_proxy_urls("abc999")
    assert comfy == "https://abc999-8188.proxy.runpod.net"
    assert agent == "https://abc999-8189.proxy.runpod.net"
    assert estimate_hourly_rate("NVIDIA GeForce RTX 4090", "COMMUNITY") == 0.34
    assert estimate_hourly_rate("NVIDIA GeForce RTX 4090", "SECURE") == 0.89


def test_fetch_available_gpus_and_unavailable_detection() -> None:
    assert is_gpu_unavailable_error(
        RunPodError(400, "There are no longer any instances available with the requested specifications.")
    )
    assert not is_gpu_unavailable_error(RunPodError(401, "Unauthorized"))

    gql_payload = {
        "data": {
            "gpuTypes": [
                {
                    "id": "NVIDIA A40",
                    "displayName": "A40",
                    "memoryInGb": 48,
                    "communityPrice": 0.35,
                    "securePrice": 0.59,
                    "commStock": {"uninterruptablePrice": None, "stockStatus": None},
                    "secStock": {"uninterruptablePrice": 0.59, "stockStatus": "Low"},
                },
                {
                    "id": "NVIDIA RTX A5000",
                    "displayName": "RTX A5000",
                    "memoryInGb": 24,
                    "communityPrice": 0.16,
                    "securePrice": 0.27,
                    "commStock": {"uninterruptablePrice": None, "stockStatus": None},
                    "secStock": {"uninterruptablePrice": 0.27, "stockStatus": "High"},
                },
                {
                    "id": "NVIDIA RTX 6000 MIG 1g.24gb",
                    "displayName": "MIG 24gb",
                    "memoryInGb": 24,
                    "communityPrice": None,
                    "securePrice": 0.69,
                    "commStock": {"uninterruptablePrice": None, "stockStatus": None},
                    "secStock": {"uninterruptablePrice": 0.69, "stockStatus": "Low"},
                },
            ]
        }
    }
    res = fetch_available_gpus(
        min_vram_gb=24,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=gql_payload)),
    )
    assert [g["gpu_id"] for g in res] == [
        "NVIDIA RTX A5000",
        "NVIDIA A40",
        "NVIDIA RTX 6000 MIG 1g.24gb",
    ]
    assert res[0]["price_per_hr"] == 0.27
    assert res[0]["cloud"] == "SECURE"
    assert res[0]["is_mig"] is False
    assert res[2]["is_mig"] is True


def test_create_pod_with_network_volume_and_datacenter() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"id": "vol-pod-1", "status": "RUNNING"})

    client = RunPodClient(api_key="rp_key", transport=httpx.MockTransport(handler))
    client.create_pod(
        name="vol-test",
        image="runpod/comfyui:latest",
        gpu_id="NVIDIA RTX A5000",
        cloud="SECURE",
        disk_gb=45,
        stop_at="2026-12-28T12:00:00Z",
        env={"POD_AGENT_TOKEN": "tok"},
        network_volume_id="agv6w2qcg7",
        network_volume_mount_path="/workspace",
        datacenter_ids=["EU-RO-1"],
    )
    body = captured["body"]
    assert body["mounts"] == {"network": [{"volumeId": "agv6w2qcg7", "path": "/workspace"}]}
    assert body["dataCenterIds"] == ["EU-RO-1"]
