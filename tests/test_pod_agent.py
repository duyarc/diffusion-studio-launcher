"""Unit tests for pod/agent.py security, sync, SHA-256 verification, and ComfyUI refresh."""

from __future__ import annotations

import hashlib
import importlib.util
import time
from pathlib import Path

from fastapi.testclient import TestClient


def _load_pod_agent():
    agent_path = Path(__file__).resolve().parent.parent / "pod" / "agent.py"
    spec = importlib.util.spec_from_file_location("pod_agent_mod", agent_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["pod_agent_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_auth_and_path_traversal(tmp_path: Path, monkeypatch) -> None:
    agent = _load_pod_agent()
    monkeypatch.setattr(agent, "COMFY_MODELS_DIR", tmp_path)
    monkeypatch.setenv("POD_AGENT_TOKEN", "super-secret")
    client = TestClient(agent.app)

    # /ping stays open
    assert client.get("/ping").status_code == 200
    # Other routes require Bearer token
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"Authorization": "Bearer wrong"}).status_code == 401

    headers = {"Authorization": "Bearer super-secret"}
    assert client.get("/models", headers=headers).status_code == 200

    # Reject disallowed folders & traversal filenames
    r1 = client.post(
        "/sync",
        headers=headers,
        json={"items": [{"source": "direct_url", "target_folder": "../etc", "filename": "x.safetensors", "url": "https://example.com/x"}]},
    )
    assert r1.status_code == 400

    r2 = client.post(
        "/sync",
        headers=headers,
        json={"items": [{"source": "direct_url", "target_folder": "loras", "filename": "../../evil.safetensors", "url": "https://example.com/x"}]},
    )
    assert r2.status_code == 400


def test_sync_job_hash_verify_mirror_and_refresh(tmp_path: Path, monkeypatch) -> None:
    agent = _load_pod_agent()
    monkeypatch.setattr(agent, "COMFY_MODELS_DIR", tmp_path)
    monkeypatch.setenv("POD_AGENT_TOKEN", "tok-1")

    payload_bytes = b"fake-safetensors-weights-data"
    expected_sha = hashlib.sha256(payload_bytes).hexdigest().upper()

    refreshed_calls: list[bool] = []
    mirrored_calls: list[tuple[str, str]] = []

    def fake_download(item, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload_bytes)

    def fake_upload(file_path: Path, path_in_repo: str) -> str:
        mirrored_calls.append((file_path.name, path_in_repo))
        return path_in_repo

    def fake_refresh() -> bool:
        refreshed_calls.append(True)
        return True

    monkeypatch.setattr(agent, "_download_from_hf", fake_download)
    monkeypatch.setattr(agent, "_upload_to_hf_private", fake_upload)
    monkeypatch.setattr(agent, "_refresh_comfyui", fake_refresh)

    client = TestClient(agent.app)
    headers = {"Authorization": "Bearer tok-1"}
    resp = client.post(
        "/sync",
        headers=headers,
        json={
            "refresh_comfy": True,
            "items": [
                {
                    "source": "hf_public",
                    "target_folder": "loras",
                    "filename": "test_style.safetensors",
                    "repo_id": "example/repo",
                    "repo_filename": "test_style.safetensors",
                    "expected_sha256": expected_sha,
                    "mirror_to_hf_private": True,
                }
            ],
        },
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # Wait briefly for background thread
    job = None
    for _ in range(40):
        job = client.get(f"/jobs/{job_id}", headers=headers).json()
        if job["status"] != "running":
            break
        time.sleep(0.05)

    assert job is not None
    assert job["status"] == "done"
    assert job["comfy_refreshed"] is True
    assert job["items"][0]["status"] == "done"
    assert job["items"][0]["mirrored_hf_path"] == "loras/test_style.safetensors"
    assert refreshed_calls == [True]
    assert mirrored_calls == [("test_style.safetensors", "loras/test_style.safetensors")]

    models = client.get("/models", headers=headers).json()["models"]
    assert models == [
        {"folder": "loras", "filename": "test_style.safetensors", "size_bytes": len(payload_bytes)}
    ]


def test_civitai_uses_token_query_param_and_filters_placeholders(tmp_path: Path, monkeypatch) -> None:
    agent = _load_pod_agent()
    monkeypatch.setattr(agent, "COMFY_MODELS_DIR", tmp_path)
    monkeypatch.setenv("POD_AGENT_TOKEN", "tok-2")

    item = agent.SyncItem(
        source="civitai",
        target_folder="diffusion_models",
        filename="model_int8.safetensors",
        civitai_version_id=3517531,
        download_url="https://civitai.com/api/download/models/3517531?type=Model&format=SafeTensor",
    )
    url = agent._build_civitai_download_url(item, "my_civ_secret")
    assert "token=my_civ_secret" in url
    assert "type=Model" in url
    assert agent._redact_secrets(f"failed url={url}") == "failed url=https://civitai.com/api/download/models/3517531?type=Model&format=SafeTensor&token=***"

    # Placeholder files (0 bytes or put_*) are hidden from /models
    loras_dir = tmp_path / "loras"
    loras_dir.mkdir(parents=True, exist_ok=True)
    (loras_dir / "put_loras_here").write_bytes(b"")
    (loras_dir / "real.safetensors").write_bytes(b"abc")

    client = TestClient(agent.app)
    models = client.get("/models", headers={"Authorization": "Bearer tok-2"}).json()["models"]
    assert models == [{"folder": "loras", "filename": "real.safetensors", "size_bytes": 3}]
    assert agent.resolve_safe_target("upscale_models", "2x.safetensors").name == "2x.safetensors"
