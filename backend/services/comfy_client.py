"""Minimal ComfyUI API client for FLUX.2 Klein 9B multi-reference workflows."""

from __future__ import annotations

import random
import time
from typing import Any

import httpx


def _pick_first(options: list[str], needles: tuple[str, ...]) -> str | None:
    for needle in needles:
        for opt in options:
            if needle in opt.lower():
                return opt
    return options[0] if options else None


def _extract_combo_options(data: dict[str, Any], node_name: str, field_name: str) -> list[str]:
    node = data.get(node_name)
    if not isinstance(node, dict):
        return []
    req = (node.get("input") or {}).get("required") or {}
    field = req.get(field_name)
    if isinstance(field, list) and field and isinstance(field[0], list):
        return [str(x) for x in field[0]]
    return []


class ComfyClient:
    """Thin wrapper over ComfyUI HTTP API with pluggable httpx transport."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout = timeout

    def detect_flux2_models(self) -> dict[str, str]:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            r_unet = http.get(f"{self.base_url}/object_info/UNETLoader")
            r_clip = http.get(f"{self.base_url}/object_info/CLIPLoader")
            r_vae = http.get(f"{self.base_url}/object_info/VAELoader")

        r_unet.raise_for_status()
        r_clip.raise_for_status()
        r_vae.raise_for_status()

        unets = _extract_combo_options(r_unet.json(), "UNETLoader", "unet_name")
        clips = _extract_combo_options(r_clip.json(), "CLIPLoader", "clip_name")
        vaes = [v for v in _extract_combo_options(r_vae.json(), "VAELoader", "vae_name") if v != "pixel_space"]

        unet_name = _pick_first(unets, ("klein", "flux2", "flux-2"))
        clip_name = _pick_first(clips, ("qwen_3_8b", "qwen3_8b", "qwen_3_4b", "qwen3_4b"))
        vae_name = _pick_first(vaes, ("flux2", "ae.safetensors"))

        if not unet_name:
            raise RuntimeError("Không tìm thấy diffusion model nào trên ComfyUI Pod.")
        if not clip_name:
            raise RuntimeError("Không tìm thấy text encoder (qwen_3_8b/qwen_3_4b) trên ComfyUI Pod.")
        if not vae_name:
            raise RuntimeError("Không tìm thấy VAE (flux2-vae) trên ComfyUI Pod.")

        return {
            "unet_name": unet_name,
            "clip_name": clip_name,
            "vae_name": vae_name,
        }

    def detect_moss_models(self) -> dict[str, Any]:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            r_unet = http.get(f"{self.base_url}/object_info/UNETLoader")
            r_clip = http.get(f"{self.base_url}/object_info/CLIPLoader")
            r_vae = http.get(f"{self.base_url}/object_info/VAELoader")
            r_lora = http.get(f"{self.base_url}/object_info/LoraLoaderModelOnly")
            supports_lora_bypass = False
            supports_slg = False
            try:
                r_byp = http.get(f"{self.base_url}/object_info/LoraLoaderBypassModelOnly")
                supports_lora_bypass = (
                    r_byp.status_code == 200
                    and "LoraLoaderBypassModelOnly" in (r_byp.json() or {})
                )
            except Exception:
                pass
            try:
                r_slg = http.get(f"{self.base_url}/object_info/SkipLayerGuidanceDiTSimple")
                supports_slg = (
                    r_slg.status_code == 200
                    and "SkipLayerGuidanceDiTSimple" in (r_slg.json() or {})
                )
            except Exception:
                pass

        r_unet.raise_for_status()
        r_clip.raise_for_status()
        r_vae.raise_for_status()

        unets = _extract_combo_options(r_unet.json(), "UNETLoader", "unet_name")
        clips = _extract_combo_options(r_clip.json(), "CLIPLoader", "clip_name")
        vaes = [v for v in _extract_combo_options(r_vae.json(), "VAELoader", "vae_name") if v != "pixel_space"]
        available_loras = (
            _extract_combo_options(r_lora.json(), "LoraLoaderModelOnly", "lora_name")
            if r_lora.status_code == 200
            else []
        )

        unet_name = _pick_first(unets, ("snofs", "moss"))
        clip_name = _pick_first(clips, ("qwen3.5", "qwen_3.5", "qwen"))
        vae_name = _pick_first(vaes, ("flux2", "ae.safetensors"))

        if not unet_name:
            raise RuntimeError("Không tìm thấy model MOSS/SNOFS trên ComfyUI Pod.")
        if not clip_name:
            raise RuntimeError("Không tìm thấy text encoder Qwen3.5 trên ComfyUI Pod.")
        if not vae_name:
            raise RuntimeError("Không tìm thấy VAE (flux2-vae) trên ComfyUI Pod.")

        return {
            "unet_name": unet_name,
            "clip_name": clip_name,
            "vae_name": vae_name,
            "available_loras": available_loras,
            "supports_lora_bypass": supports_lora_bypass,
            "supports_slg": supports_slg,
        }

    def upload_image(
        self,
        filename: str,
        content_bytes: bytes,
        content_type: str = "image/png",
    ) -> str:
        with httpx.Client(timeout=60.0, transport=self._transport) as http:
            resp = http.post(
                f"{self.base_url}/upload/image",
                files={"image": (filename, content_bytes, content_type)},
                data={"overwrite": "true", "type": "input"},
            )
        resp.raise_for_status()
        data = resp.json()
        name = str(data.get("name") or filename)
        subfolder = str(data.get("subfolder") or "").strip("/")
        return f"{subfolder}/{name}" if subfolder else name

    def queue_and_fetch_image(
        self,
        workflow: dict[str, Any],
        *,
        timeout_s: float = 180.0,
        poll_interval_s: float = 1.0,
    ) -> bytes:
        with httpx.Client(timeout=self._timeout, transport=self._transport) as http:
            r_post = http.post(f"{self.base_url}/prompt", json={"prompt": workflow})
            if r_post.status_code >= 400:
                raise RuntimeError(f"ComfyUI /prompt lỗi ({r_post.status_code}): {r_post.text[:300]}")
            prompt_id = str(r_post.json().get("prompt_id") or "")
            if not prompt_id:
                raise RuntimeError("ComfyUI không trả về prompt_id.")

            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                r_hist = http.get(f"{self.base_url}/history/{prompt_id}")
                if r_hist.status_code == 200:
                    entry = (r_hist.json() or {}).get(prompt_id)
                    if isinstance(entry, dict):
                        status = entry.get("status") or {}
                        if status.get("status_str") == "error":
                            msgs = status.get("messages") or []
                            raise RuntimeError(f"ComfyUI lỗi chạy workflow: {str(msgs)[:300]}")
                        outputs = entry.get("outputs") or {}
                        for node_out in outputs.values():
                            images = (node_out or {}).get("images") or []
                            if images:
                                img = images[0]
                                params = {
                                    "filename": img["filename"],
                                    "subfolder": img.get("subfolder") or "",
                                    "type": img.get("type") or "output",
                                }
                                r_img = http.get(f"{self.base_url}/view", params=params, timeout=60.0)
                                r_img.raise_for_status()
                                return r_img.content
                time.sleep(poll_interval_s)

        raise TimeoutError(f"Quá thời gian chờ ComfyUI render ({int(timeout_s)}s).")


def build_flux2_multiref_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    ref_filenames: list[str],
    prompt: str,
    negative_prompt: str = "",
    width: int = 896,
    height: int = 1152,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build ComfyUI API graph for FLUX.2 Klein 9B with chained ReferenceLatent nodes."""
    if not ref_filenames:
        raise ValueError("Cần ít nhất 1 ảnh Anchor để dựng workflow multi-reference.")
    use_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)

    wf: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "flux2"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": prompt},
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {"clip": ["2", 0], "text": negative_prompt},
        },
    }

    pos_ref: list[Any] = ["4", 0]
    neg_ref: list[Any] = ["5", 0]
    next_id = 10

    for ref_name in ref_filenames[:4]:
        load_id = str(next_id)
        enc_id = str(next_id + 1)
        pos_id = str(next_id + 2)
        neg_id = str(next_id + 3)
        next_id += 4

        wf[load_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": ref_name},
        }
        wf[enc_id] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": [load_id, 0], "vae": ["3", 0]},
        }
        wf[pos_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": pos_ref, "latent": [enc_id, 0]},
        }
        wf[neg_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": neg_ref, "latent": [enc_id, 0]},
        }
        pos_ref = [pos_id, 0]
        neg_ref = [neg_id, 0]

    wf["50"] = {
        "class_type": "EmptyFlux2LatentImage",
        "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
    }
    wf["51"] = {
        "class_type": "Flux2Scheduler",
        "inputs": {"steps": int(steps), "width": int(width), "height": int(height)},
    }
    wf["52"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "euler"},
    }
    wf["53"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": use_seed},
    }
    wf["54"] = {
        "class_type": "CFGGuider",
        "inputs": {
            "model": ["1", 0],
            "positive": pos_ref,
            "negative": neg_ref,
            "cfg": float(cfg),
        },
    }
    wf["55"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["53", 0],
            "guider": ["54", 0],
            "sampler": ["52", 0],
            "sigmas": ["51", 0],
            "latent_image": ["50", 0],
        },
    }
    wf["56"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["55", 0], "vae": ["3", 0]},
    }
    wf["57"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["56", 0], "filename_prefix": "studio_ds"},
    }
    return wf


def build_moss_t2i_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    prompt: str,
    negative_prompt: str = "",
    loras: list[dict[str, Any]] | None = None,
    width: int = 896,
    height: int = 1152,
    steps: int = 25,
    cfg: float = 2.5,
    seed: int | None = None,
    use_lora_bypass: bool = False,
    use_slg: bool = False,
    sampler_name: str = "er_sde",
) -> dict[str, Any]:
    """Build ComfyUI API graph for MOSS-Image T2I (matching Comfy-Org template)."""
    use_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    wf: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": unet_name, "weight_dtype": "default"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "moss_image", "device": "default"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": vae_name},
        },
    }

    model_ref: list[Any] = ["1", 0]
    next_id = 10
    lora_node_type = "LoraLoaderBypassModelOnly" if use_lora_bypass else "LoraLoaderModelOnly"
    for item in loras or []:
        fname = str(item.get("filename") or "").strip()
        strength = float(item.get("strength", 0.9))
        if not fname or strength == 0.0:
            continue
        lid = str(next_id)
        next_id += 1
        wf[lid] = {
            "class_type": lora_node_type,
            "inputs": {
                "model": model_ref,
                "lora_name": fname,
                "strength_model": strength,
            },
        }
        model_ref = [lid, 0]

    if use_slg:
        wf["19"] = {
            "class_type": "SkipLayerGuidanceDiTSimple",
            "inputs": {
                "model": model_ref,
                "double_layers": "",
                "single_layers": "22",
                "start_percent": 0.0,
                "end_percent": 0.5,
            },
        }
        model_ref = ["19", 0]

    wf["4"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["2", 0], "text": prompt},
    }
    wf["5"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"clip": ["2", 0], "text": negative_prompt},
    }
    wf["6"] = {
        "class_type": "EmptyFlux2LatentImage",
        "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
    }
    wf["7"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "positive": ["4", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
            "seed": use_seed,
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": sampler_name,
            "scheduler": "simple",
            "denoise": 1.0,
        },
    }
    wf["8"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
    }
    wf["9"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["8", 0], "filename_prefix": "studio_gen"},
    }
    return wf


def build_moss_hires_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    source_filename: str,
    prompt: str,
    negative_prompt: str = "",
    loras: list[dict[str, Any]] | None = None,
    width: int = 1344,
    height: int = 1728,
    steps: int = 30,
    cfg: float = 4.0,
    denoise: float = 0.30,
    seed: int | None = None,
    use_lora_bypass: bool = False,
    use_slg: bool = False,
    sampler_name: str = "res_multistep",
) -> dict[str, Any]:
    """Build MOSS-Image Hires Fix (img2img) graph preserving original LoRAs & strengths."""
    wf = build_moss_t2i_workflow(
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        prompt=prompt,
        negative_prompt=negative_prompt,
        loras=loras,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        use_lora_bypass=use_lora_bypass,
        use_slg=use_slg,
        sampler_name=sampler_name,
    )
    wf.pop("6", None)
    wf["20"] = {
        "class_type": "LoadImage",
        "inputs": {"image": source_filename},
    }
    wf["21"] = {
        "class_type": "ImageScale",
        "inputs": {
            "image": ["20", 0],
            "upscale_method": "lanczos",
            "width": int(width),
            "height": int(height),
            "crop": "disabled",
        },
    }
    wf["22"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["21", 0], "vae": ["3", 0]},
    }
    wf["7"]["inputs"]["latent_image"] = ["22", 0]
    wf["7"]["inputs"]["denoise"] = float(denoise)
    wf["9"]["inputs"]["filename_prefix"] = "studio_hires"
    return wf


def build_flux2_edit_workflow(
    *,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    source_filename: str,
    prompt: str,
    mask_filename: str | None = None,
    negative_prompt: str = "",
    width: int = 896,
    height: int = 1152,
    steps: int = 8,
    cfg: float = 1.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build FLUX.2 Klein 9B image-edit workflow with optional feathered alpha mask composite."""
    wf = build_flux2_multiref_workflow(
        unet_name=unet_name,
        clip_name=clip_name,
        vae_name=vae_name,
        ref_filenames=[source_filename],
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
    )
    wf["57"]["inputs"]["filename_prefix"] = "studio_edit"
    if mask_filename:
        wf["60"] = {
            "class_type": "LoadImageMask",
            "inputs": {"image": mask_filename, "channel": "alpha"},
        }
        wf["61"] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": ["10", 0],
                "source": ["56", 0],
                "mask": ["60", 0],
                "x": 0,
                "y": 0,
                "resize_source": True,
            },
        }
        wf["57"]["inputs"]["images"] = ["61", 0]
    return wf
