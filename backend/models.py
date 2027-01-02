"""Pydantic schemas for Diffusion Studio Launcher."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelFileSpec(BaseModel):
    source: Literal["hf_public", "hf_private", "civitai", "direct_url"]
    target_folder: str
    filename: str
    repo_id: str | None = None
    repo_filename: str | None = None
    civitai_version_id: int | None = None
    download_url: str | None = None
    url: str | None = None
    expected_sha256: str | None = None
    size_label: str | None = None
    mirror_to_hf_private: bool = False
    mirror_path_in_repo: str | None = None
    mirrored_hf_path: str | None = None


class PresetCreateRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9\-_]*$")
    name: str = Field(min_length=1, max_length=120)
    base_model: str = Field(min_length=1, max_length=64)
    description: str = ""
    recommended_gpu: str = "NVIDIA GeForce RTX 4090"
    estimated_vram_gb: int = Field(default=24, ge=4, le=192)
    files: list[ModelFileSpec] = Field(min_length=1)
    auto_attach_shared_deps: bool = False


class PresetOut(BaseModel):
    id: str
    name: str
    base_model: str
    description: str
    recommended_gpu: str
    estimated_vram_gb: int
    files: list[ModelFileSpec]
    is_builtin: bool
    created_at: str


class SavedLoraCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=140)
    base_model: str = Field(min_length=1, max_length=64)
    source: Literal["civitai", "hf_public", "hf_private", "direct_url"] = "civitai"
    civitai_model_id: int | None = None
    civitai_version_id: int | None = None
    hf_repo_id: str | None = None
    hf_filename: str | None = None
    filename: str = Field(min_length=1, max_length=200)
    sha256: str | None = None
    size_bytes: int | None = None
    preview_url: str | None = None
    trigger_words: list[str] = Field(default_factory=list)
    mirrored_hf_path: str | None = None


class SavedLoraOut(BaseModel):
    id: int
    name: str
    base_model: str
    source: str
    civitai_model_id: int | None = None
    civitai_version_id: int | None = None
    hf_repo_id: str | None = None
    hf_filename: str | None = None
    filename: str
    sha256: str | None = None
    size_bytes: int | None = None
    preview_url: str | None = None
    trigger_words: list[str] = Field(default_factory=list)
    mirrored_hf_path: str | None = None
    created_at: str


class CivitaiResolveRequest(BaseModel):
    url_or_id: str = Field(min_length=1)


class CivitaiFileInfo(BaseModel):
    filename: str
    size_bytes: int | None = None
    sha256: str | None = None
    download_url: str | None = None
    format: str | None = None


class CivitaiVersionInfo(BaseModel):
    version_id: int
    name: str
    base_model: str
    trained_words: list[str] = Field(default_factory=list)
    preview_url: str | None = None
    files: list[CivitaiFileInfo] = Field(default_factory=list)


class CivitaiResolveResponse(BaseModel):
    model_id: int
    name: str
    type: str
    creator: str | None = None
    preview_url: str | None = None
    versions: list[CivitaiVersionInfo] = Field(default_factory=list)


class PodLaunchRequest(BaseModel):
    preset_id: str
    lora_ids: list[int] = Field(default_factory=list)
    gpu_id: str | None = None
    cloud: Literal["COMMUNITY", "SECURE"] | None = None
    disk_gb: int | None = Field(default=None, ge=20, le=250)
    auto_stop_minutes: int | None = Field(default=None, ge=5, le=240)
    idle_terminate_minutes: int | None = Field(default=None, ge=0, le=120)
    mirror_to_hf_private: bool = False
    image_override: str | None = None
    name: str | None = None
    auto_fallback: bool = True
    max_fallback_price_usd: float = Field(default=0.75, ge=0.1, le=10.0)
    include_krita_common: bool = True
    template_id: str | None = None
    include_krita_nodes: bool | None = None
    network_volume_id: str | None = None
    network_volume_mount_path: str = "/workspace"
    datacenter_id: str | None = None


class PodTemplateUpsertRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9\-_]*$")
    name: str = Field(min_length=1, max_length=120)
    role: Literal["dataset", "train", "studio", "krita"] = "studio"
    preset_id: str
    lora_ids: list[int] = Field(default_factory=list)
    gpu_id: str = "NVIDIA RTX A5000"
    cloud: Literal["COMMUNITY", "SECURE"] = "SECURE"
    disk_gb: int = Field(default=45, ge=20, le=250)
    auto_stop_minutes: int = Field(default=30, ge=5, le=240)
    idle_terminate_minutes: int = Field(default=15, ge=0, le=120)
    auto_fallback: bool = True
    max_fallback_price_usd: float = Field(default=0.75, ge=0.1, le=10.0)
    mirror_to_hf_private: bool = True
    include_krita: bool = False
    image_override: str | None = None
    network_volume_id: str | None = None
    network_volume_mount_path: str = "/workspace"
    datacenter_id: str | None = None


class PodTemplateOut(BaseModel):
    id: str
    name: str
    role: Literal["dataset", "train", "studio", "krita"]
    preset_id: str
    preset_name: str | None = None
    lora_ids: list[int] = Field(default_factory=list)
    gpu_id: str
    cloud: Literal["COMMUNITY", "SECURE"]
    disk_gb: int
    auto_stop_minutes: int
    idle_terminate_minutes: int
    auto_fallback: bool
    max_fallback_price_usd: float
    mirror_to_hf_private: bool
    include_krita: bool
    image_override: str | None = None
    network_volume_id: str | None = None
    network_volume_mount_path: str = "/workspace"
    datacenter_id: str | None = None
    storage_mode: Literal["hf_cache", "network_volume"] = "hf_cache"
    estimated_cold_start_s: int = 50
    is_builtin: bool
    created_at: str


class PodSessionOut(BaseModel):
    pod_id: str
    name: str
    gpu_id: str
    cloud: str
    hourly_rate_usd: float
    preset_id: str
    preset_name: str
    comfy_url: str
    agent_url: str
    status: str
    disk_gb: int
    auto_stop_at: str
    idle_terminate_minutes: int
    bootstrap_job_id: str | None = None
    created_at: str
    terminated_at: str | None = None
    estimated_cost_usd: float
    last_activity_at: str
    fallback_used: bool = False
    requested_gpu_id: str | None = None
    requested_cloud: str | None = None
    fallback_message: str | None = None
    reused: bool = False


class PodLiveStatusResponse(BaseModel):
    session: PodSessionOut
    stage: Literal["provisioning", "syncing_models", "starting_comfy", "ready", "stopped", "terminated", "error"]
    runpod_status: str | None = None
    agent_reachable: bool = False
    comfy_ready: bool = False
    comfy_queue_running: int = 0
    comfy_queue_pending: int = 0
    active_jobs: int = 0
    disk_free_gb: float | None = None
    idle_seconds: float | None = None
    gpu_info: str | None = None
    elapsed_seconds: float = 0.0
    restart_count: int = 0
    jobs: list[dict[str, Any]] = Field(default_factory=list)
    models: list[dict[str, Any]] = Field(default_factory=list)
    pod_mode: str = "comfy"
    training_status: str | None = None
    error: str | None = None


class HotLoadLoraRequest(BaseModel):
    saved_lora_id: int | None = None
    civitai_url_or_id: str | None = None
    civitai_version_id: int | None = None
    hf_repo_id: str | None = None
    hf_filename: str | None = None
    filename: str | None = None
    mirror_to_hf_private: bool = False


class HealthResponse(BaseModel):
    ok: bool = True
    runpod_configured: bool
    civitai_configured: bool
    hf_token_configured: bool
    hf_private_repo: str | None = None
    default_image: str
    default_gpu: str
    default_cloud: str
    default_disk_gb: int
    auto_stop_minutes: int
    idle_terminate_minutes: int
    active_pods_count: int


class DatasetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    trigger_word: str = Field(min_length=1, max_length=48)
    subject_class: str = Field(default="", max_length=64)
    id: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9\-_]{1,63}$")


class DatasetPatchRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    trigger_word: str | None = Field(default=None, min_length=1, max_length=48)
    subject_class: str | None = Field(default=None, max_length=64)
    appearance_profile: str | None = Field(default=None, max_length=400)


class DatasetImageOut(BaseModel):
    id: int
    dataset_id: str
    filename: str
    url: str
    kind: Literal["source", "generated"]
    shot_label: str = ""
    angle_tag: str = ""
    shot_type: str = ""
    blur_score: float | None = None
    width: int | None = None
    height: int | None = None
    flags: list[str] = Field(default_factory=list)
    is_anchor: bool = False
    is_selected: bool = True
    caption: str = ""
    prompt: str = ""
    seed: int | None = None
    created_at: str


class DatasetImagePatchRequest(BaseModel):
    is_anchor: bool | None = None
    is_selected: bool | None = None
    caption: str | None = None
    shot_label: str | None = None
    angle_tag: str | None = None
    shot_type: str | None = None
    flags: list[str] | None = None


class DatasetOut(BaseModel):
    id: str
    name: str
    trigger_word: str
    subject_class: str = ""
    appearance_profile: str = ""
    pack_id: str = "balanced_18"
    source_count: int = 0
    generated_count: int = 0
    selected_count: int = 0
    uncaptioned_selected_count: int = 0
    anchor_count: int = 0
    flagged_count: int = 0
    created_at: str
    updated_at: str


class DatasetGenerateRequest(BaseModel):
    pack_id: str = "balanced_18"
    custom_prompts: list[str] = Field(default_factory=list)
    pod_id: str | None = None
    steps: int = Field(default=8, ge=4, le=40)
    cfg: float = Field(default=1.0, ge=1.0, le=10.0)


class DatasetAutoCaptionRequest(BaseModel):
    only_selected: bool = True
    only_default_captions: bool = False
    image_ids: list[int] | None = None


class TrainStartRequest(BaseModel):
    dataset_id: str = Field(min_length=1, max_length=64)
    lora_name: str = Field(min_length=1, max_length=64)
    subject_class: str = Field(default="", max_length=64)
    base_model_id: str = "OpenMOSS-Team/MOSS-Image-Base"
    mode: Literal["character", "style"] = "character"
    steps: int = Field(default=1500, ge=100, le=5000)
    save_every: int = Field(default=250, ge=50, le=1000)
    sample_every: int = Field(default=250, ge=50, le=1000)
    lr: float = Field(default=1.4e-4, gt=1e-6, lt=1e-2)
    lora_rank: int = Field(default=32, ge=4, le=128)
    resolution: int = Field(default=1024, ge=512, le=1536)
    quantize_type: Literal["qfloat8", "convrot8", ""] = "convrot8"
    pod_id: str | None = None


class TrainPublishRequest(BaseModel):
    step: int = Field(ge=0)
    filename: str = Field(min_length=1, max_length=200)
    terminate_pod: bool = True


class TrainJobOut(BaseModel):
    id: str
    dataset_id: str
    dataset_name: str
    trigger_word: str
    lora_name: str
    base_model_id: str
    mode: str
    steps: int
    save_every: int
    sample_every: int
    lr: float
    lora_rank: int
    resolution: int
    quantize_type: str
    pod_id: str | None = None
    status: str
    current_step: int = 0
    loss: float | None = None
    samples: list[dict[str, Any]] = Field(default_factory=list)
    checkpoints: list[dict[str, Any]] = Field(default_factory=list)
    saved_lora_id: int | None = None
    saved_step: int | None = None
    error: str | None = None
    created_at: str
    updated_at: str
    finished_at: str | None = None
    logs_tail: list[str] = Field(default_factory=list)
    elapsed_s: float = 0.0
    pod_cost_usd: float = 0.0
    pod_stage: str | None = None


class StudioLoraSpec(BaseModel):
    id: int | None = None
    name: str = ""
    filename: str = ""
    strength: float = Field(default=0.9, ge=-2.0, le=2.0)


class StudioGenerateRequest(BaseModel):
    mode: Literal["create", "edit"] = "create"
    preset_id: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = ""
    loras: list[StudioLoraSpec] = Field(default_factory=list)
    two_character_mode: bool = False
    aspect_ratio: Literal["1:1", "3:4", "4:3", "9:16", "16:9"] = "3:4"
    count: int = Field(default=1, ge=1, le=4)
    steps: int | None = Field(default=None, ge=1, le=80)
    cfg: float | None = Field(default=None, ge=0.5, le=15.0)
    seed: int | None = None
    pod_id: str | None = None
    source_image_id: int | None = None
    source_image_b64: str | None = None
    mask_image_b64: str | None = None


class StudioHiresRequest(BaseModel):
    scale: float = Field(default=1.5, ge=1.2, le=2.0)
    denoise: float = Field(default=0.30, ge=0.10, le=0.60)
    pod_id: str | None = None


class FaceRedrawTarget(BaseModel):
    face_index: int = Field(ge=0)
    bbox: list[float] = Field(min_length=4, max_length=4)
    lora_id: int | None = None
    strength: float = Field(default=1.15, ge=0.0, le=2.0)


class StudioFaceRedrawRequest(BaseModel):
    targets: list[FaceRedrawTarget] = Field(min_length=1, max_length=6)
    denoise: float = Field(default=0.58, ge=0.2, le=0.85)
    crop_size: int = Field(default=768, ge=512, le=1024)
    steps: int | None = Field(default=None, ge=1, le=80)
    cfg: float | None = Field(default=None, ge=0.5, le=15.0)
    seed: int | None = None
    pod_id: str | None = None


class StudioInpaintRequest(BaseModel):
    mask_image_b64: str = Field(min_length=20)
    prompt: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(default="", max_length=1000)
    denoise: float = Field(default=0.70, ge=0.25, le=0.95)
    count: int = Field(default=1, ge=1, le=2)
    crop_size: int = Field(default=768, ge=512, le=1024)
    steps: int | None = Field(default=None, ge=1, le=80)
    cfg: float | None = Field(default=None, ge=0.5, le=15.0)
    seed: int | None = None
    pod_id: str | None = None


class StudioImageOut(BaseModel):
    id: int
    filename: str
    url: str
    mode: str
    preset_id: str
    preset_name: str
    prompt: str
    negative_prompt: str = ""
    loras: list[dict[str, Any]] = Field(default_factory=list)
    width: int
    height: int
    steps: int
    cfg: float
    seed: int
    source_image_id: int | None = None
    is_nsfw: bool | None = None
    nsfw_score: float | None = None
    created_at: str
