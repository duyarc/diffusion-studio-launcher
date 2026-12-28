FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HOME=/tmp/hf_cache \
    COMFY_MODELS_DIR=/opt/ComfyUI/models

RUN apt-get update && apt-get install -y --no-install-recommends \
        aria2 git curl build-essential libgl1 libglib2.0-0 \
    && gcc --version \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        "huggingface_hub[cli]>=0.29" \
        hf-xet \
        fastapi \
        uvicorn \
        httpx \
        pydantic

# Clone ComfyUI latest
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
    && pip install --no-cache-dir -r /opt/ComfyUI/requirements.txt \
    && rm -rf /opt/ComfyUI/.git

# Clone Krita AI Diffusion required custom nodes + GGUF support
WORKDIR /opt/ComfyUI/custom_nodes
RUN git clone --depth 1 https://github.com/Acly/comfyui-inpaint-nodes.git \
    && git clone --depth 1 https://github.com/Acly/comfyui-tooling-nodes.git \
    && git clone --depth 1 https://github.com/Fannovel16/comfyui_controlnet_aux.git \
    && git clone --depth 1 https://github.com/cubiq/ComfyUI_IPAdapter_plus.git \
    && git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git \
    && for req in */requirements.txt; do \
         if [ -f "$req" ]; then pip install --no-cache-dir -r "$req" || true; fi; \
       done \
    && rm -rf */.git

# Install hot-reload route node
COPY comfy_refresh_node /opt/ComfyUI/custom_nodes/diffusion_studio_refresh

# Install Studio Pod Helper Agent
WORKDIR /opt/studio-agent
COPY agent.py start.sh /opt/studio-agent/
RUN chmod +x /opt/studio-agent/start.sh

EXPOSE 8188 8189

CMD ["/opt/studio-agent/start.sh"]
