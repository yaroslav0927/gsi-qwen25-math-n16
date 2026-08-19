FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=true \
    VLLM_USE_V1=0 \
    PYTHONPATH=/opt/python

WORKDIR /workspace

# Versions mirror the author environment where possible. All runtime pip packages are pinned.
RUN python -m pip install --no-cache-dir \
    accelerate==1.6.0 \
    datasets==3.5.0 \
    huggingface-hub==0.30.2 \
    numpy==2.1.3 \
    openai==1.73.0 \
    pyarrow==19.0.1 \
    pylatexenc==2.10 \
    regex==2024.11.6 \
    requests==2.32.3 \
    scipy==1.15.2 \
    sympy==1.13.1 \
    tokenizers==0.21.1 \
    transformers==4.51.2 \
    vllm==0.8.5.post1

# RewardHub is a generic third-party runtime dependency, not the GSI implementation.
COPY third_party/reward_hub/ /opt/python/reward_hub/
COPY third_party/REWARD_HUB_LICENSE /opt/licenses/REWARD_HUB_LICENSE
COPY third_party/REWARD_HUB_UPSTREAM.txt /opt/licenses/REWARD_HUB_UPSTREAM.txt

COPY paper/ /workspace/paper/
COPY data/ /workspace/data/

RUN mkdir -p /workspace/submission && \
    python -c "import torch, transformers, vllm, datasets, reward_hub; print(torch.__version__, transformers.__version__, vllm.__version__)"

# Never copy tests/, solution/, the GSI author repository, or reproduction code here.
