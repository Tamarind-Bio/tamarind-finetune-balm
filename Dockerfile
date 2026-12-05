# BALM binding affinity: finetune the projection layers, then serve the model.
# Base image is public (Docker Hub). torch 2.6.0 is required by transformers 4.53.2's check_torch_load_is_safe
# (CVE-2025-32434): ChemBERTa-77M-MTR ships as pytorch_model.bin, not safetensors, and any earlier torch refuses to load it.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# The built-in balm image installed these unpinned (apart from transformers and tokenizers); these are exact versions of the
# same packages that work together with torch 2.6.0 (numpy 1.x on purpose: scipy and scikit-learn below are built against it).
RUN pip install --no-cache-dir \
    transformers==4.53.2 tokenizers==0.21.2 huggingface_hub==0.33.4 accelerate==1.8.1 peft==0.16.0 \
    pydantic==2.11.7 numpy==1.26.4 pandas==2.2.3 scikit-learn==1.6.1 scipy==1.13.1 pyyaml tqdm

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz

# The three Hugging Face repos BALM names in default_configs/balm_peft.yaml (about 1.2 GB), from the public hub at pinned revisions with
# sha256 checks, baked OUTSIDE /app (uploaded source replaces /app; the run has no network). The predictor needs all three too: it
# rebuilds the model from the pretrained checkpoint and then overwrites every weight with the finetuned model.pth.
ENV HF_HOME=/opt/hf HF_HUB_CACHE=/opt/hf/hub
COPY dev/bake_weights.py /tmp/bake_weights.py
RUN python /tmp/bake_weights.py /opt/hf/hub && rm /tmp/bake_weights.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
