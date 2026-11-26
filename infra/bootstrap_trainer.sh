#!/usr/bin/env bash
# On the trainer, and again on the teacher before stage 5 (it resumes if run again): the Python environment with torch
# and the pinned transformers, the base model at its revision, and llama.cpp at the pinned tag built for CPU (the
# converter, llama-quantize, llama-perplexity for export). Writes its manifest lines under /workspace/run.
set -euo pipefail
cd /workspace/draft
source versions.env
R=/workspace/run L=/workspace/llama.cpp
mkdir -p "$R/manifest"
export PATH=$HOME/.local/bin:$PATH
command -v uv > /dev/null || pip install -q uv || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v cmake > /dev/null && command -v git > /dev/null && command -v rsync > /dev/null ||  # rsync: the pulls
  { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -yqq cmake git rsync; }
uv sync --frozen --extra train
.venv/bin/hf download "$DRAFT_REPO" --revision "$DRAFT_REV" > /dev/null  # into the cache from_pretrained reads
if [ ! -x "$L/build/bin/llama-quantize" ]; then  # on the teacher the CUDA build already has them
  [ -d "$L" ] || git clone --depth 1 --branch "$LLAMA_CPP_TAG" https://github.com/ggml-org/llama.cpp "$L"
  cmake -S "$L" -B "$L/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$L/build" -j "$(nproc)" --target llama-quantize llama-perplexity
fi
.venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(), 'transformers', transformers.__version__); (torch.ones(64, 64, device='cuda', dtype=torch.bfloat16) @ torch.ones(64, 64, device='cuda', dtype=torch.bfloat16)).sum().item()" | tee "$R/manifest/torch-$(hostname).txt"  # fails here, not hours into training, if torch cannot use the GPU in bf16
uv pip freeze > "$R/manifest/pip-freeze-trainer.txt"
echo "trainer bootstrap done"
