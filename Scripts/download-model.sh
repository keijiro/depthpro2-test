#!/bin/sh
# Downloads the Depth Pro 2 S Core ML package (about 51 MB) and its license into Models/.
# Needs the Hugging Face CLI: `brew install huggingface-cli` or `pip install -U huggingface_hub`.
set -eu
cd "$(dirname "$0")/.."
hf download apple/DepthPro2-coreml \
    --include "depthpro2-s_w4.mlpackage/*" --include LICENSE --include README.md \
    --local-dir Models
