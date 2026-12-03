#!/usr/bin/env bash
set -euo pipefail
# Isolated SAM backend for a micro-SAM EM checkpoint; no baseline-env changes.
ROOT=${1:?usage: setup_sarcomere_prompt_pilot.sh RESEARCH_ROOT BASE_PYTHON}
BASE_PYTHON=${2:?base environment python required}
mkdir -p "$ROOT"
if [ ! -x "$ROOT/env/bin/python" ]; then
    "$BASE_PYTHON" -m venv --system-site-packages "$ROOT/env"
fi
"$ROOT/env/bin/python" -m pip install --disable-pip-version-check --no-deps segment-anything==1.0 xxhash==3.6.0
mkdir -p "$ROOT/weights"
if [ "${3:-download}" = backend-only ]; then
    "$ROOT/env/bin/python" -c 'import torch, torchvision, segment_anything; print("SAM backend ready; weights must be obtained and verified separately")'
    exit 0
fi
URL=https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/noisy-ox/1.2/files/vit_b.pt
WEIGHT="$ROOT/weights/vit_b_em_organelles.pt"
if [ ! -f "$WEIGHT" ]; then
    curl --fail --location --connect-timeout 15 --max-time 480 --retry 2 --continue-at - \
        "$URL" --output "$WEIGHT.part"
    "$ROOT/env/bin/python" - "$WEIGHT.part" <<'PY'
import sys
import xxhash
path = sys.argv[1]
digest = xxhash.xxh128()
with open(path, 'rb') as stream:
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        digest.update(block)
if digest.hexdigest() != 'f3bf2ed83d691456bae2c3f9a05fb438':
    raise RuntimeError('Checkpoint differs from official micro-SAM registry')
print('Official registry checksum verified:', digest.hexdigest())
PY
    mv "$WEIGHT.part" "$WEIGHT"
fi
sha256sum "$WEIGHT"
"$ROOT/env/bin/python" -c 'import torch, torchvision, segment_anything; print("torch", torch.__version__, "cuda", torch.cuda.is_available()); print("SAM backend ready; NOT full micro-SAM package")'
