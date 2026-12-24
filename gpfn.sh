#!/usr/bin/env bash
# GPFN fits inside the jubbens/gpfn Docker image, the only source of its trained models.
# The image is linux/amd64, so on Apple Silicon it runs under emulation (slower, same results).
# Used for the manuscript: digest sha256:5381080c772f26d75c9befe6dd7589bc9f283927bb398db97e68d065b8aa44ce
# Give Docker about 8 GB of memory. Finished fits are skipped on rerun.
set -euo pipefail
cd "$(dirname "$0")"
run() {
  docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work \
    --entrypoint conda jubbens/gpfn run --no-capture-output -n gpfn python gpfn_holdout.py "$@"
}
FAMILY="--folds data/soy_family_folds.csv"
# Pretrained on simulated unstructured populations (Mongoose)
for sp in maize rice sorghum switchgrass spruce soy; do run "$sp" --model /deploy/mongoose.pt --tag GPFN; done
run soy --model /deploy/mongoose.pt $FAMILY --tag GPFN_family
# Pretrained on simulated nested association mapping populations (Pika), the design of SoyNAM
run soy --model /deploy/pika.pt --tag GPFN_nam
run soy --model /deploy/pika.pt $FAMILY --tag GPFN_nam_family
