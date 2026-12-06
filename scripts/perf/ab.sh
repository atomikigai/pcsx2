#!/usr/bin/env bash
# usage: ab.sh <bin> <tag> <scene> <gpu> [extra...]  -> prints FPS line, dumps ppm
set -euo pipefail
: "${CORTANA_ROOT:?set CORTANA_ROOT}"
R=$CORTANA_ROOT/.local/artifacts/pcsx2-p95-3x.8rdFSUWP/run.sh
bin=$1 tag=$2 scene=$3 gpu=$4; shift 4
out=${PERF_OUT:-/tmp/ps2-perf}/out; mkdir -p $out
systemd-run --user --scope -q -p MemoryMax=4G taskset -c 4,6 bash $R "$bin" "$scene" "$gpu" --dump-vulkan-ppm "$out/$tag-$scene-$gpu.ppm" "$@" > "$out/$tag-$scene-$gpu.log" 2>&1
grep -E 'MTGS FPS' "$out/$tag-$scene-$gpu.log" | sed "s/^/[$tag $scene $gpu] /" | cut -c1-260
