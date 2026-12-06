#!/usr/bin/env bash
# usage: parity.sh <binA> <binB> [gpu]  -> compares WAV, PPM, PS2S after fixed runs (garage, race)
set -euo pipefail
A=$1 B=$2 gpu=${3:-dgpu}
: "${CORTANA_ROOT:?set CORTANA_ROOT}"
fixture=$CORTANA_ROOT/.local/artifacts/pcsx2-nfsmw.pr4JgPWG
bios=$(compgen -G '/run/media/jostick/*/PS2/bios/SCPH-70004_BIOS_V12_PAL_200.bin')
runner=$CORTANA_ROOT/.local/artifacts/pcsx2-p95-3x.8rdFSUWP/run.sh
icd=intel; [[ $gpu == dgpu ]] && icd=nvidia
o=${PERF_OUT:-/tmp/ps2-perf}/par; mkdir -p $o
for scene in garage race; do
  for tag in A B; do
    bin=$A; [[ $tag == B ]] && bin=$B
    e=$o/$scene-$tag
    taskset -c 4,6 bash $runner $bin $scene $gpu --dump-wav $e.wav --dump-vulkan-ppm $e.ppm > $e.log 2>&1
    inputs=(); [[ $scene == race ]] && inputs=(--press-seq '100000000:cross:1600000000')
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/${icd}_icd.json taskset -c 4,6 $bin boot-probe "$bios" --iso $fixture/nfsmw.iso \
      --load-state $fixture/e2e-$scene.ps2s --cycles 1771200000 "${inputs[@]}" --save-state $e.ps2s --dump-vulkan-ppm $e-stop.ppm \
      --gpu $gpu --scale 3 --smooth-3d-textures --output-res 1440x1080 > $e-stop.log 2>&1
  done
  for ext in wav ppm ps2s; do cmp $o/$scene-A.$ext $o/$scene-B.$ext; done
  echo "$scene: WAV, PPM y PS2S coinciden"
done
