#!/usr/bin/env bash
# PGO build of ps2-cli and ps2-studio trained on the Most Wanted garage and race scenes.
# Output: $PERF_OUT/pgo/{ps2-cli,ps2-studio}. Requires CORTANA_ROOT fixtures and the PAL BIOS.
set -euo pipefail
: "${CORTANA_ROOT:?set CORTANA_ROOT}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
out=${PERF_OUT:-/tmp/ps2-perf}/pgo
target_dir=${PGO_TARGET_DIR:-/tmp/ps2-pgo-target}
triple=x86_64-unknown-linux-gnu
profdata_tool=${LLVM_PROFDATA:-$(compgen -G "$HOME/.rustup/toolchains/*/lib/rustlib/$triple/bin/llvm-profdata" | head -1)}
fixture=$CORTANA_ROOT/.local/artifacts/pcsx2-nfsmw.pr4JgPWG
bios=$(compgen -G '/run/media/jostick/*/PS2/bios/SCPH-70004_BIOS_V12_PAL_200.bin')
rm -rf "$out/raw" && mkdir -p "$out/raw"
cd "$repo"
export CORTANA_RUST_BACKEND=cargo
RUSTFLAGS="-Ctarget-cpu=x86-64-v3 -Cprofile-generate=$out/raw" \
  cargo build --locked --release -p ps2-cli --target $triple --target-dir "$target_dir"
for gpu in dgpu igpu; do
  icd=intel; [[ $gpu == dgpu ]] && icd=nvidia
  for scene in garage race; do
    inputs=(); [[ $scene == race ]] && inputs=(--press-seq '100000000:cross:1600000000')
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/${icd}_icd.json taskset -c 4,6 \
      "$target_dir/$triple/release/ps2-cli" boot-probe "$bios" --iso "$fixture/nfsmw.iso" \
      --load-state "$fixture/e2e-$scene.ps2s" --cycles 0 --bench-frames 240 --gpu $gpu --scale 3 \
      --smooth-3d-textures --output-res 1440x1080 "${inputs[@]}" > "$out/train-$gpu-$scene.log" 2>&1
  done
done
"$profdata_tool" merge -o "$out/nfsmw.profdata" "$out"/raw/*.profraw
RUSTFLAGS="-Ctarget-cpu=x86-64-v3 -Clink-arg=-fuse-ld=lld -Clink-arg=-Wl,--icf=all -Cprofile-use=$out/nfsmw.profdata -Wno-backend-plugin" \
  cargo build --locked --release -p ps2-cli -p ps2-ui --target $triple --target-dir "$target_dir"
cp "$target_dir/$triple/release/ps2-cli" "$target_dir/$triple/release/ps2-studio" "$out/"
echo "PGO binaries in $out"
