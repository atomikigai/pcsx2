#!/usr/bin/env bash
set -euo pipefail

# Deterministic PCSX2-RS regression gate (~2-5 s):
# Verifies 480i odd/even diff == 0, NTSC 59.94 Hz / PAL 50 Hz pacing,
# SPU2 48 kHz audio stream & ADMA (audio_drop == 0), emu_ms < 12 ms, and Vulkan DMA-BUF export.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROFILE="release"
EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--dev" ]]; then
        PROFILE="dev"
    else
        EXTRA_ARGS+=("$arg")
    fi
done

if [[ "$PROFILE" == "release" ]]; then
    BIN="target/release/ps2-cli"
    if [[ ! -x "$BIN" ]] || find crates/ps2-cli crates/ps2-core crates/ps2-gs crates/ps2-jit -name '*.rs' -newer "$BIN" -print -quit | grep -q .; then
        cargo build --locked --release -p ps2-cli
    fi
else
    BIN="target/debug/ps2-cli"
    cargo build --locked -p ps2-cli
fi

exec "$BIN" regression-check "${EXTRA_ARGS[@]}"
