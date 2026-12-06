# Mediciones de rendimiento (Most Wanted, 3×)

Requieren `CORTANA_ROOT` (fixtures en `.local/artifacts/pcsx2-nfsmw.pr4JgPWG`) y la BIOS PAL montada. Salida en `PERF_OUT` (por defecto `/tmp/ps2-perf`). Dos núcleos (4,6) y 4 GiB.

| Script | Uso |
|---|---|
| `ab.sh <bin> <tag> <garage\|race> <igpu\|dgpu> [args]` | Benchmark CLI de 360 campos; imprime `MTGS FPS` y guarda el PPM final. |
| `parity.sh <binA> <binB> [gpu]` | Compara WAV, PPM y PS2S en garaje y carrera. Obligatorio antes de aceptar un cambio del JIT o del GS. |
| `pgo.sh` | Compila CLI y Studio con PGO (`x86-64-v3`) entrenado en garaje y carrera con ambas GPU; deja los binarios en `$PERF_OUT/pgo`. Garaje RTX CLI +3 %, paridad WAV/PPM/PS2S verificada. |
| `studio_run.py <studio> <tag> [igpu\|dgpu]` | Studio 11,5 s con `PS2_STUDIO_PERF_LOG`; imprime imágenes/s, campos/s y p95. Requiere `WAYLAND_DISPLAY` (pantalla aislada de Cortana). |

Para comparar con PCSX2 en la iGPU, fija `Adapter = Intel(R) Graphics (RPL-S)` en `[EmuCore/GS]` de su `PCSX2.ini`: el AppImage ignora `VK_ICD_FILENAMES`.

`host_compare.py <pcsx2|studio> <igpu|dgpu> [studio]` mide en el escritorio KDE real (`wayland-1`) con MangoHud: FPS presentados y p95; en Studio añade campos/s. Studio abre con `--fullscreen` y sin vsync (`GPUI_PRESENT_UNTHROTTLED=1`); `STUDIO_VSYNC=1` lo devuelve al ritmo del monitor. PCSX2 necesita `PCSX2_CONFIGS` con `config-igpu` y `config-rtx` (Adapter fijado); su VPS se lee del OSD en `screen.png`. Tras reiniciar, monta el disco de la BIOS con `udisksctl mount`.
