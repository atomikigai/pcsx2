# Mediciones de rendimiento (Most Wanted, 3×)

## Jugar en Linux con Vulkan y Wayland

Con la BIOS y el juego propios, abre una partida a velocidad nativa y pantalla completa. Para empezar desde el disco puedes omitir `--load-state` y usar `--fast-boot`.

```sh
MANGOHUD=1 MANGOHUD_CONFIG=fps,frametime,frame_timing,cpu_stats,gpu_stats,procmem \
  target/release/ps2-studio --direct --bios "$PS2_BIOS_PAL" --iso "$PS2_NFSMW_ISO" \
  --load-state "$PS2_NFSMW_RACE_STATE" --scale 3 --smooth-3d-textures
```

`--direct` presenta la imagen desde la cola Vulkan del GS sin copiarla a la CPU. Necesita una superficie Wayland que acepte transferencias y una GPU con presentación en la cola gráfica. Usa MangoHud para las métricas. El modo conserva el mando, WASD, flechas, K para cruz, Intro para Start, F5 para guardar, F8 para cargar y Esc para salir. Sin `--direct`, Studio abre la interfaz GPUI con sus herramientas de inspección.

## Comprobar el renderizado durante la carrera

Ejecuta la misma entrada con los dos binarios, en la misma GPU y con el mismo controlador. Guarda cada salida en un directorio distinto. El acelerador se pulsa a los 100 millones de ciclos y se suelta a los 1.700 millones.

```sh
target/release/ps2-cli boot-probe "$PS2_BIOS_PAL" --iso "$PS2_NFSMW_ISO" \
  --load-state "$PS2_NFSMW_RACE_STATE" --cycles 0 --bench-frames 360 \
  --scale 3 --smooth-3d-textures --output-res 1440x1080 \
  --press-seq 100000000:cross:1600000000 --frame-hashes race.xxh3 \
  --dump-vulkan-ppm race.ppm --save-state race.ps2s --dump-wav race.wav
```

Cada línea de `race.xxh3` incluye el número de campo desde 1, las dimensiones de salida y XXH3 de 128 bits sobre todos los bytes RGBA de Vulkan antes del HUD. Usa `diff -u antes/race.xxh3 despues/race.xxh3` para localizar el primer cambio y `cmp` sobre cada PPM, PS2S y WAV. Las huellas comprueban regresiones entre versiones. Para detectar defectos ya presentes revisa además el coche, el fondo, el HUD y los efectos con una referencia visual independiente.

Para medir FPS quita `--frame-hashes` y los volcados. La lectura de cada imagen sincroniza la GPU. `ee_jit_code_bytes` y `ee_jit_blocks` contabilizan el código x86 generado por el recompilador EE en la sesión. Compara el tamaño con el mismo número de bloques y el mismo recorrido.

## Compilar con un perfil de conducción

Para máquinas Linux x86-64-v3, entrena el núcleo con una partida guardada con el acelerador pulsado. Usa un directorio absoluto nuevo en `PROFILE_DIR`, fuera de Git, y define `LLVM_PROFDATA` con la ruta de `llvm-profdata` del mismo toolchain de Rust. La [guía de PGO de rustc](https://doc.rust-lang.org/rustc/profile-guided-optimization.html) explica cómo separar la instrumentación y el uso del perfil. Los comandos mantienen la compilación normal disponible en equipos con otras CPU.

```sh
env RUSTFLAGS="-Ctarget-cpu=x86-64-v3 -Cprofile-generate=$PROFILE_DIR/raw" \
  wyrm rustc --locked --release --target x86_64-unknown-linux-gnu \
  -p ps2-cli --bin ps2-cli -- -C strip=none
target/x86_64-unknown-linux-gnu/release/ps2-cli boot-probe "$PS2_BIOS_PAL" \
  --iso "$PS2_NFSMW_ISO" --load-state "$PS2_NFSMW_DRIVE_STATE" --cycles 0 \
  --scale 3 --smooth-3d-textures --bench-frames 1650
"$LLVM_PROFDATA" merge -o "$PROFILE_DIR/iron.profdata" "$PROFILE_DIR"/raw/*.profraw
env RUSTFLAGS="-Ctarget-cpu=x86-64-v3 -Cprofile-use=$PROFILE_DIR/iron.profdata -Clink-arg=-Wl,--icf=safe" \
  wyrm studio capture target/x86_64-unknown-linux-gnu/release/ps2-studio -- \
  wyrm rustc --locked --release --target x86_64-unknown-linux-gnu \
  -p ps2-ui --bin ps2-studio -- -C strip=none
```

El último paso usa un enlazador compatible con `--icf=safe`, como LLD. Para generar la CLI con el mismo perfil, repite ese paso con el paquete `ps2-cli` y el nombre de binario `ps2-cli` en los dos lugares. Conserva los dos ELF con símbolos para `wyrm studio asm-diff`. Al instalar copias con `llvm-objcopy --strip-all`, comprueba que sus secciones `.text` siguen siendo idénticas.

## Comparar resultados

Para analizar las capturas de MangoHud de Wayland aislado, usa `log_interval=0` y un directorio de salida por ejecución. El lector se compila con `wyrm build --locked --release -p ps2-cli`. Ejecuta `target/release/ps2-mangohud target/ps2-evidence/*/*.csv`. Omite los resúmenes y calcula presentaciones por segundo con el reloj de MangoHud y percentiles de tiempo por fotograma. Si está disponible `cpu_load`, muestra la carga global de CPU ponderada por la duración de cada intervalo. Alterna el orden de los emuladores y comprueba la carga de cada tanda antes de interpretar las medianas.

Contrasta el resultado con `[ps2-display] image_hz` de GPUI, `vk_frames` del registro de Studio con `PS2_STUDIO_PERF_LOG=1`, el OSD de PCSX2 y `PERF_METRIC rendered_fps` de la CLI. La tasa `mtgs_fps` cuenta interrupciones de vídeo, incluso cuando el juego espera al disco. `sampled_peak_rss_mib` usa el máximo de las muestras de memoria residente del proceso. Para evaluar el sonido usa el ritmo nativo con el mismo estado de partida. Para medir el margen de velocidad, desactiva el limitador de ambos emuladores con `--target-fps max` en Studio y `-unlimited` en PCSX2.

En Wayland, Studio presenta cuando se produce una imagen. `GPUI_PRESENT_UNTHROTTLED=0` vuelve a esperar al compositor. Con `--fullscreen --scale 3` y una pantalla de 1280×720, la GPU ajusta la imagen al área 4:3 de 960×720 antes de transferirla a la interfaz. Conserva el renderizado interno a 3×. `--output-res` y `--fsr` mantienen su configuración explícita. En modo `--target-fps max` el audio se acelera con el juego y cambia de tono. El modo nativo entrega las muestras originales.

Para verificar la partida, exporta las rutas privadas `PS2_BIOS_PAL`, `PS2_NFSMW_ISO`, `PS2_NFSMW_RACE_STATE`, `PS2_NFSMW_DRIVE_STATE`, `PS2_NFSMW_GARAGE_STATE` y `PS2_NFSMW_CIRCUIT_STATE`. La prueba de turbo usa el Golf en la parrilla de Ironwood con el botón cruz pulsado. Para `ps2-razor`, guarda `PS2_NFSMW_CIRCUIT_STATE` en los resultados de la victoria en el circuito de dos vueltas del prólogo, justo antes de continuar hacia el duelo con Razor (SLUS-21267, CRC 270F8C03). Compila con `wyrm build --release --locked -p ps2-cli -p ps2-ui` y ejecuta `cortana e2e run --jobs 1 tests/e2e/ps2-*.yaml`. Los casos usan Vulkan, MangoHud y ffprobe.

Studio carga PS2S de v1 a v5. La v2 conserva predictores, envolventes y audio DMA pendiente. Al habilitar el segundo mando, la v3 conserva ambos puertos. En Most Wanted (SLUS-21267, CRC 270F8C03), la v4 incluye los puertos activos y el estado del vídeo y de las transferencias en curso. La v5 también conserva VIF0, VIF1 y la textura de reflejos si está disponible en la GPU. Los lectores antiguos no pueden abrir versiones posteriores. En `boot-probe --bench-frames`, `--save-state` guarda tras el último campo medido.

Puedes conectar el segundo mando en las preferencias o con `--pad2`. En `boot-probe`, `--p2-press-seq` acepta los mismos tiempos y botones que `--press-seq`. En pantalla dividida, cada mando conserva sus propios ejes y botones.

Los scripts históricos de la tabla requieren `CORTANA_ROOT` (fixtures en `.local/artifacts/pcsx2-nfsmw.pr4JgPWG`) y la BIOS PAL montada. Salida en `PERF_OUT` (por defecto `/tmp/ps2-perf`). Dos núcleos (4,6) y 4 GiB.

| Script | Uso |
|---|---|
| `ab.sh <bin> <tag> <garage\|race> <igpu\|dgpu> [args]` | Benchmark CLI de 360 campos; imprime `MTGS FPS` y guarda el PPM final. |
| `parity.sh <binA> <binB> [gpu]` | Compara WAV, PPM y PS2S en garaje y carrera. Obligatorio antes de aceptar un cambio del JIT o del GS. |
| `pgo.sh` | Compila CLI y Studio con PGO (`x86-64-v3`) entrenado en garaje y carrera con ambas GPU; deja los binarios en `$PERF_OUT/pgo`. Garaje RTX CLI +3 %, paridad WAV/PPM/PS2S verificada. |
| `studio_run.py <studio> <tag> [igpu\|dgpu]` | Studio 11,5 s con `PS2_STUDIO_PERF_LOG`; imprime imágenes/s, campos/s y p95. Requiere `WAYLAND_DISPLAY` (pantalla aislada de Cortana). |

Para comparar con PCSX2 en la iGPU, fija `Adapter = Intel(R) Graphics (RPL-S)` en `[EmuCore/GS]` de su `PCSX2.ini`: el AppImage ignora `VK_ICD_FILENAMES`.

`host_compare.py <pcsx2|studio> <igpu|dgpu> [studio]` mide en el escritorio KDE real (`wayland-1`) con MangoHud: FPS presentados y p95; en Studio añade campos/s. Studio abre con `--fullscreen` y sin vsync (`GPUI_PRESENT_UNTHROTTLED=1`); `STUDIO_VSYNC=1` lo devuelve al ritmo del monitor. PCSX2 necesita `PCSX2_CONFIGS` con `config-igpu` y `config-rtx` (Adapter fijado); su VPS se lee del OSD en `screen.png`. Tras reiniciar, monta el disco de la BIOS con `udisksctl mount`.
