# PS2 Studio · Reescalado opcional con Vulkan

En **F2 → Gráficos → Reescalado AMD FSR** puedes cambiar la versión y ajustar la nitidez. El valor inicial es desactivado. Las sesiones directas aceptan `--fsr=off`, `--fsr=1`, `--fsr=2`, `--fsr=3` y `--fsr=4`. El argumento `--fsr` sin valor mantiene el filtro espacial de Studio.

| Selección | Comportamiento |
| --- | --- |
| Desactivado | No carga FidelityFX ni crea imágenes temporales. |
| FSR 1 | Filtro espacial de Studio basado en EASU y RCAS, con cinco muestras. |
| FSR 2 | Proveedor temporal 2.x. |
| FSR 3.1 | Proveedor temporal 3.1.x. |
| FSR 4 | Solicita al SDK un proveedor 4.x. Si falta, intenta 3.1. |

Si no se puede crear un contexto temporal se usa el filtro espacial. Se conserva la preferencia. El indicador de rendimiento y la línea `[fsr]` del registro identifican el modo efectivo. Para un destino explícito menor que la resolución de entrada también se usa el filtro espacial.

Sin un destino explícito, FSR amplía la resolución interna hasta 1,5× por eje dentro del límite de 3840 × 2160. El coste depende de la GPU y de la escala interna. Para reducir el trabajo de rasterizado, baja también la escala interna. El reescalado no genera fotogramas adicionales.

El GS no entrega velocidades por objeto ni parámetros universales de cámara. Se estima movimiento entre imágenes mediante búsqueda por bloques de 8 × 8, con una máscara reactiva para reducir la persistencia en zonas cambiantes. Puede haber rastros con transparencias o cambios rápidos de cámara. Cambiar de versión o tamaño, reiniciar y cargar una partida descarta el historial anterior.

## Windows x64

La integración usa la API Vulkan del [AMD FSR SDK 2.4](https://gpuopen.com/amd-fsr-sdk/). Para empaquetar el motor gráfico con FSR 4 usa las bibliotecas firmadas de la [distribución oficial](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/signedbin) junto al ejecutable, respetando la licencia de AMD.

- `amd_fidelityfx_loader_vk.dll`
- `amd_fidelityfx_upscaler_vk.dll`

El dispositivo y el proveedor de AMD determinan si FSR 4 está disponible. Se consulta la versión después de crear el contexto. La selección no sustituye la comprobación del proveedor.

## Linux x86-64

El [port de FidelityFX para Linux](https://github.com/ychwch/FidelityFX-SDK-Linux/tree/2c90b7f4b877b97e5779aa4d09d338c1e29cb75c) ofrece 2.3.3 y 3.1.4. Este parche incorpora la API común de reescalado al backend Vulkan, omite los proveedores de generación de fotogramas de Windows y hace coincidir tres formatos de almacenamiento GLSL con las imágenes del SDK.

Requiere Git, C++20, Vulkan, glslangValidator, uv y un intérprete disponible en la caché de uv. Ejecuta estos comandos desde la raíz del proyecto con un directorio de compilación limpio.

```sh
git clone --filter=blob:none --sparse https://github.com/ychwch/FidelityFX-SDK-Linux.git target/fsr-src
git -C target/fsr-src sparse-checkout set sdk/include sdk/src sdk/tools/binary_store ffx-api/include ffx-api/src
git -C target/fsr-src checkout --detach 2c90b7f4b877b97e5779aa4d09d338c1e29cb75c
git -C target/fsr-src apply "$PWD/scripts/fsr/linux-vulkan.patch"
uvx cmake -S target/fsr-src/sdk -B target/fsr-build -DCMAKE_BUILD_TYPE=Release -DFFX_API_BACKEND=VK_X64 -DFFX_FSR2=ON -DFFX_FSR3UPSCALER=ON -DFFX_SPD=ON -DFFX_AUTO_COMPILE_SHADERS=ON -DVulkan_INCLUDE_DIR="$PWD/3rdparty/vulkan/include" -DCMAKE_CXX_STANDARD=20
uvx cmake --build target/fsr-build --target ffx_backend_vk_x64 -j4
wyrm build --locked --release -p ps2-ui -p ps2-cli
install -m755 target/fsr-build/src/backends/vk/libffx_backend_vk_x64.so target/release/libamd_fidelityfx_vk.so
install -m644 scripts/fsr/LICENSE-FidelityFX.txt target/release/
```

Para actualizar el shader de movimiento tras cambiar su fuente usa los siguientes comandos.

```sh
glslangValidator -V --target-env vulkan1.2 -o crates/ps2-gs/shaders/fsr_motion.comp.spv crates/ps2-gs/shaders/fsr_motion.comp
spirv-val --target-env vulkan1.2 crates/ps2-gs/shaders/fsr_motion.comp.spv
```

## Verificación

- `cargo nextest run --locked -E 'kind(test) & binary(fsr)'` cambia de modo y comprueba resolución, color y opacidad en RGBA y BGRA. Sin biblioteca también comprueba el filtro de reserva.
- Para exigir los proveedores temporales, coloca la biblioteca junto al binario de integración que muestra `cargo nextest list --locked --message-format json` y ejecuta con `PS2_REQUIRE_FSR=1`. Añade `PS2_REQUIRE_FSR4=1` en una máquina compatible para que la prueba exija 4.x.
- `cortana e2e run --jobs 1 tests/e2e/studio-library.e2e.yaml tests/e2e/ps2-fsr.e2e.yaml` comprueba la persistencia, el arranque desde la biblioteca y una partida con MangoHud. Usa los recursos externos definidos en `PS2_BIOS_PAL`, `PS2_NFSMW_ISO` y `PS2_NFSMW_DRIVE_STATE`.
