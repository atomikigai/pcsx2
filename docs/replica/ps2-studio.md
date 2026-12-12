# Biblioteca de PS2 Studio

La referencia es la interfaz de `jostick-5` del commit `76c6a95eb`, en
`crates/ps2-ui/src/shell.rs`. La vista actual vive en `shell/view.rs`.
El selector de archivos, las categorías y los perfiles siguen en
`shell/preferences.rs`.

## Medidas

En Wayland a 1600 × 960 y escala 1, la ventana inicial de 1440 × 880 deja
un área visible de 1400 × 840 en la captura. La barra superior contiene
el contador, actualizar, Depurar, Ajustes del juego y Globales. El pie
muestra los atajos y la ruta del disco o el estado de la operación.

| Elemento | Medida |
| --- | --- |
| Fondo, barra superior y selección | `#161618`, `#101012`, `#2a2a2c` |
| Margen de la cuadrícula | 32 px |
| Separación entre tarjetas y filas | 20 px |
| Ancho de tarjeta y borde de selección | 192 px y 2 px |
| Portada | 184 × 264 px |
| Título | Dos líneas de 20 px |
| Panel de ajustes centrado | Hasta 820 px de ancho |

El número de columnas se calcula con el ancho disponible. La selección
vertical avanza una fila y desplaza la cuadrícula para mostrarla. A
1366 × 768 la ventana se reduce para mantener visibles sus controles.

## Comparación

Se usó el mismo disco SLUS-21267, portada, ruta y configuración en ambos
ejecutables. Se compararon capturas completas a 1600 × 960 sin reescalar
con `cortana visual measure` y `cortana visual diff`.

| Vista | Píxeles idénticos | SSIM | Diferencias |
| --- | ---: | ---: | --- |
| Biblioteca con un juego | 100 % | 1,0000 | Ninguna |
| Ajustes del juego en modo global | 99,92 % | 0,9981 | Ayuda de los atajos en el pie |
| Globales | 93,44 % | 0,9292 | Pestañas y filas de las opciones ampliadas |

Los casos `studio-grid`, `studio-first-run` y `studio-library` cubren
la navegación con una segunda fila parcial, la selección de carpeta y
BIOS, los perfiles, el arranque y el regreso desde el juego.
