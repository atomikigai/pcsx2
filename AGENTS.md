# Agent Guidelines for PCSX2

A file for [guiding AI coding agents](https://agents.md/).

## Project Overview

PCSX2 is a free and open-source PlayStation 2 emulator. It recreates the PS2's
hardware in software using interpreters, dynamic recompilers, and a virtual
machine that manages the console's hardware state and memory. The project aims
for high compatibility and performance while providing desktop features such
as save states, controller configuration, graphical enhancements, debugging,
recording, and per-game settings.

Due to the complexity of emulator development and the breadth of supported
hardware and software, PCSX2 relies extensively on the effort of **human
reviewers**, which is **a scarce resource**. There are strictly enforced rules
for agents participating in this project.

PCSX2 is primarily written in C and C++ and uses CMake. The desktop interface
is built with Qt. Supported desktop platforms are Windows, Linux, and macOS;
platform-specific code and graphics backends should remain guarded and changes
should be tested on every affected architecture and operating system.

Emulation changes can have subtle timing, compatibility, and performance
effects. Preserve existing behavior outside the intended fix, avoid broad
refactors when changing hardware emulation, and add or update focused tests
where practical. Be skeptical of the generated code. Add occasional comments 
that say something like "needs proper testing" without it repeating too much
through the diff. Do not commit copyrighted BIOS files, game images, 
keys, or other proprietary console or game data.

### Project Structure

- `pcsx2/` - Emulator core, including the EE, IOP, VUs, GS, SPU2, input,
  storage, networking, and hardware device implementations.
- `pcsx2-qt/` - Qt desktop frontend, settings dialogs, debugger, game list,
  translations, and UI resources.
- `common/` - Shared utilities and platform abstraction used throughout the
  project.
- `pcsx2-gsrunner/` - Standalone GS dump runner used for graphics testing and
  debugging.
- `tests/ctest/` - Unit tests. 
- `3rdparty/` - Vendored third-party dependencies. Avoid modifying these unless
  the task specifically requires updating or patching a dependency.
- `cmake/` and `CMakeLists.txt` - Build configuration, dependency discovery,
  and platform/compiler options.
- `bin/` - Runtime resources and files copied into packaged or development
  builds.
- `tools/` and `updater/` - Auxiliary developer tools and the updater.


## Building and Formatting

Follow the official [PCSX2 build guide](https://pcsx2.net/docs/advanced/building/)
and install the dependencies for your platform before building. Always use an
out-of-tree build when configuring with CMake.

### Windows

Install Visual Studio 2022 17.10 or later with the **Desktop development with
C++** workload, including the v143 MSVC and ATL tools and a Windows 10 or 11 SDK.

Extract the Windows dependency package into the repository root to create a
`deps/` directory. Open `PCSX2_qt.slnx` and set `pcsx2-qt` as the startup project.

For Visual Studio 17.10 through 17.12, enable
**Tools > Options > Environment > Preview Features > Use Solution File
Persistence Model**. This option is enabled by default in 17.13 and later.

### Linux

Build the dependencies using the same script as the Linux CI release builds:

```sh
.github/workflows/scripts/linux/build-dependencies-qt.sh deps
```

Configure an out-of-tree Ninja build with Clang:

```sh
cmake -B build -GNinja \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS_INIT="-fuse-ld=lld" \
  -DCMAKE_MODULE_LINKER_FLAGS_INIT="-fuse-ld=lld" \
  -DCMAKE_SHARED_LINKER_FLAGS_INIT="-fuse-ld=lld" \
  -DCMAKE_PREFIX_PATH="$PWD/deps"
```

Add configuration options as needed:

- `-DCMAKE_BUILD_TYPE=Release`, `-DCMAKE_BUILD_TYPE=Devel`, or
  `-DCMAKE_BUILD_TYPE=Debug` to select the build type.
- `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache` to use ccache.
- `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON` to enable link-time optimization.

Build and run PCSX2:

```sh
ninja -C build
build/bin/pcsx2-qt
```

### macOS

Use the macOS dependency script and CMake options documented in the official
build guide.

### Formatting

Run `git clang-format HEAD~` to format changed sources using the
repository's `.clang-format`.
