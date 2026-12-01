# SkePU packages

`make-package.sh` makes one tar file of SkePU for a group that does not build SkePU and LLVM itself: a course, a lab or a tutorial. The package is unpacked
and used in place; nothing is installed. The options are listed by `make-package.sh --help`.

## Contents of a package

| Path | Contents |
| --- | --- |
| `bin/skepu-tool` | The precompiler. |
| `bin/clangd` | The language server, if SkePU was configured with `-DSKEPU_LSP=ON`. |
| `include/`, `lib/` | The headers of SkePU and Clang, and the CMake export files. |
| `skepu.mk` | The build rules (`make/skepu.mk`): OpenMP, CUDA and OpenCL by default. |
| `local.mk` | The settings of the computer that made the package (`make/local.mk`: compiler, backends); the template (`make/local.mk.template`) if there is none. |
| `template/` | A small program with a Makefile to start from (without an overlay; with one, the overlay's programs take its place). |
| `extras/` | `lodepng`, and the SkeVU extension if it was requested. |
| `licenses/`, `VERSION.txt` | The licences; the SkePU version, the date and computer of the build, and the overlay. |

A Linux package is for Linux computers like the one it was made on: the programs that it needs, such as libstdc++, are the computer's.

## Making a package

SkePU has to be built first (`cmake --build build`; the LLVM build is long). The script is run on a computer like the target computers:

```bash
packaging/make-package.sh --name NAME --output DIR [--overlay DIR] [--vsix auto]
```

It does not build; it warns if the build is out of date (build first with `cmake --build build --parallel N`). It installs SkePU into a temporary directory, adds the other files and writes `DIR/NAME.tar.gz` with its
SHA-256. Through CMake: `cmake --build build --target skepu-package`, with `-DSKEPU_PACKAGE_OVERLAY=DIR` and `-DSKEPU_PACKAGE_VSIX=AUTO` (or a file) for the options below.

## Overlay

The files of a course (programs, Makefiles, data, README) are a directory, the overlay, added on top of the package with `--overlay DIR`. A file with the name of a
package file replaces it. `.git` and the patterns that the overlay lists in `.packageignore`, one per
line, are not added. The Makefiles of the overlay include `skepu.mk` of the package root.

## SkeVU extension

`--vsix auto` puts `visualizer/skepu-visualizer.vsix` in `extras/`, made first by `make vsix` in `visualizer/` if a source is newer. That needs `npm install` in
`visualizer/`, a Node that `@vscode/vsce` runs on (its `engines`; `make vsix` says so if the Node is older), and Quarto for the user guide that the extension contains (without Quarto the extension has no guide, with a warning). `--vsix FILE` takes a file that is
built already: the extension is plain JavaScript, so it can be built on any computer with Node and used for packages made elsewhere. In the package the file is always `extras/skepu-visualizer.vsix`.

## Test

After writing the tar file, the script unpacks it in a temporary directory and tests it:

- the language server, if the package has one, parses a program and finds its skeleton;
- without an overlay, `template/` is built and run with the package's `skepu.mk`;
- with an overlay, the programs are built by the Makefile in the overlay's root or `programs/`.

The environment variables `TEST_CXX` (default `g++`) and `TEST_BACKENDS` (default none: the sequential backend, which needs no OpenMP, OpenCL or CUDA) select the compiler and the backends. `--no-test` skips the test.

The test suite of SkePU (`ctest`) includes this as the test `package`. The test `package_backends` then builds the template of that package through CMake,
with the parallel backends of the build and with MPI, and runs it on the backends that the computer has a device for.

## Files

`make-package.sh`; `files/`, copied to the root of the package.
