#!/bin/bash
# Checks that a SkePU language server parses a program without errors and finds its skeleton instance.
#
#   check_language_server.sh CLANGD SKEPU_INCLUDE
set -euo pipefail
dir=$(mktemp -d "${TMPDIR:-/tmp}/skepu-lsp-test.XXXXXX")
trap 'rm -rf "$dir"' EXIT

cat > "$dir/program.cpp" <<'PROGRAM'
#include <cstddef>
#include <stddef.h>
#include <skepu>

float square(float x) { return x * x; }
float add(float a, float b) { return a + b; }

int main()
{
	auto sumsq = skepu::MapReduce(square, add);
	skepu::Vector<float> v(100);
	return (int)sumsq(v);
}
PROGRAM
printf '%s\n' -std=c++17 "-I$2" > "$dir/compile_flags.txt"

fail() { echo "$1" >&2; grep -E "^E|SkePU:" "$dir/log" | head -20 >&2; exit 1; }
"$1" --enable-config=false --check="$dir/program.cpp" > "$dir/log" 2>&1 || fail "the language server reports errors"
grep -q "SkePU: 1 skeleton instances" "$dir/log" || fail "the language server did not find the skeleton instance"
