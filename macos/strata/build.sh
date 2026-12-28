#!/bin/sh
# Optional. Only this target downloads Strata and Apple's C++ headers.
set -eu
mac=$(CDPATH='' cd "$(dirname "$0")/.." && pwd -P)
rev=464a7bde8c67caf98a65a971fa8bc9856720941c
origin=https://github.com/Niko1221/Strata.git
url=https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip
digest=4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4
root="$mac/build/strata"
src="$root/source"
out="$root/bin"
file="$root/metal-cpp.zip"
patch="$mac/strata/strata.patch"

fail() { echo "$*" >&2; exit 1; }
[ "$(uname -s)/$(uname -m)" = Darwin/arm64 ] || fail "Requires an Apple Silicon Mac."
command -v cmake >/dev/null || fail "CMake 3.24 or newer is required for the optional engine."
mkdir -p "$root"
if [ ! -f "$file" ]; then
    curl -qfsSL --proto '=https' --proto-redir '=https' --retry 2 "$url" -o "$file.part"
    echo "$digest  $file.part" | shasum -a 256 -c -
    mv "$file.part" "$file"
fi
echo "$digest  $file" | shasum -a 256 -c -
unzip -qo "$file" 'metal-cpp/*' -d "$root"
source_git() { git -C "$src" -c core.hooksPath=/dev/null "$@"; }
if [ ! -d "$src/.git" ]; then
    git -c core.hooksPath=/dev/null init -q "$src"
    source_git remote add origin "$origin"
    source_git config remote.origin.promisor true
    source_git config remote.origin.partialclonefilter blob:none
fi
[ "$(source_git remote get-url origin)" = "$origin" ] || fail "Unexpected Strata remote."
if ! source_git rev-parse --verify HEAD >/dev/null 2>&1; then
    source_git sparse-checkout init --cone
    source_git sparse-checkout set engine/metal engine/src engine/include engine/cmake \
        engine/third_party engine/tests/quant terminal/data terminal/ref/tqp
    source_git fetch --no-tags --no-recurse-submodules --filter=blob:none --depth=1 origin "$rev"
    source_git checkout --detach "$rev"
fi
[ "$(source_git rev-parse HEAD)" = "$rev" ] || fail "Unexpected Strata revision in $src."
if source_git apply --check --reverse "$patch" 2>/dev/null; then
    echo "Mac forecast adapter already applied."
else
    source_git apply --check "$patch"
    source_git apply "$patch"
fi
cmake -S "$src/engine/metal" -B "$out" -DCMAKE_BUILD_TYPE=Release \
    -DMETAL_CPP_DIR="$root/metal-cpp" -DMOE_FORECAST_DIR="$mac"
cmake --build "$out" --target strata forecast_stream_test --parallel "${JOBS:-4}"
ctest --test-dir "$out" -R '^forecast_stream$' --timeout 90 --output-on-failure
echo "Strata Metal ready at $out/strata"
