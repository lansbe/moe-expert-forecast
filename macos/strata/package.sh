#!/bin/sh
set -eu
mac=$(CDPATH='' cd "$(dirname "$0")/.." && pwd -P)
cd "$mac"
stage=$(mktemp -d "$mac/build/kit.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
kit="$stage/Strata-Metal-Mac"
src=build/strata/source
bin=build/strata/bin
mkdir -p "$kit/metal/data" "$kit/licenses"
cp "$bin/strata" "$bin/forecast_stream_test" build/moe-replay build/sample.trace "$kit/"
cp ../models/qwen3.8-flash-next-q6_k_xl.seccf2.bin "$kit/forecaster.bin"
cp strata/strata-forecast strata/Tester.command strata/LIRE-MOI.txt "$kit/"
chmod +x "$kit/strata-forecast" "$kit/Tester.command"
cp -R "$src/engine/metal/kernels" "$kit/metal/kernels"
cp -R "$src/engine/metal/src/engine/msl" "$kit/metal/engine-msl"
cp "$src/engine/include/strata/quant/strata-quant-common.h" "$kit/metal/"
cp "$src/terminal/data/expert-profile.bin" "$src"/terminal/data/draft_vocab*.bin "$kit/metal/data/"
cp ../LICENSE "$kit/licenses/MoE-Forecast.txt"
cp "$src/LICENSE" "$kit/licenses/Strata.txt"
cp build/strata/metal-cpp/LICENSE.txt "$kit/licenses/metal-cpp.txt"
for lib in ggml strata-ggml sfnx stb zstd-dec; do
    cp "$src/engine/third_party/$lib/LICENSE" "$kit/licenses/$lib.txt"
done
for program in strata forecast_stream_test moe-replay; do
    /usr/bin/codesign --verify --strict "$kit/$program"
done
"$kit/strata-forecast" --strata-help > /dev/null 2>&1
/usr/bin/ditto -c -k --norsrc --noextattr --keepParent "$kit" "$stage/Strata-Metal-Mac.zip"
mv "$stage/Strata-Metal-Mac.zip" build/Strata-Metal-Mac.zip
echo "Wrote $mac/build/Strata-Metal-Mac.zip"
