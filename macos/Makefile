CXX := /usr/bin/clang++
TARGET := -arch arm64 -mmacosx-version-min=15.0
CXXFLAGS := $(TARGET) -std=c++20 -DACCELERATE_NEW_LAPACK -Iinclude -Wall -Wextra -O3 -fPIC
LDLIBS := -framework Accelerate -framework Foundation -framework Metal -framework MetalPerformanceShaders
CORE := build/Forecast.o build/Metal.o
MODEL := ../models/qwen3.8-flash-next-q6_k_xl.seccf2.bin
SAMPLE := ../data/sample_trace.npz

.PHONY: all lib clean
all: lib cli
lib: build/libMoEForecast.dylib

build:
	mkdir -p build
build/Forecast.o: src/Forecast.cpp src/Network.hpp include/Forecast.h | build
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/Metal.o: src/Metal.mm src/Network.hpp include/Forecast.h | build
	$(CXX) $(CXXFLAGS) -fobjc-arc -c $< -o $@
build/libMoEForecast.dylib: $(CORE)
	$(CXX) $(TARGET) -dynamiclib $^ $(LDLIBS) -o $@
.PHONY: cli run sample
cli: build/moe-replay sample
sample: build/sample.trace
build/sample.trace: pack_sample.py $(SAMPLE) | build
	/usr/bin/python3 -I -S pack_sample.py $(SAMPLE) $@
build/Replay.o: src/Replay.cpp src/Network.hpp include/Replay.h include/Forecast.h include/Policy.hpp include/Sample.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@
build/moe-replay: src/main.cpp build/Replay.o $(CORE)
	$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o $@
run: cli
	build/moe-replay $(MODEL) build/sample.trace
clean:
	rm -rf build

SWIFT := /usr/bin/swiftc -O -target arm64-apple-macos15.0 -parse-as-library
UI := app/Palette.swift app/Glyph.swift app/Session.swift app/Chart.swift app/Dashboard.swift
LINK := -import-objc-header include/Replay.h build/Replay.o $(CORE) -lc++ $(LDLIBS)
APP := build/MoE Forecast.app
.PHONY: app preview
build/MoEForecast: $(UI) app/MacApp.swift build/Replay.o $(CORE)
	$(SWIFT) $(UI) app/MacApp.swift $(LINK) -o $@
build/Forecast.icns: tools/Icon.swift app/Palette.swift app/Glyph.swift | build
	$(SWIFT) $^ -o build/make-icon
	mkdir -p build/Forecast.iconset
	build/make-icon build/Forecast.iconset
	/usr/bin/iconutil -c icns build/Forecast.iconset -o $@
app: build/MoEForecast build/Forecast.icns build/sample.trace $(MODEL) app/Info.plist
	mkdir -p "$(APP)/Contents/MacOS" "$(APP)/Contents/Resources"
	cp build/MoEForecast "$(APP)/Contents/MacOS/"
	cp app/Info.plist "$(APP)/Contents/"
	cp build/Forecast.icns build/sample.trace ../LICENSE "$(APP)/Contents/Resources/"
	cp $(MODEL) "$(APP)/Contents/Resources/forecaster.bin"
	/usr/bin/codesign --force --sign - --timestamp=none "$(APP)"
	/usr/bin/codesign --verify --strict "$(APP)"
build/render: $(UI) tests/Render.swift build/Replay.o $(CORE)
	$(SWIFT) $(UI) tests/Render.swift $(LINK) -o $@
preview: app build/render
	build/render "$(APP)/Contents/Resources" build/preview

.PHONY: strata strata-test
strata:
	sh strata/build.sh
strata-test: strata sample
	cd build/strata/bin && ./forecast_stream_test "../../../$(MODEL)" ../../sample.trace ../source/terminal/data/expert-profile.bin

.PHONY: test
test: all preview
	/usr/bin/python3 -I -S tests/replay.py -v

.PHONY: kit
kit: cli strata-test
	sh strata/package.sh
