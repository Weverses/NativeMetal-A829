#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR=$PWD
xcrun clang++ -arch arm64e -isysroot "$(xcrun -sdk macosx --show-sdk-path)" -std=c++20 -O2 -fobjc-arc alias.mm \
  -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -o alias-test
codesign -f -s - --pagesize 4096 --identifier org.unixnu.alias-test alias-test
codesign --verify --strict alias-test
