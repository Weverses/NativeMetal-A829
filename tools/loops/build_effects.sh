#!/bin/bash
set -eu
cd "$(dirname "$0")";export TMPDIR=$PWD
xcrun clang++ -arch arm64e -isysroot "$(xcrun -sdk macosx --show-sdk-path)" -std=c++20 -O2 -fno-fast-math -ffp-contract=off -fobjc-arc effects.mm -framework Metal -framework Foundation -o effects
codesign -f -s - --pagesize 4096 --identifier org.unixnu.effects effects
codesign --verify --strict effects
