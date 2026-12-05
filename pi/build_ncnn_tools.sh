#!/bin/bash
# build_ncnn_tools.sh — compile les outils NCNN INT8 (ncnn2table, ncnn2int8) DEPUIS LES SOURCES officielles
# (github.com/Tencent/ncnn) sur la Pi. Sans Vulkan, sans OpenCV (simpleocv). Compilation avec nice.
# Téléchargements : cmake (pip, ~25 Mo) + sources ncnn (git --depth 1, sans sous-modules).
# Durée : ~15-25 min sur la Pi 5. À lancer par l'équipe :  bash ~/grn/build_ncnn_tools.sh
set -e
cd ~/grn
V=~/grn/venv
$V/bin/pip install -q cmake
mkdir -p tools && cd tools
[ -d ncnn ] || git clone --depth 1 https://github.com/Tencent/ncnn.git
du -sh ncnn
cd ncnn && mkdir -p build && cd build
$V/bin/cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=ON \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_PYTHON=OFF \
  -DNCNN_SIMPLEOCV=ON -DNCNN_OPENMP=ON
nice -n 10 ninja -j3 ncnn2table ncnn2int8
ls -la tools/quantize/ncnn2table tools/quantize/ncnn2int8
echo BUILD_OK
