#Requires -Version 7.3
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$python = (Get-Command python.exe).Source
$prefix = Split-Path $python -Parent
$compiler = (Get-Command g++.exe).Source
$jobs = if ($env:BUILD_JOBS) { $env:BUILD_JOBS } else { 2 }
cmake -S native -B .build/correction -G Ninja `
    "-DCMAKE_CXX_COMPILER=$compiler" "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_PREFIX_PATH=$prefix;$prefix/Library" `
    "-DCMAKE_INSTALL_PREFIX=$PWD/.native" "-DPython3_EXECUTABLE=$python" `
    "-DUPSTREAM_CORRECTION=$PWD/upstream/MotionCorrection" `
    "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"
cmake --build .build/correction --parallel $jobs
cmake --install .build/correction
