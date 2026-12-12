#Requires -Version 7.3
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$version = '0.86.0'
$digest = '55da369cbc62518294ac73b182edf7f80ac55d9742e87a90ea6166572d61770c'
if (-not $IsWindows -or [Environment]::Is64BitOperatingSystem -eq $false) {
    throw 'Expected 64-bit Windows.'
}
$tools = New-Item -ItemType Directory -Path '.tools' -Force
if ((Test-Path -LiteralPath '.tools/pixi.exe') -and ((& ./.tools/pixi.exe --version) -eq "pixi $version")) {
    return
}
$archive = Join-Path $tools "pixi-$version-$([Guid]::NewGuid()).zip"
try {
    $uri = "https://github.com/prefix-dev/pixi/releases/download/v$version/pixi-x86_64-pc-windows-msvc.zip"
    Invoke-WebRequest -Uri $uri -OutFile $archive -MaximumRetryCount 3
    if ((Get-FileHash -Path $archive -Algorithm SHA256).Hash -ne $digest) {
        throw 'Pixi SHA-256 mismatch.'
    }
    if (Get-Command bz -ErrorAction SilentlyContinue) {
        bz x -y "-o:$tools" $archive 'pixi.exe'
    } else {
        Expand-Archive -LiteralPath $archive -DestinationPath $tools -Force
    }
    & ./.tools/pixi.exe --version
} finally {
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive }
}
