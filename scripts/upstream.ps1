#Requires -Version 7.3
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$revision = 'e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954'
if (-not (Test-Path -LiteralPath upstream)) {
    git init -q upstream
    git -C upstream remote add origin https://github.com/nv-tlabs/kimodo.git
}
if (-not (Test-Path -LiteralPath 'upstream/.git')) {
    throw 'The upstream directory is not a checkout. It has been left untouched.'
}
$PSNativeCommandUseErrorActionPreference = $false
git -C upstream rev-parse --verify --quiet HEAD | Out-Null
$missingHead = $LASTEXITCODE -ne 0
$PSNativeCommandUseErrorActionPreference = $true
if ($missingHead) {
    git -C upstream fetch --depth 1 origin $revision
    git -C upstream checkout -q --detach $revision
}
if ((git -C upstream rev-parse HEAD) -ne $revision -or
    (git --no-optional-locks -C upstream status --porcelain --untracked-files=normal)) {
    throw "Expected a clean nv-tlabs/kimodo checkout at $revision"
}
Write-Output "Kimodo $revision"
