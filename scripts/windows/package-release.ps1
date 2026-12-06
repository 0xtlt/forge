# Prepare the release driver and backend with their detached debug information:
# DWARF `.debug` files for a GNU build, the linker's `.pdb` files for MSVC.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Destination,
    [string]$Release
)
$ErrorActionPreference = 'Stop'
if (!$Release) { $Release = Join-Path $PSScriptRoot '..\..\target\release' }
$releaseDir = (Resolve-Path -LiteralPath $Release).Path
$destinationDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (Test-Path -LiteralPath $destinationDir) { throw "Destination already exists: $destinationDir" }
$names = @('forge.exe', 'rustc_codegen_forge.dll')
# link.exe and lld-link write the debug information of an MSVC build to a PDB
# beside the image, which already points at it: there is nothing to strip, so
# objcopy is only needed for a GNU build. A PDB left behind by an earlier MSVC
# build does not count: the image must carry a CodeView record (`RSDS`) naming it.
function Test-PdbImage([string]$image) {
    $pdb = [System.IO.Path]::ChangeExtension($image, '.pdb')
    if (!(Test-Path -LiteralPath $pdb -PathType Leaf)) { return $false }
    $text = [System.Text.Encoding]::GetEncoding(28591).GetString([System.IO.File]::ReadAllBytes($image))
    $record = $text.IndexOf('RSDS', [System.StringComparison]::Ordinal)
    $record -ge 0 -and $text.IndexOf([System.IO.Path]::GetFileName($pdb), $record, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
}
$msvc = @($names | Where-Object { Test-PdbImage (Join-Path $releaseDir $_) }).Count -eq $names.Count
if (!$msvc) { $objcopy = (Get-Command objcopy -CommandType Application).Source }
$parent = [System.IO.Path]::GetDirectoryName($destinationDir)
$stage = Join-Path $parent ('.forge-package-' + [guid]::NewGuid())
$null = [System.IO.Directory]::CreateDirectory($stage)
try {
    Push-Location -LiteralPath $stage
    try {
        foreach ($name in $names) {
            $source = Join-Path $releaseDir $name
            if ($msvc) {
                Copy-Item -LiteralPath $source -Destination .
                Copy-Item -LiteralPath ([System.IO.Path]::ChangeExtension($source, '.pdb')) -Destination .
                continue
            }
            & $objcopy --only-keep-debug $source "$name.debug"
            if ($LASTEXITCODE) { throw "Cannot extract the symbols from $source" }
            & $objcopy --strip-debug "--add-gnu-debuglink=$name.debug" $source $name
            if ($LASTEXITCODE) { throw "Cannot package $source" }
        }
        $marker = Join-Path $releaseDir 'rustc_codegen_forge.rustc-version'
        if (Test-Path -LiteralPath $marker) { Copy-Item -LiteralPath $marker -Destination . }
    } finally {
        Pop-Location
    }
    [System.IO.Directory]::Move($stage, $destinationDir)
    Write-Output $destinationDir
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
