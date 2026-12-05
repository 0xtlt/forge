# A static with #[link_section] must not be miscompiled on Windows: Forge does
# not place it in the named section yet, so it has to refuse the crate (which
# `forge` then compiles with LLVM) instead of dropping a CRT registration.
param([string]$Backend = 'target\debug\rustc_codegen_forge.dll')
$ErrorActionPreference = 'Stop'
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
$dll = (Resolve-Path $Backend).Path
$dir = New-Item -ItemType Directory -Force "target\win64-link-section-$([guid]::NewGuid())"
$source = 'tests\windows-x64\crt_initializer.rs'
$options = @('--edition=2024', '-Cpanic=abort', '-O')

& rustc @options $source -o "$dir\llvm.exe"
if ($LASTEXITCODE) { throw "LLVM compile failed ($LASTEXITCODE)" }
& "$dir\llvm.exe"
if ($LASTEXITCODE) { throw "LLVM did not run the .CRT`$XCU constructor ($LASTEXITCODE)" }

$out = & rustc @options "-Zcodegen-backend=$dll" $source -o "$dir\forge.exe" 2>&1 | Out-String
if (!$LASTEXITCODE) {
    # Should Forge learn named sections, the program must behave like LLVM's.
    & "$dir\forge.exe"
    if ($LASTEXITCODE) { throw "Forge compiled the crate but dropped its .CRT`$XCU constructor" }
} elseif ($out -notmatch 'rustc_codegen_forge' -or $out -notmatch 'link_section') {
    throw "Forge failed without naming the unsupported #[link_section]:`n$out"
}
Write-Output 'link_section static matched or was left to LLVM'
Remove-Item -Recurse $dir
