param([string]$Backend = 'target\debug\rustc_codegen_forge.dll')
$ErrorActionPreference='Stop'
$env:FORGE_EXPERIMENTAL_WINDOWS='1'
# The dynamic standard library lives alongside rustc's target rlibs.
$env:PATH="$(rustc --print target-libdir);$env:PATH"
$plugin="-Zcodegen-backend=$((Resolve-Path $Backend).Path)"
foreach ($kind in @('rlib','dylib')) {
 $providers = @('forge','llvm')
 if ($kind -eq 'rlib') {$providers += 'whole-program'}
 foreach ($provider in $providers) {
  $dir=New-Item -ItemType Directory -Force "target\mixed-$kind-$provider-$([guid]::NewGuid())"
  $p=@()
  $c=@()
  if ($provider -ne 'llvm') {$p+=$plugin}
  if ($provider -ne 'forge') {$c+=$plugin}
  $ext=if ($kind -eq 'rlib') {'libabi_provider.rlib'} else {'abi_provider.dll'}
  $pref=@()
  if ($kind -eq 'dylib') {$pref+='-Cprefer-dynamic'}
  $previousLto = $env:FORGE_LTO
  try {
   if ($provider -eq 'whole-program') {$env:FORGE_LTO='1'}
   rustc @p @pref --edition=2021 -O "--crate-type=$kind" --crate-name abi_provider tests/windows-x64/abi_provider.rs -o "$dir\$ext"
   if ($LASTEXITCODE) {throw "provider $provider $kind compile"}
   rustc @c @pref --edition=2021 -O --extern "abi_provider=$dir\$ext" tests/windows-x64/abi_consumer.rs -o "$dir\check.exe"
   if ($LASTEXITCODE) {throw "consumer $provider $kind compile"}
  } finally {
   $env:FORGE_LTO=$previousLto
  }
  & "$dir\check.exe"
  if ($LASTEXITCODE) {throw "$provider $kind run $LASTEXITCODE"}
  Write-Output "$provider $kind matched"
  Remove-Item -Recurse $dir
 }
}
