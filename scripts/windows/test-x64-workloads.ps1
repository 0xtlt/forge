# Check the build and install workloads from bench/cargo_vs_forge.py on Windows x64.
param(
    [string]$Backend = 'target\debug\rustc_codegen_forge.dll',
    [string]$Frontend = 'target\debug\forge.exe',
    [string]$Toolchain = $env:RUSTUP_TOOLCHAIN,
    # Defaults to the host of the rustc on PATH: x86_64-pc-windows-gnu or x86_64-pc-windows-msvc.
    [ValidateSet('x86_64-pc-windows-gnu', 'x86_64-pc-windows-msvc')][string]$Target
)
$ErrorActionPreference = 'Stop'
foreach ($key in @('RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER')) {
    Remove-Item "Env:$key" -ErrorAction SilentlyContinue
}
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
$env:FORGE_BACKEND = (Resolve-Path $Backend).Path
$forge = (Resolve-Path $Frontend).Path
$dir = New-Item -ItemType Directory -Force "target\win64-workloads-$([guid]::NewGuid())"
$env:FORGE_STORE = "$dir\store"
if (!$Target) {
    $Target = (& rustc -vV | Select-String -Pattern '^host: (.+)$').Matches[0].Groups[1].Value
    if ($Target -notin @('x86_64-pc-windows-gnu', 'x86_64-pc-windows-msvc')) { throw "Pass -Target: rustc's host is $Target" }
}
$triple = $Target
# Forge has no MSVC funclets yet and would leave an unwinding build to LLVM:
# build both sides with panic=abort so the comparison covers Forge's code.
if ($triple -eq 'x86_64-pc-windows-msvc') { $env:CARGO_PROFILE_RELEASE_PANIC = 'abort' }
$inputFile = (Resolve-Path 'crates\forge-x86_64\src\emit.rs').Path
$selection = @()
if ($Toolchain) { $selection += "+$Toolchain" }

function Run-Workload([string]$exe, [string]$name, [string]$label) {
    $stdout = "$dir\$name-$label.stdout"
    $inputArg = if ($name -eq 'synbench') { "`"$inputFile`"" } else { '' }
    & cmd.exe /d /c "`"`"$exe`" $inputArg > `"$stdout`"`""
    if ($LASTEXITCODE) { throw "$exe exited $LASTEXITCODE" }
    return (Get-FileHash $stdout).Hash
}

foreach ($name in @('synbench', 'realworld')) {
    $project = if ($name -eq 'synbench') { 'bench\compile\synbench' } else { 'bench\realworld' }
    $outputs = @{}
    foreach ($compiler in @('cargo', 'forge')) {
        $env:CARGO_TARGET_DIR = "$dir\$name-$compiler"
        $buildArgs = @('build', '--release', '--target', $triple, '--manifest-path', "$project\Cargo.toml", '-j', '16')
        if ($compiler -eq 'cargo') { & cargo @buildArgs } else { & $forge @selection @buildArgs }
        if ($LASTEXITCODE) { throw "$compiler build failed for $name" }
        $outputs[$compiler] = Run-Workload "$env:CARGO_TARGET_DIR\$triple\release\$name.exe" $name $compiler
        if ($name -eq 'realworld') {
            $installArgs = @('install', '--path', $project, '--target', $triple, '--root', "$dir\installed-$compiler", '-j', '16')
            if ($compiler -eq 'cargo') { & cargo @installArgs } else { & $forge @selection @installArgs }
            if ($LASTEXITCODE) { throw "$compiler install failed for $name" }
            $installed = Run-Workload "$dir\installed-$compiler\bin\$name.exe" $name "installed-$compiler"
            if ($installed -ne $outputs[$compiler]) { throw "$compiler installed output differs for $name. See $dir" }
        }
    }
    if ($outputs.cargo -ne $outputs.forge) { throw "$name output differs. See $dir" }
    Write-Output "$name matched"
}
Remove-Item -Recurse $dir
