# Run from the checkout with the matching nightly's bin directory on PATH.
[CmdletBinding(DefaultParameterSetName='suite')]
param(
    [string]$Backend = 'target\debug\rustc_codegen_forge.dll',
    [Parameter(ParameterSetName='suite')]
    [ValidateSet('Smoke', 'Rust', 'Unwind', 'All')][string]$Suite = 'Smoke',
    [Parameter(Mandatory, ParameterSetName='program')][string[]]$Programs,
    [Parameter(ParameterSetName='program')][ValidateSet('abort', 'unwind')][string]$Panic = 'abort',
    [int[]]$OptLevels = @(0, 3),
    # Defaults to the host of the rustc on PATH: x86_64-pc-windows-gnu or x86_64-pc-windows-msvc.
    [ValidateSet('x86_64-pc-windows-gnu', 'x86_64-pc-windows-msvc')][string]$Target
)
$ErrorActionPreference = 'Stop'
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
$env:RUST_BACKTRACE = '0'
if (!$Target) {
    $Target = (& rustc -vV | Select-String -Pattern '^host: (.+)$').Matches[0].Groups[1].Value
    if ($Target -notin @('x86_64-pc-windows-gnu', 'x86_64-pc-windows-msvc')) { throw "Pass -Target: rustc's host is $Target" }
}
# Forge has no MSVC funclets yet, so panic=unwind is only compared on GNU.
$unwinds = $Target -eq 'x86_64-pc-windows-gnu'
$askedUnwind = if ($PSCmdlet.ParameterSetName -eq 'program') { $Panic -eq 'unwind' } else { $Suite -eq 'Unwind' }
if ($askedUnwind -and !$unwinds) { throw "panic=unwind is not implemented for $Target" }
$dll = (Resolve-Path $Backend).Path
$dir = New-Item -ItemType Directory -Force "target\win64-parity-$([guid]::NewGuid())"

function Compare-Program([string]$source, [string]$strategy) {
    $name = [IO.Path]::GetFileNameWithoutExtension($source)
    $expected = switch ($name) {
        'harness' { 101 }           # Intentionally failing libtest cases.
        'double_panic' { -1073740791 } # Windows fail-fast in the panic runtime.
        default { 0 }
    }
    foreach ($opt in $OptLevels) {
        $outputs = @{}
        $errors = @{}
        foreach ($compiler in @('llvm', 'forge')) {
            $exe = Join-Path $dir "$name.O$opt.$compiler.exe"
            $options = @('--edition=2021', '--target', $Target, "-Cpanic=$strategy", "-Copt-level=$opt")
            if ($opt -eq 3) { $options += "-Cstrip=debuginfo" }
            if ($compiler -eq 'forge') { $options += "-Zcodegen-backend=$dll" }
            $runArgs = ''
            if ($name -eq 'harness') {
                $options += '--test'
                $runArgs = '--test-threads=1'
            }
            & rustc @options $source -o $exe
            if ($LASTEXITCODE -ne 0) { throw "$compiler compile failed for $name O$opt ($LASTEXITCODE)" }

            # Windows PowerShell transcodes native streams. Let cmd copy the bytes.
            & cmd.exe /d /c "`"`"$exe`" $runArgs > `"$exe.stdout`" 2> `"$exe.stderr`"`""
            if ($LASTEXITCODE -ne $expected) { throw "$compiler $name O$opt exited $LASTEXITCODE, expected $expected. See $dir" }
            # The panic hook includes an OS-assigned thread ID in these fixtures.
            if ($name -in @('catch_inlined_cleanup', 'double_panic')) {
                $errors[$compiler] = [IO.File]::ReadAllText("$exe.stderr") -replace '\(\d+\) panicked', '(tid) panicked'
            } else {
                $errors[$compiler] = (Get-FileHash "$exe.stderr").Hash
            }
            if ($name -eq 'harness') {
                $output = [IO.File]::ReadAllText("$exe.stdout")
                $outputs[$compiler] = $output -replace '\(\d+\) panicked', '(tid) panicked' -replace 'finished in [0-9.]+s', 'finished'
            } else {
                $outputs[$compiler] = (Get-FileHash "$exe.stdout").Hash
            }
        }
        if ($outputs.llvm -cne $outputs.forge) { throw "stdout differs for $name O$opt. See $dir" }
        if ($errors.llvm -cne $errors.forge) { throw "stderr differs for $name O$opt. See $dir" }
        Write-Output "$name O$opt $strategy matched (exit $expected)"
    }
}

if (!$unwinds -and $PSCmdlet.ParameterSetName -eq 'suite' -and $Suite -eq 'Smoke') {
    # Without funclets the backend must stop, not compile without cleanup pads.
    $obj = Join-Path $dir 'refused.o'
    & cmd.exe /d /c "rustc --edition=2021 --target $Target -Cpanic=unwind `"-Zcodegen-backend=$dll`" --emit=obj tests\rust\hello.rs -o `"$obj`" 2> `"$obj.stderr`""
    $message = [IO.File]::ReadAllText("$obj.stderr")
    if ($LASTEXITCODE -eq 0 -or $message -notmatch 'panic=unwind .* is not yet implemented for x86_64-pc-windows-msvc') {
        throw "panic=unwind was not refused for ${Target}: $message"
    }
    Write-Output "panic=unwind refused for $Target"
}
if ($PSCmdlet.ParameterSetName -eq 'program' -or $Suite -eq 'Smoke') {
    if (!$Programs) { $Programs = @('hello', 'arith') }
    foreach ($name in $Programs) {
        $source = "tests\rust\$name.rs"
        if (!(Test-Path $source)) { $source = "tests\rust_unwind\$name.rs" }
        Compare-Program $source $Panic
    }
} else {
    if ($Suite -in @('Rust', 'All')) {
        foreach ($file in Get-ChildItem tests\rust\*.rs) { Compare-Program $file.FullName 'abort' }
    }
    if ($Suite -eq 'All' -and !$unwinds) {
        Write-Warning "Skipping the unwind suite: panic=unwind is not implemented for $Target"
    } elseif ($Suite -in @('Unwind', 'All')) {
        foreach ($file in Get-ChildItem tests\rust_unwind\*.rs) { Compare-Program $file.FullName 'unwind' }
    }
}
Remove-Item -Recurse $dir
