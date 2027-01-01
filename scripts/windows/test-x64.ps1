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
$script:failures = 0
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
$env:RUST_BACKTRACE = '0'
if (!$Target) {
    $Target = (& rustc -vV | Select-String -Pattern '^host: (.+)$').Matches[0].Groups[1].Value
    if ($Target -notin @('x86_64-pc-windows-gnu', 'x86_64-pc-windows-msvc')) { throw "Pass -Target: rustc's host is $Target" }
}
$dll = (Resolve-Path $Backend).Path
$dir = New-Item -ItemType Directory -Force "target\win64-parity-$([guid]::NewGuid())"

function Compare-Program([string]$source, [string]$strategy) {
    $name = [IO.Path]::GetFileNameWithoutExtension($source)
    $expected = switch ($name) {
        'harness' { 101 }           # Intentionally failing libtest cases.
        { $_ -in @('double_panic', 'extern_c_abort', 'extern_c_abort_bare') } { -1073740791 } # Windows fail-fast in the panic runtime.
        default { 0 }
    }
    foreach ($opt in $OptLevels) {
        try {
            Compare-AtLevel $source $strategy $name $expected $opt
        } catch {
            Write-Output "FAIL  $name O$opt $strategy - $($_.Exception.Message)"
            $script:failures++
        }
    }
}

function Compare-AtLevel([string]$source, [string]$strategy, [string]$name, [int]$expected, [int]$opt) {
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

# Each library emits its own panic type descriptor. Both objects must
# agree on the weak default when link.exe brings them into the same image.
function Test-CatchUnwindCrates {
    $src = 'tests/windows-x64/catch_unwind'
    $options = @('--edition=2021', '--target', $Target, '-Cpanic=unwind', '-Copt-level=0', "-Zcodegen-backend=$dll")
    $externs = @()
    foreach ($crate in @('a', 'b')) {
        $lib = Join-Path $dir "lib$crate.rlib"
        & rustc @options --crate-type=rlib "$src/$crate.rs" -o $lib
        if ($LASTEXITCODE) { throw "catch_unwind library $crate failed to compile" }
        $externs += @('--extern', "$crate=$lib")
    }
    $exe = Join-Path $dir 'catch_unwind_crates.exe'
    & rustc @options @externs "$src/app.rs" -o $exe
    if ($LASTEXITCODE) { throw 'catch_unwind crates failed to link' }
    $output = & $exe
    if ($LASTEXITCODE -or $output -cne 'true true') { throw "catch_unwind crates exited $LASTEXITCODE with '$output'" }
    Write-Output 'catch_unwind across crates passed'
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
    if ($Suite -in @('Unwind', 'All')) {
        if ($Target -eq 'x86_64-pc-windows-msvc') {
            try { Test-CatchUnwindCrates } catch {
                Write-Output "FAIL  catch_unwind_crates - $($_.Exception.Message)"
                $script:failures++
            }
        }
        foreach ($file in Get-ChildItem tests\rust_unwind\*.rs) { Compare-Program $file.FullName 'unwind' }
    }
}
if ($script:failures) { throw "$script:failures comparisons failed. See $dir" }
Remove-Item -Recurse $dir
