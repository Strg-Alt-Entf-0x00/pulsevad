param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [string]$Target,
    [switch]$RunTarget,
    [string[]]$TargetArguments = @(),
    [switch]$WithWasapi
)

$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false

if ($RunTarget -and [string]::IsNullOrWhiteSpace($Target)) {
    throw "-RunTarget requires -Target."
}

$projectRoot = $PSScriptRoot
$configurationName = $Configuration.ToLowerInvariant()
$buildName = if ($WithWasapi) { "wasapi-$configurationName" } else { $configurationName }
$buildType = if ($WithWasapi) { "CPU_WASAPI" } else { "CPU" }
$buildDirectory = Join-Path $projectRoot ".builds\$buildName"
$logsDirectory = Join-Path $projectRoot ".logs"
New-Item -ItemType Directory -Force $buildDirectory, $logsDirectory | Out-Null

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$configureLog = Join-Path $logsDirectory "${timestamp}_configure_$buildType.log"
$buildStage = if ($Target) { "build-$Target" } else { "build" }
$buildLog = Join-Path $logsDirectory "${timestamp}_${buildStage}_$buildType.log"
$testLog = Join-Path $logsDirectory "${timestamp}_ctest_$buildType.log"

$enableWasapi = if ($WithWasapi) { "ON" } else { "OFF" }
$configureArguments = @(
    "-S", $projectRoot,
    "-B", $buildDirectory,
    "-DCMAKE_BUILD_TYPE=$Configuration",
    "-DBUILD_TESTING=ON",
    "-DPULSEVAD_BUILD_WASAPI_EXAMPLE=$enableWasapi"
)

Write-Output "Configuring $Configuration build..."
& cmake @configureArguments *> $configureLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $configureLog -Tail 80
    throw "CMake configure failed; see $configureLog"
}

Write-Output "Building project..."
$buildArguments = @("--build", $buildDirectory, "--config", $Configuration, "--parallel")
if ($Target) {
    $buildArguments += @("--target", $Target)
}
& cmake @buildArguments *> $buildLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $buildLog -Tail 100
    throw "Build failed; see $buildLog"
}

if (-not $Target) {
    Write-Output "Running CTest..."
    & ctest --test-dir $buildDirectory --build-config $Configuration --output-on-failure *> $testLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $testLog -Tail 100
        throw "CTest failed; see $testLog"
    }
}

if ($RunTarget) {
    $executables = @(Get-ChildItem -LiteralPath $buildDirectory -Filter "$Target.exe" -File -Recurse)
    $expectedExecutables = @($executables | Where-Object {
        $_.FullName -match [regex]::Escape("\$Configuration\")
    })
    if ($expectedExecutables.Count -eq 1) {
        $executable = $expectedExecutables[0]
    } elseif ($executables.Count -eq 1) {
        $executable = $executables[0]
    } else {
        throw "Could not uniquely locate the built executable for target '$Target'."
    }

    $runLog = Join-Path $logsDirectory "${timestamp}_run-${Target}_$buildType.log"
    & $executable.FullName @TargetArguments *> $runLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $runLog -Tail 100
        throw "Target '$Target' failed; see $runLog"
    }
}

Write-Output "Build and requested checks passed."
Write-Output "Logs: $logsDirectory"
