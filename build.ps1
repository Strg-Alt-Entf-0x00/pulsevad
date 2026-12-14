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
$masterLog = Join-Path $logsDirectory "${timestamp}_build.log"
$configureLog = Join-Path $logsDirectory "${timestamp}_configure_$buildType.log"
$buildStage = if ($Target) { "build-$Target" } else { "build" }
$buildLog = Join-Path $logsDirectory "${timestamp}_${buildStage}_$buildType.log"
$testLog = Join-Path $logsDirectory "${timestamp}_ctest_$buildType.log"
$script:BuildStage = "build"
$script:LogWriter = New-Object System.IO.StreamWriter(
    $masterLog, $false, (New-Object System.Text.UTF8Encoding($false)))
$script:LogWriter.AutoFlush = $true

function Write-BuildLog {
    param(
        [string]$Message,
        [string]$Level = "INFO ",
        [string]$Stage = $script:BuildStage
    )

    $now = [DateTimeOffset]::Now
    $line = "[$($now.ToString('yyyy-MM-dd'))] [$($now.ToString('HH:mm:ss.fffzzz'))] " +
        "[$($Level.PadRight(5))] [$Stage] $Message"
    $script:LogWriter.WriteLine($line)
    [Console]::Out.WriteLine($Message)
}

function Repair-StaleCMakeCache {
    param([string[]]$Arguments, [string]$Stage)

    $buildPath = $null
    $sourcePath = $PSScriptRoot
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') { $buildPath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-S') { $sourcePath = $Arguments[$index + 1] }
    }
    if (-not $buildPath) { return }
    $buildPath = [System.IO.Path]::GetFullPath($buildPath).TrimEnd([char[]]@('\', '/'))
    $sourcePath = [System.IO.Path]::GetFullPath($sourcePath).TrimEnd([char[]]@('\', '/'))
    $projectPath = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd([char[]]@('\', '/'))
    if (-not $buildPath.StartsWith($projectPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildPath"
    }
    $cachePath = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { return }
    $cache = Get-Content -LiteralPath $cachePath -ErrorAction Stop
    $sourceEntry = $cache | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cache | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    if (($cachedSource -and [System.IO.Path]::GetFullPath($cachedSource).TrimEnd([char[]]@('\', '/')) -ne $sourcePath) -or
        ($cachedBuild -and [System.IO.Path]::GetFullPath($cachedBuild).TrimEnd([char[]]@('\', '/')) -ne $buildPath)) {
        Write-BuildLog -Message "Stale CMake cache detected; recreating generated build directory '$buildPath'." -Level "WARN " -Stage $Stage
        Remove-Item -LiteralPath $buildPath -Recurse -Force -ErrorAction Stop
    }
}

Write-BuildLog -Message "PulseVAD build started; configuration=$Configuration; wasapi=$WithWasapi; log=$masterLog" -Level "START" -Stage "build"
trap {
    Write-BuildLog -Message $_.Exception.Message -Level "ERROR" -Stage $script:BuildStage
    Write-BuildLog -Message "Build finished with failure [exit=1]" -Level "FAILED" -Stage "build"
    $script:LogWriter.Dispose()
    exit 1
}

$enableWasapi = if ($WithWasapi) { "ON" } else { "OFF" }
$configureArguments = @(
    "-S", $projectRoot,
    "-B", $buildDirectory,
    "-DCMAKE_BUILD_TYPE=$Configuration",
    "-DBUILD_TESTING=ON",
    "-DPULSEVAD_BUILD_WASAPI_EXAMPLE=$enableWasapi"
)

Write-Output "Configuring $Configuration build..."
$script:BuildStage = "cmake"
Repair-StaleCMakeCache -Arguments $configureArguments -Stage "cmake"
Write-BuildLog -Message "Running CMake configure; detailed output: $configureLog" -Stage "cmake"
& cmake @configureArguments *> $configureLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $configureLog -Tail 80
    throw "CMake configure failed; see $configureLog"
}
Write-BuildLog -Message "Configure completed successfully [exit=0]" -Level "SUCCESS" -Stage "cmake"

Write-Output "Building project..."
$script:BuildStage = "compile"
Write-BuildLog -Message "Running CMake build; detailed output: $buildLog" -Stage "compile"
$buildArguments = @("--build", $buildDirectory, "--config", $Configuration, "--parallel")
if ($Target) {
    $buildArguments += @("--target", $Target)
}
& cmake @buildArguments *> $buildLog
if ($LASTEXITCODE -ne 0) {
    Get-Content $buildLog -Tail 100
    throw "Build failed; see $buildLog"
}
Write-BuildLog -Message "Build completed successfully [exit=0]" -Level "SUCCESS" -Stage "compile"

if (-not $Target) {
    Write-Output "Running CTest..."
    $script:BuildStage = "test"
    Write-BuildLog -Message "Running CTest; detailed output: $testLog" -Stage "test"
    & ctest --test-dir $buildDirectory --build-config $Configuration --output-on-failure *> $testLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $testLog -Tail 100
        throw "CTest failed; see $testLog"
    }
    Write-BuildLog -Message "CTest completed successfully [exit=0]" -Level "SUCCESS" -Stage "test"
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
    $script:BuildStage = "run"
    Write-BuildLog -Message "Running target '$Target'; detailed output: $runLog" -Stage "run"
    & $executable.FullName @TargetArguments *> $runLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $runLog -Tail 100
        throw "Target '$Target' failed; see $runLog"
    }
    Write-BuildLog -Message "Target '$Target' completed successfully [exit=0]" -Level "SUCCESS" -Stage "run"
}

Write-BuildLog -Message "Build and requested checks passed." -Level "SUCCESS" -Stage "build"
Write-BuildLog -Message "Logs: $logsDirectory" -Stage "build"
$script:LogWriter.Dispose()
