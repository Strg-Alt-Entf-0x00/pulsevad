[CmdletBinding()]
param(
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [ValidateSet("x86", "x64", "arm64")]
    [string]$Architecture,
    [string]$Generator,
    [string]$Target,
    [switch]$RunTarget,
    [string[]]$TargetArguments = @(),
    [Alias('WithWasapi')]
    [switch]$WithWasapiManualTest,
    [switch]$Benchmarks
)

$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false

if ($RunTarget -and [string]::IsNullOrWhiteSpace($Target)) {
    throw "-RunTarget requires -Target."
}

function Get-HostArchitecture {
    $detected = $env:PROCESSOR_ARCHITEW6432
    if (-not $detected) { $detected = $env:PROCESSOR_ARCHITECTURE }
    if (-not $detected) {
        $detected = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    }
    switch -Regex ($detected.ToLowerInvariant()) {
        '^(arm64|aarch64)$' { return 'arm64' }
        '^(amd64|x64|x86_64)$' { return 'x64' }
        '^(x86|i[3-6]86)$' { return 'x86' }
        default { throw "Unsupported host architecture: $detected" }
    }
}

$projectRoot = $PSScriptRoot
$hostArchitecture = Get-HostArchitecture
$isWindowsHost = $env:OS -eq 'Windows_NT'
if (-not $Architecture) {
    $Architecture = $hostArchitecture
}
$Architecture = $Architecture.ToLowerInvariant()
if (-not $Generator -and $isWindowsHost) {
    $Generator = 'Visual Studio 17 2022'
}

$generatorArguments = @()
if ($Generator) {
    $generatorArguments += @('-G', $Generator)
}
if ($isWindowsHost -and $Generator -like 'Visual Studio*') {
    $visualStudioArchitecture = switch ($Architecture) {
        'x86' { 'Win32' }
        'x64' { 'x64' }
        'arm64' { 'ARM64' }
    }
    $generatorArguments += @('-A', $visualStudioArchitecture)
} elseif ($Architecture -ne $hostArchitecture) {
    throw "Generator '$Generator' cannot target $Architecture from a $hostArchitecture host."
}

$isMultiConfig = ($Generator -like 'Visual Studio*' -or $Generator -like '*Multi-Config*')
$buildFolder = "$Configuration-$Architecture"
if ($WithWasapiManualTest) {
    $buildFolder = "$buildFolder-wasapi"
}
$buildDirectory = Join-Path (Join-Path $projectRoot '.builds') $buildFolder
$installDirectory = Join-Path (Join-Path $projectRoot '.dist') $buildFolder
$logsDirectory = Join-Path $projectRoot '.logs'
New-Item -ItemType Directory -Force $buildDirectory, $installDirectory, $logsDirectory | Out-Null

$buildTag = "${Configuration}_${Architecture}"
if ($WithWasapiManualTest) {
    $buildTag = "${buildTag}_WASAPI"
}
$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$masterLog = Join-Path $logsDirectory "${timestamp}_${buildTag}_build.log"
$collision = 1
while (Test-Path -LiteralPath $masterLog) {
    $masterLog = Join-Path $logsDirectory ("{0}_{1}_build_{2:D2}.log" -f $timestamp, $buildTag, $collision)
    $collision++
}
$configureLog = Join-Path $logsDirectory "${timestamp}_configure_${buildTag}.log"
$buildStage = if ($Target) { "build-$Target" } else { "build" }
$buildLog = Join-Path $logsDirectory "${timestamp}_${buildStage}_${buildTag}.log"
$testLog = Join-Path $logsDirectory "${timestamp}_ctest_${buildTag}.log"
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
    $requestedGenerator = $null
    $requestedPlatform = $null
    for ($index = 0; $index -lt ($Arguments.Count - 1); $index++) {
        if ($Arguments[$index] -ieq '-B') { $buildPath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-S') { $sourcePath = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-G') { $requestedGenerator = $Arguments[$index + 1] }
        elseif ($Arguments[$index] -ieq '-A') { $requestedPlatform = $Arguments[$index + 1] }
    }
    if (-not $buildPath) { return }
    $buildPath = [System.IO.Path]::GetFullPath($buildPath).TrimEnd([char[]]@('\', '/'))
    $sourcePath = [System.IO.Path]::GetFullPath($sourcePath).TrimEnd([char[]]@('\', '/'))
    $projectPath = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd([char[]]@('\', '/'))
    $projectPrefix = $projectPath + [System.IO.Path]::DirectorySeparatorChar
    if (-not $buildPath.StartsWith($projectPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to repair CMake cache outside the project: $buildPath"
    }
    $cachePath = Join-Path $buildPath 'CMakeCache.txt'
    if (-not (Test-Path -LiteralPath $cachePath -PathType Leaf)) { return }
    $cache = Get-Content -LiteralPath $cachePath -ErrorAction Stop
    $sourceEntry = $cache | Where-Object { $_ -match '^CMAKE_HOME_DIRECTORY:INTERNAL=' } | Select-Object -First 1
    $buildEntry = $cache | Where-Object { $_ -match '^CMAKE_CACHEFILE_DIR:INTERNAL=' } | Select-Object -First 1
    $generatorEntry = $cache | Where-Object { $_ -match '^CMAKE_GENERATOR:INTERNAL=' } | Select-Object -First 1
    $platformEntry = $cache | Where-Object { $_ -match '^CMAKE_GENERATOR_PLATFORM:INTERNAL=' } | Select-Object -First 1
    $cachedSource = if ($sourceEntry) { $sourceEntry -replace '^CMAKE_HOME_DIRECTORY:INTERNAL=', '' } else { '' }
    $cachedBuild = if ($buildEntry) { $buildEntry -replace '^CMAKE_CACHEFILE_DIR:INTERNAL=', '' } else { '' }
    $cachedGenerator = if ($generatorEntry) { $generatorEntry -replace '^CMAKE_GENERATOR:INTERNAL=', '' } else { '' }
    $cachedPlatform = if ($platformEntry) { $platformEntry -replace '^CMAKE_GENERATOR_PLATFORM:INTERNAL=', '' } else { '' }
    $sourceMismatch = $cachedSource -and -not [string]::Equals(
        [System.IO.Path]::GetFullPath($cachedSource).TrimEnd([char[]]@('\', '/')),
        $sourcePath, [StringComparison]::OrdinalIgnoreCase)
    $buildMismatch = $cachedBuild -and -not [string]::Equals(
        [System.IO.Path]::GetFullPath($cachedBuild).TrimEnd([char[]]@('\', '/')),
        $buildPath, [StringComparison]::OrdinalIgnoreCase)
    $generatorMismatch = $requestedGenerator -and $cachedGenerator -and -not [string]::Equals(
        $cachedGenerator, $requestedGenerator, [StringComparison]::OrdinalIgnoreCase)
    $platformMismatch = $requestedPlatform -and $cachedPlatform -and -not [string]::Equals(
        $cachedPlatform, $requestedPlatform, [StringComparison]::OrdinalIgnoreCase)
    if ($sourceMismatch -or $buildMismatch -or $generatorMismatch -or $platformMismatch) {
        Write-BuildLog -Message "Stale CMake cache detected; recreating generated build directory '$buildPath'." -Level "WARN " -Stage $Stage
        Remove-Item -LiteralPath $buildPath -Recurse -Force -ErrorAction Stop
    }
}

Write-BuildLog -Message "PulseVAD build started; configuration=$Configuration; architecture=$Architecture; wasapi_manual_test=$WithWasapiManualTest; benchmarks=$Benchmarks; log=$masterLog" -Level "START" -Stage "build"
trap {
    Write-BuildLog -Message $_.Exception.Message -Level "ERROR" -Stage $script:BuildStage
    Write-BuildLog -Message "Build finished with failure [exit=1]" -Level "FAILED" -Stage "build"
    $script:LogWriter.Dispose()
    exit 1
}

$enableWasapi = if ($WithWasapiManualTest) { "ON" } else { "OFF" }
$enableBenchmarks = if ($Benchmarks) { "ON" } else { "OFF" }
$configureArguments = $generatorArguments + @(
    "-S", $projectRoot,
    "-B", $buildDirectory,
    "-DPULSEVAD_ARCHITECTURE=$Architecture",
    "-DBUILD_TESTING=ON",
    "-DPULSEVAD_BUILD_EXAMPLES=ON",
    "-DPULSEVAD_BUILD_WASAPI_MANUAL_TEST=$enableWasapi",
    "-DPULSEVAD_BUILD_BENCHMARKS=$enableBenchmarks",
    "-DCMAKE_INSTALL_PREFIX=$installDirectory"
)
if (-not $isMultiConfig) {
    $configureArguments += "-DCMAKE_BUILD_TYPE=$Configuration"
}

Write-Output "Configuring $Configuration-$Architecture build..."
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

$canRunTests = $true
if ($isWindowsHost) {
    if ($hostArchitecture -eq 'x64') {
        $canRunTests = $Architecture -in @('x86', 'x64')
    } elseif ($hostArchitecture -eq 'x86') {
        $canRunTests = $Architecture -eq 'x86'
    } elseif ($hostArchitecture -eq 'arm64') {
        $canRunTests = $Architecture -in @('x86', 'x64', 'arm64')
    }
} else {
    $canRunTests = $Architecture -eq $hostArchitecture
}

if (-not $Target) {
    if ($canRunTests) {
        Write-Output "Running CTest..."
        $script:BuildStage = "test"
        Write-BuildLog -Message "Running CTest; detailed output: $testLog" -Stage "test"
        & ctest --test-dir $buildDirectory -C $Configuration --output-on-failure *> $testLog
        if ($LASTEXITCODE -ne 0) {
            Get-Content $testLog -Tail 100
            throw "CTest failed; see $testLog"
        }
        Write-BuildLog -Message "CTest completed successfully [exit=0]" -Level "SUCCESS" -Stage "test"
    } else {
        Write-BuildLog -Message "Skipping test execution: $Architecture binaries cannot run on the $hostArchitecture host." -Level "WARN " -Stage "test"
    }

    $script:BuildStage = "install"
    $installLog = Join-Path $logsDirectory "${timestamp}_install_${buildTag}.log"
    Write-BuildLog -Message "Installing package; detailed output: $installLog" -Stage "install"
    & cmake --install $buildDirectory --config $Configuration --prefix $installDirectory *> $installLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $installLog -Tail 100
        throw "Installation failed; see $installLog"
    }

    $consumerDirectory = Join-Path $buildDirectory 'package-consumer'
    $consumerConfigureLog = Join-Path $logsDirectory "${timestamp}_package-consumer-configure_${buildTag}.log"
    $consumerBuildLog = Join-Path $logsDirectory "${timestamp}_package-consumer-build_${buildTag}.log"
    $consumerTestLog = Join-Path $logsDirectory "${timestamp}_package-consumer-test_${buildTag}.log"
    $script:BuildStage = "package-test"
    $consumerConfigureArgs = $generatorArguments + @(
        "-S", (Join-Path $projectRoot 'tests\package-consumer'),
        "-B", $consumerDirectory,
        "-DCMAKE_PREFIX_PATH=$installDirectory"
    )
    if (-not $isMultiConfig) {
        $consumerConfigureArgs += "-DCMAKE_BUILD_TYPE=$Configuration"
    }
    Repair-StaleCMakeCache -Arguments $consumerConfigureArgs -Stage "package-test"
    Write-BuildLog -Message "Configuring installed-package consumer; detailed output: $consumerConfigureLog" -Stage "package-test"
    & cmake @consumerConfigureArgs *> $consumerConfigureLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerConfigureLog -Tail 100
        throw "Installed-package consumer configuration failed; see $consumerConfigureLog"
    }
    Write-BuildLog -Message "Building installed-package consumer; detailed output: $consumerBuildLog" -Stage "package-test"
    & cmake --build $consumerDirectory --config $Configuration --parallel *> $consumerBuildLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $consumerBuildLog -Tail 100
        throw "Installed-package consumer build failed; see $consumerBuildLog"
    }
    if ($canRunTests) {
        Write-BuildLog -Message "Running installed-package consumer; detailed output: $consumerTestLog" -Stage "package-test"
        & ctest --test-dir $consumerDirectory -C $Configuration --output-on-failure *> $consumerTestLog
        if ($LASTEXITCODE -ne 0) {
            Get-Content $consumerTestLog -Tail 100
            throw "Installed-package consumer test failed; see $consumerTestLog"
        }
    } else {
        Write-BuildLog -Message "Skipping package-consumer execution: $Architecture binaries cannot run on the $hostArchitecture host." -Level "WARN " -Stage "package-test"
    }

    $script:BuildStage = "package"
    $packageLog = Join-Path $logsDirectory "${timestamp}_package_${buildTag}.log"
    Write-BuildLog -Message "Creating ZIP package; detailed output: $packageLog" -Stage "package"
    & cpack --config (Join-Path $buildDirectory 'CPackConfig.cmake') -G ZIP -C $Configuration -B $installDirectory *> $packageLog
    if ($LASTEXITCODE -ne 0) {
        Get-Content $packageLog -Tail 100
        throw "Package creation failed; see $packageLog"
    }
    $packageStageDirectory = Join-Path $installDirectory '_CPack_Packages'
    if (Test-Path -LiteralPath $packageStageDirectory -PathType Container) {
        Remove-Item -LiteralPath $packageStageDirectory -Recurse -Force -ErrorAction Stop
    }
    Write-BuildLog -Message "Installed package and ZIP archive created in $installDirectory" -Level "SUCCESS" -Stage "package"
}

if ($RunTarget) {
    if (-not $canRunTests) {
        throw "Target '$Target' built for $Architecture cannot run on the $hostArchitecture host."
    }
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

    $runLog = Join-Path $logsDirectory "${timestamp}_run-${Target}_${buildTag}.log"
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
