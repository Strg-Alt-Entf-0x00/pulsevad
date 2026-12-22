[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [string]$CorpusDirectory,
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',
    [ValidateSet('x86', 'x64', 'arm64')]
    [string]$Architecture,
    [ValidateRange(1, 10000)]
    [int]$Repeats = 500,
    [ValidateRange(0, 10000)]
    [int]$Warmups = 20,
    [string]$OutputPath,
    [string]$BuildDirectory
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Architecture) {
    $detected = $env:PROCESSOR_ARCHITEW6432
    if (-not $detected) { $detected = $env:PROCESSOR_ARCHITECTURE }
    if (-not $detected) {
        $detected = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    }
    switch -Regex ($detected.ToLowerInvariant()) {
        '^(arm64|aarch64)$' { $Architecture = 'arm64' }
        '^(amd64|x64|x86_64)$' { $Architecture = 'x64' }
        '^(x86|i[3-6]86)$' { $Architecture = 'x86' }
        default { throw "Unsupported host architecture: $detected" }
    }
}
$Architecture = $Architecture.ToLowerInvariant()
$resolvedOutputPath = $null
if ($OutputPath) {
    $resolvedOutputPath = if ([System.IO.Path]::IsPathRooted($OutputPath)) {
        $OutputPath
    } else {
        Join-Path $projectRoot $OutputPath
    }
    if (Test-Path -LiteralPath $resolvedOutputPath) {
        throw "Refusing to overwrite benchmark report: $resolvedOutputPath"
    }
}
$resolvedModel = (Resolve-Path -LiteralPath $ModelPath -ErrorAction Stop).Path
$modelSha256 = (Get-FileHash -LiteralPath $resolvedModel -Algorithm SHA256 -ErrorAction Stop).Hash
$buildDirectory = if ($BuildDirectory) {
    (Resolve-Path -LiteralPath $BuildDirectory -ErrorAction Stop).Path
} else {
    Join-Path $projectRoot (Join-Path '.builds' "$Configuration-$Architecture")
}
$projectPrefix = [System.IO.Path]::GetFullPath($projectRoot).TrimEnd([char[]]@('\', '/')) +
    [System.IO.Path]::DirectorySeparatorChar
if (-not [System.IO.Path]::GetFullPath($buildDirectory).StartsWith(
    $projectPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'BuildDirectory must be inside the project directory.'
}
if (-not (Test-Path -LiteralPath $buildDirectory -PathType Container)) {
    throw 'Build benchmarks first with .\build.ps1 -Benchmarks.'
}

$resolvedCorpus = $null
$corpusManifestSha256 = $null
$corpusFileCount = 0
$corpusBytes = [long]0
if ($CorpusDirectory) {
    $resolvedCorpus = (Resolve-Path -LiteralPath $CorpusDirectory -ErrorAction Stop).Path
    $corpusFiles = @(Get-ChildItem -LiteralPath $resolvedCorpus -Filter '*.wav' -File -Recurse |
        Where-Object { $_.Extension -ceq '.wav' } |
        Sort-Object -Property FullName)
    if ($corpusFiles.Count -eq 0) {
        throw 'The supplied corpus contains no WAV files.'
    }
    $manifestEntries = @(
        foreach ($file in $corpusFiles) {
            $relativePath = ($file.FullName.Substring($resolvedCorpus.Length).TrimStart('\', '/') -replace '\\', '/')
            $fileHash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256 -ErrorAction Stop).Hash
            $corpusBytes += $file.Length
            "$relativePath`t$fileHash"
        }
    )
    [Array]::Sort($manifestEntries, [StringComparer]::Ordinal)
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $manifestBytes = [System.Text.Encoding]::UTF8.GetBytes([string]::Join("`n", $manifestEntries))
        $corpusManifestSha256 = [BitConverter]::ToString($sha256.ComputeHash($manifestBytes)).Replace('-', '')
    } finally {
        $sha256.Dispose()
    }
    $corpusFileCount = $corpusFiles.Count
}

$executables = @(Get-ChildItem -LiteralPath $buildDirectory `
    -Filter 'pulsevad-benchmark.exe' -File -Recurse)
$configurationExecutables = @($executables | Where-Object {
    $_.FullName -match [regex]::Escape("\$Configuration\")
})
if ($configurationExecutables.Count -eq 1) {
    $executable = $configurationExecutables[0]
} elseif ($executables.Count -eq 1) {
    $executable = $executables[0]
} else {
    throw 'Could not uniquely locate the benchmark executable; build the selected configuration first.'
}

$arguments = @(
    '--model', $resolvedModel,
    '--repeats', $Repeats,
    '--warmups', $Warmups
)
if ($CorpusDirectory) {
    $arguments += @('--corpus-dir', $resolvedCorpus)
}
if ($resolvedOutputPath) {
    $arguments += @('--output', $resolvedOutputPath)
}

Push-Location $projectRoot
try {
    $benchmarkOutput = @(& $executable.FullName @arguments)
    $exitCode = $LASTEXITCODE
    $benchmarkOutput | ForEach-Object { Write-Output $_ }
    if ($exitCode -ne 0) {
        throw "PulseVAD benchmark failed with exit code $exitCode."
    }

    $reportLine = $benchmarkOutput | Where-Object { $_ -match '^JSON report:\s*(.+)$' } |
        Select-Object -Last 1
    if (-not $reportLine -or $reportLine -notmatch '^JSON report:\s*(.+)$') {
        throw 'PulseVAD benchmark succeeded without reporting its JSON output path.'
    }
    $reportPath = $Matches[1].Trim().Trim('"')
    $report = Get-Content -LiteralPath $reportPath -Raw -ErrorAction Stop | ConvertFrom-Json
    $report.inputs | Add-Member -MemberType NoteProperty -Name model_sha256 `
        -Value $modelSha256 -Force
    if ($resolvedCorpus) {
        $report.inputs | Add-Member -MemberType NoteProperty -Name corpus_manifest_sha256 `
            -Value $corpusManifestSha256 -Force
        $report.inputs | Add-Member -MemberType NoteProperty -Name corpus_files `
            -Value $corpusFileCount -Force
        $report.inputs | Add-Member -MemberType NoteProperty -Name corpus_total_bytes `
            -Value $corpusBytes -Force
    }

    $cpuModel = if ($env:PROCESSOR_IDENTIFIER) { $env:PROCESSOR_IDENTIFIER } else { 'unavailable' }
    $osVersion = [Environment]::OSVersion.VersionString
    $osBuild = 'unavailable'
    if (Get-Command Get-CimInstance -ErrorAction SilentlyContinue) {
        $processor = Get-CimInstance -ClassName Win32_Processor -ErrorAction Stop |
            Select-Object -First 1
        $operatingSystem = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        $cpuModel = $processor.Name.Trim()
        $osVersion = $operatingSystem.Caption.Trim()
        $osBuild = $operatingSystem.BuildNumber
    }
    $report.environment | Add-Member -MemberType NoteProperty -Name cpu_model -Value $cpuModel -Force
    $report.environment | Add-Member -MemberType NoteProperty -Name os_version -Value $osVersion -Force
    $report.environment | Add-Member -MemberType NoteProperty -Name os_build -Value $osBuild -Force

    $json = ConvertTo-Json -InputObject $report -Depth 100
    [System.IO.File]::WriteAllText(
        $reportPath, $json + [Environment]::NewLine,
        (New-Object System.Text.UTF8Encoding($false))
    )
    Write-Output "Report enriched with model and hardware provenance: $reportPath"
} finally {
    Pop-Location
}
