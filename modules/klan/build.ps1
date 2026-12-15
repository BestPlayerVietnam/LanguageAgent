[CmdletBinding()]
param(
    [string]$BuildDir,
    [ValidateSet('Release', 'Debug', 'RelWithDebInfo', 'MinSizeRel')]
    [string]$Configuration = 'Release',
    [string]$Generator = 'Visual Studio 17 2022',
    [ValidateSet('x64', 'Win32', 'ARM64')]
    [string]$Architecture = 'x64',
    [string]$CxxCompiler,
    [string]$DialingSource,
    [string]$DialingData,
    [string]$IcuRoot,
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [string]$JsonSource,
    [string]$HttplibSource,
    [ValidateRange(1, 128)]
    [int]$Jobs = 4,
    [switch]$BuildApi,
    [switch]$RunTests
)

$ErrorActionPreference = 'Stop'

function Resolve-Directory([string]$Path) {
    $directory = Get-Item -LiteralPath $Path
    if (-not $directory.PSIsContainer) { throw "Expected a directory: $Path" }
    return $directory.FullName
}

function Invoke-BuildTool([string]$Tool, [string[]]$Arguments) {
    & $Tool @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Tool exited with code $LASTEXITCODE" }
}

$useDialing = [bool]$DialingSource
if ($DialingData -and -not $useDialing) { throw 'Specify -DialingSource to enable Dialing.' }
if ($useDialing) {
    if (-not $DialingData) { throw 'Specify -DialingData with -DialingSource.' }
    $DialingSource = Resolve-Directory $DialingSource
    $DialingData = Resolve-Directory $DialingData
    foreach ($file in @('rgramtab.tab', 'rmorphs.mrd')) {
        if (-not (Test-Path -LiteralPath (Join-Path $DialingData $file) -PathType Leaf)) {
            throw "Dialing data directory is missing $file."
        }
    }
}

if (-not $BuildDir) {
    $localData = [Environment]::GetFolderPath('LocalApplicationData')
    $variant = if ($useDialing) { 'dialing' } else { 'builtin' }
    $BuildDir = Join-Path $localData "LanguageAgent/KLAN/$variant"
}
[IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($BuildDir)) | Out-Null
$BuildDir = Resolve-Directory $BuildDir

$cmake = (Get-Command cmake -CommandType Application | Select-Object -First 1).Source
$cmakeArguments = @('-S', $PSScriptRoot, '-B', $BuildDir, '-G', $Generator,
    "-DCMAKE_BUILD_TYPE=$Configuration", '-DKLAN_BUILD_CLI=ON',
    "-DKLAN_BUILD_API=$($BuildApi.IsPresent)", "-DKLAN_USE_DIALING=$useDialing",
    "-DKLAN_DIALING_SOURCE=$DialingSource", "-DKLAN_DIALING_TEST_DATA=$DialingData",
    "-DKLAN_BUILD_TESTS=$($RunTests.IsPresent)")
if ($Generator.StartsWith('Visual Studio')) { $cmakeArguments += @('-A', $Architecture) }
if ($CxxCompiler) { $cmakeArguments += "-DCMAKE_CXX_COMPILER=$CxxCompiler" }
if ($JsonSource) { $cmakeArguments += "-DFETCHCONTENT_SOURCE_DIR_JSON=$(Resolve-Directory $JsonSource)" }
if ($HttplibSource) { $cmakeArguments += "-DFETCHCONTENT_SOURCE_DIR_HTTPLIB=$(Resolve-Directory $HttplibSource)" }

if ($useDialing -and -not $IcuRoot -and $VcpkgRoot) {
    $triplet = switch ($Architecture) { 'Win32' { 'x86-windows' } 'ARM64' { 'arm64-windows' } default { 'x64-windows' } }
    $IcuRoot = Join-Path (Resolve-Directory $VcpkgRoot) "installed/$triplet"
}
if ($useDialing -and $IcuRoot) {
    $IcuRoot = Resolve-Directory $IcuRoot
    $cmakeArguments += "-DICU_ROOT=$IcuRoot"
}

Invoke-BuildTool $cmake $cmakeArguments
Invoke-BuildTool $cmake @('--build', $BuildDir, '--config', $Configuration, '--parallel', "$Jobs")

$runtime = Join-Path $BuildDir $Configuration
$cli = Join-Path $runtime 'klan_cli.exe'
if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw "CLI executable was not built: $cli" }

if ($useDialing -and $IcuRoot) {
    $icuBin = if ($Configuration -eq 'Debug' -and (Test-Path -LiteralPath (Join-Path $IcuRoot 'debug/bin'))) {
        Join-Path $IcuRoot 'debug/bin'
    } else {
        Join-Path $IcuRoot 'bin'
    }
    if (Test-Path -LiteralPath $icuBin -PathType Container) {
        foreach ($dll in Get-ChildItem -LiteralPath $icuBin -Filter 'icu*.dll' -File) {
            Copy-Item -LiteralPath $dll.FullName -Destination $runtime
        }
    }
    foreach ($relativeNotice in @('share/icu/copyright', 'LICENSE', 'LICENSE.txt')) {
        $notice = Join-Path $IcuRoot $relativeNotice
        if (Test-Path -LiteralPath $notice -PathType Leaf) {
            Copy-Item -LiteralPath $notice -Destination (Join-Path $runtime 'icu-copyright.txt')
            break
        }
    }
}

if ($RunTests) {
    $ctest = (Get-Command ctest -CommandType Application | Select-Object -First 1).Source
    Invoke-BuildTool $ctest @('--test-dir', $BuildDir, '-C', $Configuration, '--output-on-failure', '--parallel', "$Jobs")
}

[pscustomobject]@{
    CliPath = $cli
    ApiPath = if ($BuildApi) { Join-Path $runtime 'klan_api.exe' } else { $null }
    DictionaryPath = if ($useDialing) { $DialingData } else { $null }
    Lemmatizer = if ($useDialing) { 'dialing' } else { 'builtin' }
    BuildDirectory = $BuildDir
}
