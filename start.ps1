[CmdletBinding()]
param([ValidateSet('setup','diagnostics','doctor','check','smoke','pilot','tools','graph','prepare','preflight','test','build','terms','terms-pilot','terms-check','roles-pilot','roles-audit','tagged-probe','tagged-study','tagged-audit')][string]$Action='setup',
    [string]$Config='configs/local.toml',[string]$HomeDir,
    [string]$Resume,
    [switch]$Local,[switch]$Paid,[switch]$Portable,[switch]$Refresh)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
if(-not $HomeDir){
    $HomeDir=Join-Path $env:LOCALAPPDATA 'LanguageAgent/station'
}
$HomeDir=[IO.Path]::GetFullPath($HomeDir)
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:UV_SYSTEM_CERTS='true'
$env:UV_LINK_MODE='copy'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$root=$PSScriptRoot
$python=Join-Path $HomeDir 'main/Scripts/python.exe'
$nlp=Join-Path $HomeDir 'nlp/Scripts/python.exe'
$uv=Join-Path $HomeDir 'tools/uv.exe'
function Assert-Program([string]$Step) {
    if($LASTEXITCODE -ne 0){throw "$Step failed (exit $LASTEXITCODE)."}
}
function Receive-VerifiedFile([string]$Uri,[string]$Target,[string]$Hash) {
    if(!(Test-Path -LiteralPath $Target) -or (Get-FileHash -LiteralPath $Target).Hash -ne $Hash){
        $part="$Target.$PID.download"
        Invoke-WebRequest -Uri $Uri -OutFile $part -UseBasicParsing -TimeoutSec 360
        if((Get-FileHash -LiteralPath $part).Hash -ne $Hash){throw "Checksum mismatch for $Target"}
        Move-Item -LiteralPath $part -Destination $Target -Force
    }
}
function Install-Runner {
    [IO.Directory]::CreateDirectory((Split-Path $uv))|Out-Null
    $wheel=Join-Path $HomeDir 'tools/uv-0.13.15.whl'
    Receive-VerifiedFile 'https://files.pythonhosted.org/packages/c6/3b/0c1e2fe29bb0d87f6ba80b278c70f1d6b773646b548c56e8c99c5e48ac4c/uv-0.13.15-py3-none-win_amd64.whl' $wheel '6183584b554ee33119f58fde4fb7b30bbabc31515a8b4f6bcc7933dc9810c97b'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip=[IO.Compression.ZipFile]::OpenRead($wheel)
    try {
        $entry=@($zip.Entries | Where-Object {$_.Name -eq 'uv.exe'})
        if($entry.Count -ne 1){throw 'Invalid runner archive'}
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry[0],$uv,$true)
    } finally { $zip.Dispose() }
}
function Install-Modules {
    $sources=Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $root 'configs/upstream.json') | ConvertFrom-Json
    foreach($item in $sources.PSObject.Properties){
        $dir=Join-Path $root ('modules/'+$item.Name)
        $sha=$item.Value.commit
        if($sha -notmatch '^[0-9a-f]{40}$' -or $item.Value.url -notmatch '^https://github\.com/[\w.-]+/[\w.-]+\.git$'){throw 'Invalid source specification'}
        if(!(Test-Path -LiteralPath "$dir/.git")){
            if((Test-Path -LiteralPath $dir) -and (Get-ChildItem -Force -LiteralPath $dir)){throw "Refusing to overwrite $dir"}
            if(Test-Path -LiteralPath "$root/.git"){
                & git -C $root submodule init -- ("modules/"+$item.Name)
                Assert-Program 'Register module'
            }
            & git init --quiet $dir
            Assert-Program 'Initialize module'
            & git -C $dir config core.autocrlf false
            & git -C $dir remote add origin $item.Value.url
            Assert-Program 'Set module origin'
        }
        $revision=& git -C $dir rev-parse --verify --quiet HEAD
        if($revision -ne $sha){
            if(& git -C $dir status --porcelain){throw "Local edits in $dir. Preserve them before updating."}
            & git -C $dir fetch --no-tags --depth 1 $item.Value.url $sha
            Assert-Program "Get $($item.Name)"
            & git -C $dir checkout --quiet --detach $sha
            Assert-Program 'Checkout'
        }
        if((& git -C $dir rev-parse HEAD) -ne $sha){throw 'Module revision mismatch'}
        if(& git -C $dir status --porcelain --untracked-files=normal){throw "Uncommitted module changes in $dir"}
        Write-Host "  $($item.Name) $($sha.Substring(0,10))"
    }
}
function Install-PythonEnvironment([string]$Interpreter,[string]$Version,[string]$Lock) {
    if(!(Test-Path -LiteralPath $Interpreter)){
        $folder=Split-Path (Split-Path $Interpreter)
        & $uv venv --no-project --python $Version $folder
        Assert-Program "Python $Version"
    }
    & $uv pip sync --python $Interpreter --strict $Lock
    Assert-Program "Install $Lock"
    & $uv pip check --python $Interpreter
    Assert-Program "Check $Lock"
}

function Expand-ToolArchive([string]$Archive,[string]$Destination){
    $cmake=Join-Path $HomeDir 'tools/build/Scripts/cmake.exe'
    & $cmake -E chdir $Destination $cmake -E tar xf $Archive
    Assert-Program "Extract $Archive"
}
function Install-Klan {
    $tools=Join-Path $HomeDir 'tools'
    $toolPy=Join-Path $tools 'build/Scripts/python.exe'
    if(!(Test-Path -LiteralPath $toolPy)){
        & $uv venv --no-project --python 3.12 (Join-Path $tools 'build')
        Assert-Program 'Build environment'
    }
    & $uv pip install --python $toolPy cmake==3.31.6 ninja==1.11.1.3
    Assert-Program 'Build tools'
    $json=Join-Path $tools 'json-3.11.3'
    if(!(Test-Path -LiteralPath "$json/CMakeLists.txt")){
        Receive-VerifiedFile 'https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3' "$tools/json.tgz" '0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406'
        Expand-ToolArchive "$tools/json.tgz" $tools
    }
    $vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    $vs=$null
    if((Test-Path -LiteralPath $vswhere) -and !$Portable){
        $vs=& $vswhere -products '*' -version '[17,18)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath -latest
    }
    $previous=Join-Path $env:LA_BUILD CMakeCache.txt
    if(Test-Path -LiteralPath $previous){
        if(Select-String -LiteralPath $previous -Quiet -Pattern '^CMAKE_GENERATOR:INTERNAL=Ninja$'){$vs=$null}
        elseif(!$vs){throw 'Existing Visual Studio build. Omit -Portable or use a different -HomeDir.'}
    }
    $buildParams=@{BuildDir=$env:LA_BUILD;JsonSource=$json;RunTests=$true}
    $oldPath=$env:Path
    try {
        $env:Path="$tools/build/Scripts;"+$oldPath
        if(!$vs) {
            $gcc=Join-Path $tools 'mingw64/bin/g++.exe'
            if(!(Test-Path -LiteralPath $gcc)){
                Write-Host 'Installing the portable C++ toolchain in the local cache...'
                Receive-VerifiedFile 'https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.7z' "$tools/gcc.7z" 'db014a73b71907c6c778fd1c938056cddcae9023f89f8dfff7783d9e45baf975'
                Expand-ToolArchive "$tools/gcc.7z" $tools
            }
            $env:Path="$tools/mingw64/bin;"+$env:Path
            $buildParams.Generator='Ninja'
            $buildParams.CxxCompiler=$gcc
        }
        Write-Host 'Building KLAN and running its native tests...'
        $log=Join-Path $HomeDir 'build.log'
        & "$root/modules/klan/build.ps1" @buildParams *> $log
        if(!(Test-Path -LiteralPath "$env:LA_BUILD/Release/klan_cli.exe")){throw "Missing KLAN executable. Check $log"}
        Write-Host 'KLAN build and native tests passed.'
    } catch {
        if($log -and (Test-Path -LiteralPath $log)){Get-Content -Tail 20 -LiteralPath $log}
        throw
    } finally {$env:Path=$oldPath}
}
$routerAiKey=$env:ROUTERAI_API_KEY
$env:ROUTERAI_API_KEY=$null
$oldKey=$env:OPENROUTER_API_KEY
$env:OPENROUTER_API_KEY=$null
$sha256=[Security.Cryptography.SHA256]::Create()
$buildKey=[BitConverter]::ToString($sha256.ComputeHash([Text.Encoding]::UTF8.GetBytes($root.ToLowerInvariant()))).Replace('-','').Substring(0,10)
$sha256.Dispose()
$env:LA_BUILD=Join-Path $HomeDir "native/$buildKey"
$env:LA_NLP=$nlp
$env:LA_HOME=$HomeDir
$env:LANGUAGEAGENT_KLAN=Join-Path $env:LA_BUILD 'Release/klan_cli.exe'
$env:LANGUAGEAGENT_LEMMATIZER='pymorphy2'
$env:LANGUAGEAGENT_OUROBOROS=Join-Path $root 'modules/ouroboros'
$env:LANGUAGEAGENT_AFLOW=Join-Path $root 'modules/aflow'
$env:LANGUAGEAGENT_NER_SC=Join-Path $root 'modules/ner-sc'
Push-Location -LiteralPath $root
try {
    if($Paid -and ($Action -notin @('pilot','tools','graph','terms','terms-pilot','roles-pilot','tagged-probe','tagged-study'))){throw 'Choose an explicit experiment for paid mode.'}
    if($Resume -and ($Action -notin @('terms','terms-pilot','roles-pilot','roles-audit','tagged-probe','tagged-study','tagged-audit'))){throw 'Resume is only available for term extraction.'}
    if(($Action -eq 'pilot') -and !$Paid){throw 'Use preflight for a free check or explicitly select -Paid.'}
    if($Action -in @('setup','build')){
        Get-Command git -CommandType Application -ErrorAction Stop | Out-Null
        Install-Runner
        Install-Modules
        Install-PythonEnvironment $python '3.12' 'requirements.lock'
        Install-PythonEnvironment $nlp '3.10' 'requirements-tools.lock'
        Install-Klan
        if($Action -eq 'build'){return}
    }
    if(!(Test-Path -LiteralPath $python)){throw 'Launch Start.cmd to install the runtime.'}
    $params=@('-B','-m','languageagent.project',$Action,'--config',$Config)
    if($Action -eq 'roles-pilot'){
        if($Refresh){throw 'This protocol does not allow refresh.'}
        $params=@('-B','-m','experiments.roles.run')
    }
    if($Action -in @('tagged-probe','tagged-study')){
        if($Refresh){throw 'Create a separate protocol for a new dataset.'}
        $entry=if($Action -eq 'tagged-probe'){'experiments.tagged.sequence'}else{'experiments.tagged.study'}
        $params=@('-B','-m',$entry)
    }
    if($Action -eq 'tagged-audit'){
        if(!$Resume -or $Local -or $Refresh){throw 'Use tagged-audit -Resume <run directory>.'}
        $protocol=Get-Content -LiteralPath (Join-Path $Resume 'protocol.json') -Raw -Encoding utf8 | ConvertFrom-Json
        $entry=switch($protocol.settings.name){
            'indexed-iob-calibration-v1' {'experiments.tagged.probe'}
            'indexed-iob-string-v2' {'experiments.tagged.sequence'}
            'indexed-three-turn-v2' {'experiments.tagged.study'}
            default {throw 'Unknown tagging protocol.'}
        }
        $params=@('-B','-m',$entry,'--verify',$Resume)
    } elseif($Action -eq 'roles-audit'){
        if(!$Resume -or $Local -or $Refresh){throw 'Use roles-audit -Resume <run directory>.'}
        $params=@('-B','-m','experiments.roles.audit',$Resume)
    } elseif($Resume){$params+=@('--resume',$Resume)}
    if($Local){$params+='--local'}
    if($Paid){
        if($Action -in @('terms','terms-pilot','roles-pilot','tagged-probe','tagged-study')){$env:ROUTERAI_API_KEY=$routerAiKey}
        else{$env:OPENROUTER_API_KEY=$oldKey}
        $params+='--paid'
    }
    if($Refresh){$params+='--refresh'}
    & $python @params
    Assert-Program $Action
} finally {
    $env:OPENROUTER_API_KEY=$oldKey
    $env:ROUTERAI_API_KEY=$routerAiKey
    Pop-Location
}
