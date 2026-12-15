param(
    [ValidateSet("check","smoke","run","klan","prepare","preflight")][string]$Mode="check",
    [ValidateSet("ner","re")][string]$Task="ner",
    [int]$Seed=42, [double]$Budget=0.25, [int]$MaxCalls=150, [switch]$OneEdit, [switch]$Control,
    [int]$Train=4, [int]$Val=4, [int]$Test=8, [int]$Steps=3,
    [string]$BudgetPlan, [switch]$Pilot,
    [string]$Model, [string]$Provider
)
$ErrorActionPreference="Stop"
if (([bool]$Model) -xor ([bool]$Provider)) {throw "Specify Model and Provider together"}
$python=Join-Path $env:LOCALAPPDATA 'LanguageAgent\station\main\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {throw "See README.md for setup"}
if ($Mode -eq 'klan') {
    & (Join-Path $PSScriptRoot 'start.ps1') diagnostics
    return
}
$oldKey=$env:OPENROUTER_API_KEY
$oldEncoding=$env:PYTHONUTF8
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONUTF8="1"
    if ($Mode -eq "run" -and -not $oldKey) {
        $secret=Read-Host "OpenRouter API key (hidden, for this run only)" -AsSecureString
        $env:OPENROUTER_API_KEY=[System.Net.NetworkCredential]::new("", $secret).Password
        $secret.Dispose()
    }
    $params=@('-m','languageagent',$Mode,'--task',$Task,'--seed',"$Seed",'--max-calls',"$MaxCalls",'--usd',$Budget.ToString([CultureInfo]::InvariantCulture))
    $params += @('--train',"$Train",'--val',"$Val",'--test',"$Test",'--steps',"$Steps")
    if ($Pilot) {$params += '--pilot'}
    if ($BudgetPlan) {$params += @('--budget-plan',$BudgetPlan)}
    if ($Model) {$params += @('--model',$Model,'--provider',$Provider)}
    if ($OneEdit) {$params += '--one-edit'}
    if ($Control) {$params += '--control'}
    & $python @params
    if ($LASTEXITCODE -ne 0) {throw "Experiment stopped. See run directory if created."}
} finally {
    $env:OPENROUTER_API_KEY=$oldKey
    $env:PYTHONUTF8=$oldEncoding
    Pop-Location
}
