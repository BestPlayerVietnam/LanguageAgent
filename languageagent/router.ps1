# One request, one JSON response. The key never goes on the command line.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$path = $request.path
if ($path -notmatch '^(key|chat/completions|models/[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+/endpoints)$') {throw 'Unexpected API path'}
if ($request.service -eq 'routerai') {
    $root = 'https://routerai.ru/api/v1'
    $secret = $env:ROUTERAI_API_KEY
} elseif ($request.service -eq 'openrouter') {
    $root = 'https://openrouter.ai/api/v1'
    $secret = $env:OPENROUTER_API_KEY
} else {throw 'Unknown gateway'}
$headers = @{Accept = 'application/json'}
if ($path -in 'key','chat/completions') {
    if (-not $secret) {throw 'No provider key'}
    $headers.Authorization = "Bearer $secret"
}
$params = @{
    Uri = "$root/$path"
    Headers = $headers
    UseBasicParsing = $true
    MaximumRedirection = 0
    TimeoutSec = 100
}
if ($path -eq 'chat/completions') {
    if ($request.service -eq 'routerai') { $params.TimeoutSec = 480 }
    $params.Method = 'POST'
    $params.ContentType = 'application/json; charset=utf-8'
    $params.Body = [System.Text.Encoding]::UTF8.GetBytes($request.payload)
}
try {
    $response = Invoke-WebRequest @params
    $memory = [System.IO.MemoryStream]::new()
    $response.RawContentStream.CopyTo($memory)
    [Console]::Write([System.Text.Encoding]::UTF8.GetString($memory.ToArray()))
} catch {
    $status = 0
    $retry = 0
    if ($_.Exception.Response) {
        $status = [int]$_.Exception.Response.StatusCode
        try { $retry = [int]$_.Exception.Response.Headers['Retry-After'] } catch {}
    }
    [Console]::Write((@{http_error=$status; retry=$retry} | ConvertTo-Json -Compress))
}
