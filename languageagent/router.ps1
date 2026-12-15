# One request, one JSON response. The key never goes on the command line.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$path = $request.path
if ($path -notmatch '^(key|chat/completions|models/[a-zA-Z0-9._-]+/[a-zA-Z0-9._:-]+/endpoints)$') {throw 'Unexpected API path'}
$headers = @{Accept = 'application/json'}
if ($path -in 'key','chat/completions') {
    if (-not $env:OPENROUTER_API_KEY) {throw 'No OpenRouter key'}
    $headers.Authorization = "Bearer $env:OPENROUTER_API_KEY"
}
$params = @{
    Uri = "https://openrouter.ai/api/v1/$path"
    Headers = $headers
    UseBasicParsing = $true
    MaximumRedirection = 0
    TimeoutSec = 100
}
if ($path -eq 'chat/completions') {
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
