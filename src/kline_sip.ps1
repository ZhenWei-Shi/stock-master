# Restricted to one raw SIP daily bar. Never expose headers to the research process.
param(
    [Parameter(Mandatory)][string]$CredentialFile,
    [Parameter(Mandatory)][ValidatePattern('^[A-Z][A-Z0-9.-]{0,14}$')][string]$Symbol,
    [Parameter(Mandatory)][string]$StartUtc,
    [Parameter(Mandatory)][string]$EndUtc
)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
try {
    $access=Import-Clixml -LiteralPath $CredentialFile
    if ($access.endpoint -ne 'https://paper-api.alpaca.markets') { throw 'invalid entitlement' }
    $headers=@{
        'APCA-API-KEY-ID'=(New-Object Net.NetworkCredential('', $access.api_key)).Password
        'APCA-API-SECRET-KEY'=(New-Object Net.NetworkCredential('', $access.api_secret)).Password
    }
    $query='?feed=sip&adjustment=raw&timeframe=1Day&limit=2&symbols='+[uri]::EscapeDataString($Symbol)
    $query+='&start='+[uri]::EscapeDataString($StartUtc)+'&end='+[uri]::EscapeDataString($EndUtc)
    $response=Invoke-WebRequest -Uri ('https://data.alpaca.markets/v2/stocks/bars'+$query) -Method Get -Headers $headers -MaximumRedirection 0 -TimeoutSec 15 -UseBasicParsing
    [Console]::Write($response.Content)
} catch {
    if ($_.Exception.Response) { [Console]::Error.Write("SIP HTTP "+[int]$_.Exception.Response.StatusCode) }
    else { [Console]::Error.Write("SIP access or transport unavailable") }
    exit 2
} finally {
    if ($headers) { $headers.Clear() }
    $access=$null
}
