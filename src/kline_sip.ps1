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
    # The managed installation can outlive a broker account. Its old path
    # selects the same verified market binding, never a retired broker key.
    $wiki = Join-Path ([Environment]::GetFolderPath('UserProfile')) 'wiki'
    $path = [IO.Path]::GetFullPath($CredentialFile)
    if ($path.StartsWith((Join-Path $wiki '.local\'), [StringComparison]::OrdinalIgnoreCase)) {
        $marker = Join-Path $wiki '.local\paper-market-data\active.json'
        $legacy = Join-Path $wiki '.local\friestrader\alpaca-paper.credential.xml'
        if ($path -notin @($marker,$legacy) -or -not (Test-Path -LiteralPath $marker -PathType Leaf)) {
            throw 'verified market binding required'
        }
        . (Join-Path $wiki 'stock-master\experiments\market-access.ps1')
        $access = Get-WikiMarketAccess -WikiRoot $wiki
        if ($access.use -cne 'market-data-only') { throw 'unverified market source' }
    } else {
        $access=Import-Clixml -LiteralPath $path
    }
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
