param(
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Database,
    [Parameter(Mandatory)][string]$CredentialPath,
    [ValidateSet('observe','probe')][string]$Action = 'observe'
)
$ErrorActionPreference = 'Stop'
$entryRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$beforeKey = $env:SIM_DATA_KEY
$beforeSecret = $env:SIM_DATA_SECRET
$resultCode = 1
Push-Location -LiteralPath $entryRoot
try {
    # Preserve the registered task arguments. The retired path is a selector
    # only. A missing, changed or unverified market binding must fail closed.
    $wiki = Join-Path ([Environment]::GetFolderPath('UserProfile')) 'wiki'
    $path = [IO.Path]::GetFullPath($CredentialPath)
    if ($path.StartsWith((Join-Path $wiki '.local\'), [StringComparison]::OrdinalIgnoreCase)) {
        $marker = Join-Path $wiki '.local\paper-market-data\active.json'
        $legacy = Join-Path $wiki '.local\friestrader\alpaca-paper.credential.xml'
        if ($path -notin @($marker,$legacy) -or -not (Test-Path -LiteralPath $marker -PathType Leaf)) {
            throw 'verified market binding required'
        }
        . (Join-Path $wiki 'stock-master\experiments\market-access.ps1')
        $record = Get-WikiMarketAccess -WikiRoot $wiki
        if ($record.use -cne 'market-data-only') { throw 'unverified market source' }
    } else {
        $record = Import-Clixml -LiteralPath $path
    }
    if ($record.endpoint -ne 'https://paper-api.alpaca.markets') { throw 'Unexpected entitlement' }
    $env:SIM_DATA_KEY = [Net.NetworkCredential]::new('', $record.api_key).Password
    $env:SIM_DATA_SECRET = [Net.NetworkCredential]::new('', $record.api_secret).Password
    $lines = & $Python -X utf8 -m src.put_pair_run $Action --db $Database
    $resultCode = $LASTEXITCODE
    if ($Action -eq 'observe' -and $lines) {
        $dir = Join-Path (Split-Path -Parent $Database) 'receipts'
        [void][IO.Directory]::CreateDirectory($dir)
        $receipt = Join-Path $dir ([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ') + '.json')
        [IO.File]::WriteAllText($receipt, ($lines -join [Environment]::NewLine), [Text.UTF8Encoding]::new($false))
    }
    $lines
} finally {
    $env:SIM_DATA_KEY = $beforeKey
    $env:SIM_DATA_SECRET = $beforeSecret
    Pop-Location
}
exit $resultCode
