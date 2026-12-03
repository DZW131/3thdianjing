param(
    [Parameter(Mandatory=$true)][string]$Destination,
    [switch]$IncludeSamWeights
)
$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath($Destination)
New-Item -ItemType Directory -Path $root -Force | Out-Null
$commit = '49c8d5bfc25eb029274bab35305efaec2d3c2eda'
Write-Warning 'SarcAsM has a restricted academic/non-commercial license and a patent notice. This download is a research cache, not deployment authorization.'
function Fetch-Verified([string]$Url, [string]$Name, [string]$Sha256) {
    $target = Join-Path $root $Name
    if (Test-Path -LiteralPath $target) {
        if ($Sha256 -and (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Sha256) {
            throw "Existing asset checksum mismatch: $target"
        }
        return
    }
    $partial = "$target.part"
    Invoke-WebRequest -Uri $Url -OutFile $partial -TimeoutSec 900
    if ($Sha256 -and (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Sha256) {
        throw "Downloaded asset checksum mismatch: $partial"
    }
    Move-Item -LiteralPath $partial -Destination $target
}
Fetch-Verified "https://github.com/danihae/SarcAsM/raw/$commit/LICENSE" 'LICENSE' 'e3b935bdebb64b116cde63eea2354fb2b248585b9363e04f287f9f29a666f7ec'
Fetch-Verified "https://github.com/danihae/SarcAsM/raw/$commit/sarcasm/structure_modules/myofibril_analysis.py" 'myofibril_analysis.py' 'd3cdbb72d62b06bd39430e83df994bd1ce63752ef1937258d08b26da690d6e53'
if ($IncludeSamWeights) {
    # Official v2 publication asset. SHA-256 was recorded after verifying the
    # publisher's MD5 914142eacd8bc11db398f25fadd43153, not the newer v3 registry.
    Fetch-Verified 'https://zenodo.org/api/records/11111294/files/vit_b.pt/content' 'vit_b_em_organelles_v2.pt' 'b5000dc63885c7e1264f3c606e684fe18b32c2a32779f548571649159835b0ec'
}
Get-ChildItem -LiteralPath $root -File | ForEach-Object {
    [PSCustomObject]@{ Name=$_.Name; Bytes=$_.Length; SHA256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant() }
}
