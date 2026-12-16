[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Tag,
    [Parameter(Mandatory)][string]$Target,
    [Parameter(Mandatory)][string]$NotesPath,
    [string[]]$Assets = @(),
    [switch]$Publish
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repository = 'Lyan-X/Agent-Conditioned-Action-Adapter'
$api = "https://api.github.com/repos/$repository"
if ($Tag -notmatch '^v[0-9]+[.][0-9]+(?:[.][0-9]+)?-[a-z0-9-]+$' -or $Target -notmatch '^[0-9a-fA-F]{40}$') {
    throw 'A version tag and full commit SHA are required'
}
$notes = Get-Content -LiteralPath $NotesPath -Raw -Encoding utf8
if ([string]::IsNullOrWhiteSpace($notes)) { throw 'Release notes are empty' }
$files = @($Assets | ForEach-Object { Get-Item -LiteralPath $_ })
if (@($files | Where-Object { $_.PSIsContainer }).Count -gt 0) { throw 'Assets must be files' }
if (@($files | ForEach-Object { $_.Name } | Select-Object -Unique).Count -ne $files.Count) { throw 'Asset names must be unique' }
$origin = (& git remote get-url origin)
if ($LASTEXITCODE -ne 0 -or $origin -notmatch '^https://github[.]com/Lyan-X/Agent-Conditioned-Action-Adapter(?:[.]git)?$') {
    throw 'Unexpected Git origin'
}
& git fetch origin main
if ($LASTEXITCODE -ne 0) { throw 'Could not fetch main' }
& git merge-base --is-ancestor $Target origin/main
if ($LASTEXITCODE -ne 0) { throw 'Target must be on the published main history' }

$oldPrompt = $env:GIT_TERMINAL_PROMPT
$oldInteractive = $env:GCM_INTERACTIVE
$fields = @{}
$headers = $null
try {
    $env:GIT_TERMINAL_PROMPT = '0'
    $env:GCM_INTERACTIVE = 'never'
    $credential = "protocol=https`nhost=github.com`npath=$repository.git`n`n" | & git credential fill
    if ($LASTEXITCODE -ne 0) { throw 'Git credential unavailable' }
    foreach ($line in $credential) {
        if ($line -match '^([^=]+)=(.*)$') { $fields[$Matches[1]] = $Matches[2] }
    }
    if (-not $fields.password) { throw 'Git credential unavailable' }
    $headers = @{ Authorization = ('Bearer ' + $fields.password); Accept = 'application/vnd.github+json'
                  'User-Agent' = 'ACAA-research-release'; 'X-GitHub-Api-Version' = '2022-11-28' }
    $commit = Invoke-RestMethod -Uri "$api/commits/$Target" -Headers $headers -Method Get
    if ($commit.sha -ne $Target) { throw 'Remote commit does not match' }
    $existing = $null
    try {
        $existing = Invoke-RestMethod -Uri "$api/releases/tags/$Tag" -Headers $headers -Method Get
    } catch {
        if (-not $_.Exception.Response -or [int]$_.Exception.Response.StatusCode -ne 404) { throw }
    }
    if ($existing) { throw 'Release already exists. Inspect it before any changes' }
    $ref = $null
    try {
        $ref = Invoke-RestMethod -Uri "$api/git/ref/tags/$Tag" -Headers $headers -Method Get
    } catch {
        if (-not $_.Exception.Response -or [int]$_.Exception.Response.StatusCode -ne 404) { throw }
    }
    if ($ref) {
        $object = $ref.object
        if ($object.type -eq 'tag') {
            $annotated = Invoke-RestMethod -Uri "$api/git/tags/$($object.sha)" -Headers $headers -Method Get
            $object = $annotated.object
        }
        if ($object.type -ne 'commit' -or $object.sha -ne $Target) { throw 'Existing tag points elsewhere' }
    }
    foreach ($file in $files) {
        $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "Asset $($file.Name) $($file.Length) bytes SHA256 $hash"
    }
    if (-not $Publish) {
        "Preflight passed for $Tag at $Target. No release was created."
        return
    }
    $body = @{ tag_name = $Tag; target_commitish = $Target; name = $Tag; body = $notes
               draft = $false; prerelease = $false } | ConvertTo-Json -Depth 4
    $release = Invoke-RestMethod -Uri "$api/releases" -Headers $headers -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
    $upload = $release.upload_url.Split([char]'{')[0]
    $uri = [Uri]$upload
    if ($uri.Scheme -ne 'https' -or $uri.Host -ne 'uploads.github.com') { throw 'Unexpected asset upload endpoint' }
    foreach ($file in $files) {
        $url = $upload + '?name=' + [Uri]::EscapeDataString($file.Name)
        $asset = Invoke-RestMethod -Uri $url -Headers $headers -Method Post -ContentType 'application/octet-stream' -InFile $file.FullName
        if ($asset.size -ne $file.Length -or $asset.state -ne 'uploaded') { throw 'Asset upload needs inspection' }
        "Uploaded $($asset.name) $($asset.size) bytes"
    }
    "Published $($release.html_url)"
} finally {
    $fields.Clear()
    $credential = $null
    $headers = $null
    $env:GIT_TERMINAL_PROMPT = $oldPrompt
    $env:GCM_INTERACTIVE = $oldInteractive
}
