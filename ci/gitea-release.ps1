# Gitea release helpers for Actions runners.
# Usage: . ci/gitea-release.ps1 -Repo 'atelier-engines'
# Env: GITEA_TOKEN (auto-injected as secrets.GITEA_TOKEN / GITHUB_TOKEN), GITEA_URL (default below)
param(
  [string]$Repo = $env:GITHUB_REPOSITORY,
  [string]$Owner = 'Atelier',
  [string]$BaseUrl = $(if ($env:GITEA_URL) { $env:GITEA_URL } else { 'https://atelier.hurcaguari.top' }),
  [string]$Token = $(if ($env:GITEA_TOKEN) { $env:GITEA_TOKEN } else { $env:GITHUB_TOKEN })
)

# 兼容 "owner/repo" 与纯 repo 名
if ($Repo -match '/') { $Owner, $Repo = $Repo.Split('/', 2) }

$script:GiteaApi = "$BaseUrl/api/v1/repos/$Owner/$Repo"
$script:GiteaHeaders = @{ Authorization = "token $Token" }

function Gitea-GetRelease {
  param([string]$Tag)
  try {
    return Invoke-RestMethod -Uri "$script:GiteaApi/releases/tags/$([uri]::EscapeDataString($Tag))" -Headers $script:GiteaHeaders -TimeoutSec 30
  } catch {
    # PS 5.1 -> WebException, PS 7 -> HttpResponseException；两种都要识别 404
    $code = 0
    if ($_.Exception.Response) {
      try { $code = [int]$_.Exception.Response.StatusCode } catch { $code = 0 }
    } elseif ($_.Exception.PSObject.Properties['StatusCode']) {
      $code = [int]$_.Exception.StatusCode
    }
    if ($code -eq 404) { return $null }
    throw
  }
}

function Gitea-EnsureRelease {
  param([string]$Tag, [string]$Title = 'Atelier domain artifacts', [string]$Notes = '', [switch]$Prerelease)
  $rel = Gitea-GetRelease -Tag $Tag
  if ($rel) { return $rel }
  $body = @{
    tag_name = $Tag
    name = $Title
    body = $Notes
    draft = $false
    prerelease = [bool]$Prerelease
    target_commitish = 'master'
  } | ConvertTo-Json -Compress
  return Invoke-RestMethod -Uri "$script:GiteaApi/releases" -Method Post -Headers $script:GiteaHeaders `
    -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 60
}

function Gitea-ReleaseAssetNames {
  param([string]$Tag)
  $rel = Gitea-GetRelease -Tag $Tag
  if (-not $rel) { return @() }
  return @($rel.assets | ForEach-Object { $_.name })
}

function Gitea-DeleteAsset {
  param([string]$Tag, [string]$Name)
  $rel = Gitea-GetRelease -Tag $Tag
  if (-not $rel) { return }
  $asset = $rel.assets | Where-Object { $_.name -eq $Name }
  if ($asset) {
    Invoke-RestMethod -Uri "$script:GiteaApi/releases/$($rel.id)/assets/$($asset.id)" -Method Delete -Headers $script:GiteaHeaders -TimeoutSec 30 | Out-Null
  }
}

function Gitea-UploadAsset {
  param([string]$Tag, [string]$Path, [switch]$Clobber)
  $rel = Gitea-EnsureRelease -Tag $Tag
  $name = Split-Path -Leaf $Path
  if ($Clobber) { Gitea-DeleteAsset -Tag $Tag -Name $name }
  $bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $Path).Path)
  $boundary = [guid]::NewGuid().ToString()
  $ms = New-Object System.IO.MemoryStream
  $enc = [Text.Encoding]::UTF8
  $head = "--$boundary`r`nContent-Disposition: form-data; name=`"attachment`"; filename=`"$name`"`r`nContent-Type: application/octet-stream`r`n`r`n"
  $tail = "`r`n--$boundary--`r`n"
  $hb = $enc.GetBytes($head); $tb = $enc.GetBytes($tail)
  $ms.Write($hb, 0, $hb.Length); $ms.Write($bytes, 0, $bytes.Length); $ms.Write($tb, 0, $tb.Length)
  $resp = Invoke-RestMethod -Uri "$script:GiteaApi/releases/$($rel.id)/assets?name=$([uri]::EscapeDataString($name))" `
    -Method Post -Headers $script:GiteaHeaders -ContentType "multipart/form-data; boundary=$boundary" `
    -Body $ms.ToArray() -TimeoutSec 600
  return $resp
}

function Gitea-DownloadAsset {
  param([string]$Tag, [string]$Name, [string]$OutDir = '.')
  $rel = Gitea-GetRelease -Tag $Tag
  if (-not $rel) { throw "release $Tag not found" }
  $asset = $rel.assets | Where-Object { $_.name -eq $Name }
  if (-not $asset) { throw "asset $Name not found in $Tag" }
  New-Item -ItemType Directory -Force $OutDir | Out-Null
  $out = Join-Path $OutDir $Name
  $url = if ($asset.browser_download_url) { $asset.browser_download_url } else { "$script:GiteaApi/releases/$($rel.id)/assets/$($asset.id)" }
  try {
    Invoke-WebRequest -Uri $url -Headers $script:GiteaHeaders -OutFile $out -TimeoutSec 1200
  } catch {
    Invoke-WebRequest -Uri "$url`?token=$Token" -OutFile $out -TimeoutSec 1200
  }
  return $out
}
