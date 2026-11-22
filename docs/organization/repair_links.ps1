$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$rootPrefix = $projectRoot.TrimEnd('\') + '\'
$layout = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'layout.json') -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($link in $layout.links) {
    $entryPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $link.entry))
    $targetPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $link.target))
    if (-not $entryPath.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not $targetPath.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside project: $($link.entry)"
    }
    if (-not (Test-Path -LiteralPath $targetPath -PathType Container)) {
        throw "Missing target: $targetPath"
    }
    if (Test-Path -LiteralPath $entryPath) {
        $item = Get-Item -LiteralPath $entryPath -Force
        if ($item.LinkType -ne 'Junction' -or
            [System.IO.Path]::GetFullPath([string]$item.Target) -ne $targetPath) {
            throw "Existing entry differs; nothing overwritten: $entryPath"
        }
        continue
    }
    if (Get-Item -LiteralPath $entryPath -Force -ErrorAction SilentlyContinue) {
        throw "Unresolved existing entry; nothing overwritten: $entryPath"
    }
    $parentPath = Split-Path -Parent $entryPath
    New-Item -ItemType Directory -Path $parentPath -Force | Out-Null
    New-Item -ItemType Junction -Path $entryPath -Target $targetPath | Out-Null
}
foreach ($relative in $layout.hidden_support_paths) {
    $supportPath = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $relative))
    if (-not $supportPath.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Support path outside project: $relative"
    }
    $item = Get-Item -LiteralPath $supportPath -Force
    if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        throw "Expected real support storage: $supportPath"
    }
    $item.Attributes = $item.Attributes -bor [System.IO.FileAttributes]::Hidden
}
Write-Output "Verified/created $($layout.links.Count) directory junctions and organized support visibility."
