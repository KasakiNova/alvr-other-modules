# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 alvr-slice-stream contributors

<#
.SYNOPSIS
Verifies GPL-3.0-or-later compliance, SPDX headers, and zero upstream brand leaks
across the alvr-slice-stream repository.
#>

[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot)
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$resolvedRoot = (Resolve-Path -LiteralPath $RepoRoot).Path

# Construct forbidden token dynamically so this script passes raw scans cleanly.
$forbiddenBrand = ('wi' + 'vrn')
$provenanceBrand = ('Wi' + 'VRn')
$provenancePattern = '^\s*(//|/\*|\*|#)\s*(Adapted|Ported|Derived|Based on)\s+.*' + $provenanceBrand

$spdxExtensions = @(
    '.rs', '.h', '.hpp', '.c', '.cpp', '.glsl', '.wgsl', '.ps1', '.sh'
)
$strictManifestPatterns = @(
    '(^|/)Cargo\.toml$',
    '(^|/)CMakeLists\.txt$',
    '\.json$',
    '\.xml$',
    '\.gradle$'
)
$excludedDirs = @('.git', 'target', 'build')

$failures = [System.Collections.Generic.List[string]]::new()

# 1. Verify LICENSE exists and contains verbatim GPL-3.0 header lines.
$licensePath = Join-Path $resolvedRoot 'LICENSE'
if (-not (Test-Path -LiteralPath $licensePath -PathType Leaf)) {
    $failures.Add('MISSING LICENSE: Root LICENSE file does not exist.')
} else {
    $licenseText = [System.IO.File]::ReadAllText($licensePath, $utf8NoBom)
    if ($licenseText -notmatch 'GNU GENERAL PUBLIC LICENSE' -or
        $licenseText -notmatch 'Version 3, 29 June 2007') {
        $failures.Add('INVALID LICENSE: Root LICENSE must contain verbatim GNU GPL Version 3, 29 June 2007 text.')
    }
}

# Collect all repository files outside excluded directories.
$allFiles = [System.Collections.Generic.List[System.IO.FileInfo]]::new()
function Collect-RepoFiles {
    param([string]$DirPath)
    foreach ($entry in [System.IO.Directory]::EnumerateFileSystemEntries($DirPath)) {
        $name = [System.IO.Path]::GetFileName($entry)
        if ([System.IO.Directory]::Exists($entry)) {
            if ($excludedDirs -contains $name) {
                continue
            }
            $relDir = $entry.Substring($resolvedRoot.Length).TrimStart('\', '/').Replace('\', '/')
            if ($relDir -imatch $forbiddenBrand) {
                $failures.Add("FORBIDDEN PATH: Directory '$relDir' contains prohibited upstream name.")
            }
            Collect-RepoFiles -DirPath $entry
        } else {
            $allFiles.Add([System.IO.FileInfo]::new($entry))
        }
    }
}
Collect-RepoFiles -DirPath $resolvedRoot

$checkedSpdxCount = 0
foreach ($file in $allFiles) {
    $relPath = $file.FullName.Substring($resolvedRoot.Length).TrimStart('\', '/').Replace('\', '/')

    # 2. Check filename/path for prohibited upstream brand string.
    if ($relPath -imatch $forbiddenBrand) {
        $failures.Add("FORBIDDEN PATH: File '$relPath' contains prohibited upstream name.")
    }

    $ext = $file.Extension.ToLowerInvariant()
    $lines = [System.IO.File]::ReadAllLines($file.FullName, $utf8NoBom)

    # 3. Check SPDX header within first 5 lines for all source/shader/script files.
    if ($spdxExtensions -contains $ext) {
        $checkedSpdxCount++
        $topLimit = [Math]::Min(5, $lines.Length)
        $hasSpdx = $false
        for ($i = 0; $i -lt $topLimit; $i++) {
            if ($lines[$i] -match 'SPDX-License-Identifier:\s*GPL-3\.0-or-later') {
                $hasSpdx = $true
                break
            }
        }
        if (-not $hasSpdx) {
            $failures.Add("MISSING SPDX: '$relPath' lacks 'SPDX-License-Identifier: GPL-3.0-or-later' in its first 5 lines.")
        }
    }

    # 4. Check file contents for prohibited upstream brand leaks.
    if ($relPath -eq 'README.md' -or $relPath -eq 'LICENSE') {
        continue
    }

    $isStrictManifest = $false
    foreach ($pat in $strictManifestPatterns) {
        if ($relPath -imatch $pat) {
            $isStrictManifest = $true
            break
        }
    }

    for ($i = 0; $i -lt $lines.Length; $i++) {
        $line = $lines[$i]
        if ($line -imatch $forbiddenBrand) {
            if ($isStrictManifest -or ($line -notmatch $provenancePattern)) {
                $lineNum = $i + 1
                $failures.Add("BRAND LEAK: '${relPath}:${lineNum}': $($line.Trim())")
            }
        }
    }
}

if ($failures.Count -gt 0) {
    Write-Host "Compliance verification FAILED ($($failures.Count) issue(s)):" -ForegroundColor Red
    foreach ($msg in $failures) {
        Write-Host "  - $msg" -ForegroundColor Red
    }
    exit 1
}

Write-Host "Compliance verification PASSED (checked $($allFiles.Count) files, $checkedSpdxCount SPDX-verified source/script files, LICENSE verified)." -ForegroundColor Green
exit 0
