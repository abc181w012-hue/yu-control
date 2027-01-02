param(
    [ValidateSet("antigravity", "codex", "claude", "all")]
    [string]$Mode = "all"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BundleSrc = Join-Path $Root "plugin\skydive-computer-use"
$McpBin = Join-Path $Root "windows\yu-island\target\release\yu-island.exe"

if (!(Test-Path $McpBin)) {
    $cmd = Get-Command yu-island -ErrorAction SilentlyContinue
    if ($cmd) {
        $McpBin = $cmd.Source
    } else {
        Write-Error "[ERR] yu-island.exe not found. Build first: cargo build --release --manifest-path windows\yu-island\Cargo.toml"
        exit 1
    }
}

$EscapedBin = $McpBin.Replace("\", "\\")

function Install-Antigravity {
    $Dst = Join-Path $HOME ".gemini\config\plugins\skydive-computer-use"
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    Copy-Item -Path (Join-Path $BundleSrc "*") -Destination $Dst -Recurse -Force
    $Json = @"
{
  "mcpServers": {
    "skydive-computer-use": {
      "command": "$EscapedBin",
      "args": ["--mcp"]
    }
  }
}
"@
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText((Join-Path $Dst "mcp_config.json"), $Json, $utf8NoBom)
    Write-Host "[OK] Installed Antigravity plugin -> $Dst" -ForegroundColor Green
}

function Install-Codex {
    $Dst = Join-Path $HOME ".codex\skills\skydive-computer-use"
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    Copy-Item -Path (Join-Path $BundleSrc "skills\skydive-computer-use\SKILL.md") -Destination (Join-Path $Dst "SKILL.md") -Force
    Write-Host "[OK] Installed Codex skill -> $Dst\SKILL.md" -ForegroundColor Green
}

function Install-Claude {
    $Dst = Join-Path $HOME ".claude\skills\skydive-computer-use"
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    Copy-Item -Path (Join-Path $BundleSrc "skills\skydive-computer-use\SKILL.md") -Destination (Join-Path $Dst "SKILL.md") -Force
    Write-Host "[OK] Installed Claude / generic harness skill -> $Dst\SKILL.md" -ForegroundColor Green
}

switch ($Mode) {
    "antigravity" { Install-Antigravity }
    "codex"       { Install-Codex }
    "claude"      { Install-Claude }
    "all"         { Install-Antigravity; Install-Codex; Install-Claude }
}
