param(
    [switch]$CreateStartMenuShortcut = $true
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$IconPath = Join-Path $RepoRoot "assets\app_icon.ico"
$SrcPath = Join-Path $PSScriptRoot "ControllableTalkNet2.cs"
$OutExe = Join-Path $RepoRoot "ControllableTalkNet2.exe"
$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

if (-not (Test-Path $Csc)) {
    throw "Windows .NET C# compiler not found at $Csc"
}

if (-not (Test-Path $IconPath)) {
    if (Test-Path $Py) {
        & $Py (Join-Path $PSScriptRoot "make_icon.py")
    } else {
        throw "Icon missing at $IconPath and .venv python not found."
    }
}

Write-Host "Compiling $OutExe with embedded studio icon..."
& $Csc /nologo /optimize+ /target:exe /platform:anycpu /win32icon:"$IconPath" /out:"$OutExe" "$SrcPath"
if ($LASTEXITCODE -ne 0) {
    throw "csc.exe failed with exit code $LASTEXITCODE"
}
Write-Host "Built: $OutExe ($((Get-Item $OutExe).Length) bytes)"

if ($CreateStartMenuShortcut) {
    $startMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
    $lnkPath = Join-Path $startMenuDir "ControllableTalkNet 2.0.lnk"
    $wsh = New-Object -ComObject WScript.Shell
    $sc = $wsh.CreateShortcut($lnkPath)
    $sc.TargetPath = $OutExe
    $sc.WorkingDirectory = $RepoRoot
    $sc.IconLocation = "$OutExe,0"
    $sc.Description = "ControllableTalkNet 2.0 Web Studio (VoxCPM2 + Seed-VC F0 + TalkNet + RVC)"
    $sc.Save()
    Write-Host "Start Menu shortcut created: $lnkPath"
}
