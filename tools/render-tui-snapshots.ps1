# Renders target/tui-snapshots/*.cells (written by the ignored snapshot tests)
# to PNG images, so TUI colours and layout can be reviewed without a terminal:
#   cargo test --release --features vulkan --bin infen -- --ignored snapshot
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\render-tui-snapshots.ps1
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$dir = Join-Path (Split-Path -Parent $PSScriptRoot) 'target\tui-snapshots'
$cellW = 9; $cellH = 18
$family = if ((New-Object System.Drawing.Text.InstalledFontCollection).Families.Name -contains 'Cascadia Mono') { 'Cascadia Mono' } else { 'Consolas' }
$regular = New-Object System.Drawing.Font($family, 10.5, [System.Drawing.FontStyle]::Regular, [System.Drawing.GraphicsUnit]::Pixel)
$bold = New-Object System.Drawing.Font($family, 10.5, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
$format = New-Object System.Drawing.StringFormat
$format.Alignment = 'Center'; $format.LineAlignment = 'Center'; $format.FormatFlags = 'NoWrap'
function Color([string]$hex) {
    if ($hex -notmatch '^[0-9a-f]{6}$') { $hex = 'c0caf5' }
    [System.Drawing.Color]::FromArgb([Convert]::ToInt32($hex.Substring(0, 2), 16), [Convert]::ToInt32($hex.Substring(2, 2), 16), [Convert]::ToInt32($hex.Substring(4, 2), 16))
}
foreach ($file in Get-ChildItem $dir -Filter *.cells) {
    $lines = [IO.File]::ReadAllLines($file.FullName, [Text.Encoding]::UTF8)
    $size = $lines[0].Split(' '); $w = [int]$size[0]; $h = [int]$size[1]
    $bmp = New-Object System.Drawing.Bitmap ($w * $cellW), ($h * $cellH)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.TextRenderingHint = 'ClearTypeGridFit'
    for ($y = 0; $y -lt $h; $y++) {
        $cells = $lines[$y + 1].Split([char]0x1f)
        for ($x = 0; $x -lt $cells.Length; $x++) {
            $parts = $cells[$x].Split("`t")
            $symbol = $parts[0]; $fg = Color $parts[1]; $bg = Color $parts[2]
            $rect = New-Object System.Drawing.Rectangle ($x * $cellW), ($y * $cellH), $cellW, $cellH
            if ($symbol -eq [string][char]0x2580) {
                $g.FillRectangle((New-Object System.Drawing.SolidBrush $fg), $rect.X, $rect.Y, $cellW, $cellH / 2)
                $g.FillRectangle((New-Object System.Drawing.SolidBrush $bg), $rect.X, $rect.Y + $cellH / 2, $cellW, $cellH / 2)
                continue
            }
            $g.FillRectangle((New-Object System.Drawing.SolidBrush $bg), $rect)
            if ($symbol.Trim().Length -gt 0) {
                $font = if ($parts[3] -eq '1') { $bold } else { $regular }
                $g.DrawString($symbol, $font, (New-Object System.Drawing.SolidBrush $fg), [System.Drawing.RectangleF]$rect, $format)
            }
        }
    }
    $g.Dispose()
    $out = [IO.Path]::ChangeExtension($file.FullName, '.png')
    $bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
    Write-Host "rendered $out"
}
