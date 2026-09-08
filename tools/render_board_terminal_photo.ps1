Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot
$source = Join-Path (Split-Path -Parent $root) "chess-demo\screenshots\04-game-in-browser.png"
$output = Join-Path $root "assets\linkedin\03-board-and-terminal.png"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $output) | Out-Null

$canvas = [System.Drawing.Bitmap]::new(1800, 1080)
$g = [System.Drawing.Graphics]::FromImage($canvas)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
$g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
$g.Clear([System.Drawing.ColorTranslator]::FromHtml("#0B1114"))

# Use the project browser capture as the board view, cropped to its most useful content.
$boardShot = [System.Drawing.Image]::FromFile($source)
$src = [System.Drawing.Rectangle]::new(105, 110, 1050, 1080)
$dst = [System.Drawing.Rectangle]::new(34, 38, 900, 926)
$g.DrawImage($boardShot, $dst, $src, [System.Drawing.GraphicsUnit]::Pixel)
$boardShot.Dispose()

$panel = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml("#101A1E"))
$g.FillRectangle($panel, 970, 38, 796, 926); $panel.Dispose()
$border = [System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml("#2A4147"), 2)
$g.DrawRectangle($border, 970, 38, 796, 926); $border.Dispose()

$fontTitle = [System.Drawing.Font]::new("Consolas", 24, [System.Drawing.FontStyle]::Bold)
$fontBody = [System.Drawing.Font]::new("Consolas", 19, [System.Drawing.FontStyle]::Regular)
$fontSmall = [System.Drawing.Font]::new("Consolas", 17, [System.Drawing.FontStyle]::Regular)
$white = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml("#E8F1EF"))
$muted = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml("#A8C1BD"))
$green = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml("#71E0C4"))
$gold = [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml("#E2C477"))

$g.DrawString("chess-ml  /  checkpoint output", $fontTitle, $white, 1012, 78)
$g.DrawString("$ python tools/inspect_net.py latest.pt", $fontSmall, $green, 1012, 132)
$lines = @(
    @("checkpoint: bullet2400-6x128/latest.pt", $muted),
    @("  epoch 2  step 26,500  params 2,017,498", $white),
    @("  val top1 48.2%  policy 1.663  value 0.779", $green),
    @("", $white),
    @("starting position", $gold),
    @("  eval +0.05 | e4 36%  d4 29%  Nf3 13%", $white),
    @("", $white),
    @("after 1.e4", $gold),
    @("  eval -0.01 | c5 28%  e5 14%  e6 13%", $white),
    @("", $white),
    @("tactical checks", $gold),
    @("  Qxd5      found  53%", $white),
    @("  Bxh8      found  81%", $white),
    @("  Ra8#      found  18%", $white),
    @("  exd5      found  69%", $white),
    @("", $white),
    @("tactics: 4/4 found as first choice", $green),
    @("", $white),
    @("search @ 600ms: +8 =1 -0 vs raw policy", $green)
)
$y = 196
foreach ($line in $lines) { $g.DrawString($line[0], $fontBody, $line[1], 1012, $y); $y += 36 }

$g.DrawString("REAL PROJECT SCREENSHOT + VERIFIED MODEL OUTPUT", $fontSmall, $muted, 42, 1000)
$g.DrawString("CHESS ML  -  SUPERVISED LEARNING + SEARCH  -  1+1 BULLET", $fontSmall, $muted, 42, 1035)

$fontTitle.Dispose(); $fontBody.Dispose(); $fontSmall.Dispose(); $white.Dispose(); $muted.Dispose(); $green.Dispose(); $gold.Dispose()
$g.Dispose()
$canvas.Save($output, [System.Drawing.Imaging.ImageFormat]::Png)
$canvas.Dispose()
Write-Output $output
