Add-Type -AssemblyName System.Drawing

$out = Join-Path $PSScriptRoot "..\assets\linkedin"
New-Item -ItemType Directory -Force -Path $out | Out-Null

function Font([string]$name, [float]$size, [System.Drawing.FontStyle]$style = [System.Drawing.FontStyle]::Regular) {
    [System.Drawing.Font]::new($name, $size, $style, [System.Drawing.GraphicsUnit]::Pixel)
}
function Brush([string]$hex) { [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($hex)) }
function Rect([System.Drawing.Graphics]$g, [string]$hex, [float]$x, [float]$y, [float]$w, [float]$h, [float]$r = 0) {
    $b = Brush $hex
    if ($r -gt 0) {
        $p = [System.Drawing.Drawing2D.GraphicsPath]::new()
        $p.AddArc($x, $y, $r*2, $r*2, 180, 90); $p.AddArc($x+$w-$r*2, $y, $r*2, $r*2, 270, 90)
        $p.AddArc($x+$w-$r*2, $y+$h-$r*2, $r*2, $r*2, 0, 90); $p.AddArc($x, $y+$h-$r*2, $r*2, $r*2, 90, 90); $p.CloseFigure()
        $g.FillPath($b, $p); $p.Dispose()
    } else { $g.FillRectangle($b, $x, $y, $w, $h) }
    $b.Dispose()
}
function Text([System.Drawing.Graphics]$g, [string]$s, [string]$hex, [float]$x, [float]$y, [float]$size, [bool]$bold = $false, [string]$family = "Arial") {
    $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
    $f = Font $family $size $style; $b = Brush $hex; $g.DrawString($s, $f, $b, $x, $y); $f.Dispose(); $b.Dispose()
}
function New-Canvas([string]$name, [string]$background) {
    $bmp = [System.Drawing.Bitmap]::new(1200, 1200); $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear([System.Drawing.ColorTranslator]::FromHtml($background))
    @{ bmp = $bmp; g = $g; path = (Join-Path $out $name) }
}
function Save-Canvas($canvas) { $canvas.bmp.Save($canvas.path, [System.Drawing.Imaging.ImageFormat]::Png); $canvas.g.Dispose(); $canvas.bmp.Dispose() }

# Image 1: real held-out validation results.
$c = New-Canvas "01-training-results.png" "#F6F3EC"; $g = $c.g
Rect $g "#1B5553" 0 0 1200 18
Text $g "The training curve, honestly." "#1A2E32" 90 78 70 $true "Georgia"
Text $g "Validation move agreement on 100,000 held-out positions" "#58706F" 93 164 27
$left=112; $top=294; $width=940; $bottom=750
foreach ($line in @(0, 1, 2, 3)) {
    $y = $bottom - ($line*140)
    $color = if ($line -eq 0) { [System.Drawing.Color]::FromArgb(181,193,190) } else { [System.Drawing.Color]::FromArgb(215,222,219) }
    $pen = [System.Drawing.Pen]::new($color, 2)
    if ($line -gt 0) { $pen.DashStyle = [System.Drawing.Drawing2D.DashStyle]::Dash }
    $g.DrawLine($pen, $left, $y, $left+$width, $y); $pen.Dispose()
    Text $g ("{0}%" -f (30+$line*10)) "#58706F" 35 ($y-16) 24
}
$values = @(42.8,44.5,43.8,44.0,45.7,44.1,44.9,45.9,45.9,45.3,46.0,46.7,46.4,46.6,46.4,46.2,46.6,46.8,46.8,46.6,46.8,47.0,47.1,47.0,47.3,47.2,47.4,47.5,47.6,47.7,47.7,47.4,48.3,48.1,47.8,48.3,48.3,48.2)
$pts=[System.Collections.Generic.List[System.Drawing.PointF]]::new()
for($i=0;$i -lt $values.Count;$i++){ $x=$left + ($i*($width/($values.Count-1))); $y=$bottom - (($values[$i]-30)*14); $pts.Add([System.Drawing.PointF]::new($x,$y)) }
$pen=[System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml("#177D71"),9); $pen.LineJoin=[System.Drawing.Drawing2D.LineJoin]::Round; $g.DrawLines($pen,$pts.ToArray()); $pen.Dispose()
foreach($idx in @(0,12,24,37)){ $b=Brush "#177D71"; $g.FillEllipse($b,$pts[$idx].X-8,$pts[$idx].Y-8,16,16); $b.Dispose() }
Text $g "42.8%" "#58706F" 112 790 24; Text $g "epoch 2" "#58706F" 112 824 22
Text $g "48.2%" "#177D71" 990 480 44 $true; Text $g "final" "#58706F" 1000 532 23
Text $g "2.0M" "#1A2E32" 100 943 62 $true; Text $g "parameters" "#58706F" 285 960 27
Text $g "5.0M" "#1A2E32" 500 943 62 $true; Text $g "training positions" "#58706F" 685 960 27
Text $g "5 ms" "#1A2E32" 100 1050 62 $true; Text $g "local inference" "#58706F" 285 1067 27
Text $g "Trained on 2400+ Lichess bullet games. This measures human-move agreement, not playing strength." "#58706F" 90 1137 22
Save-Canvas $c

# Image 2: real opening move distribution and search result.
$c = New-Canvas "02-move-selection.png" "#102225"; $g = $c.g
Text $g "What did it actually learn?" "#F6F3EC" 88 78 70 $true "Georgia"
Text $g "Real move preferences from the epoch-2 checkpoint" "#9CB8B5" 92 166 27
Text $g "FROM THE STARTING POSITION" "#6CE2C7" 90 253 24 $true
$moves = @(@("e4",36),@("d4",29),@("Nf3",13)); $y=305
foreach($m in $moves){ Text $g $m[0] "#F6F3EC" 90 $y 54 $false "Georgia"; Rect $g "#31645E" 230 ($y+12) 455 32 16; Rect $g "#6CE2C7" 230 ($y+12) ($m[1]*11.3) 32 16; Text $g ("{0}%" -f $m[1]) "#F6F3EC" 715 ($y+4) 30; $y+=70 }
Text $g "AFTER 1.e4" "#E2C477" 90 565 24 $true
$moves = @(@("...c5",28),@("...e5",14),@("...e6",13)); $y=617
foreach($m in $moves){ Text $g $m[0] "#F6F3EC" 90 $y 54 $false "Georgia"; Rect $g "#755D3A" 290 ($y+12) 455 32 16; Rect $g "#E2C477" 290 ($y+12) ($m[1]*11.3) 32 16; Text $g ("{0}%" -f $m[1]) "#F6F3EC" 775 ($y+4) 30; $y+=70 }
$pen=[System.Drawing.Pen]::new([System.Drawing.ColorTranslator]::FromHtml("#375352"),2);$g.DrawLine($pen,90,875,1110,875);$pen.Dispose()
Text $g "Then search changes the game." "#F6F3EC" 90 920 48 $true "Georgia"
Text $g "At 600ms/move, alpha-beta search beat raw policy:" "#9CB8B5" 90 990 28
Text $g "+8 =1 -0" "#6CE2C7" 90 1040 68 $true
Text $g "across 9 colour-reversed games - 94% score" "#F6F3EC" 90 1120 31
Save-Canvas $c
