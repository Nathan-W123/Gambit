Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot
$transcriptPath = Join-Path $root "assets\linkedin\live-game-transcript.txt"
$output = Join-Path $root "assets\linkedin\03-live-game-board-and-terminal.png"
$lines = Get-Content -LiteralPath $transcriptPath
$fenLine = $lines | Where-Object { $_ -like "fen:*" } | Select-Object -First 1
$fen = $fenLine.Substring(5).Split(" ")[0]
$ranks = $fen.Split("/")

function New-Font([string]$name, [float]$size, [System.Drawing.FontStyle]$style = [System.Drawing.FontStyle]::Regular) {
    [System.Drawing.Font]::new($name, $size, $style, [System.Drawing.GraphicsUnit]::Pixel)
}
function New-Brush([string]$hex) { [System.Drawing.SolidBrush]::new([System.Drawing.ColorTranslator]::FromHtml($hex)) }

$canvas = [System.Drawing.Bitmap]::new(1800, 1080)
$g = [System.Drawing.Graphics]::FromImage($canvas)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$g.Clear([System.Drawing.ColorTranslator]::FromHtml("#0B1114"))

$title = New-Font "Arial" 31 ([System.Drawing.FontStyle]::Bold)
$label = New-Font "Consolas" 18
$piece = New-Font "Segoe UI Symbol" 79
$terminalTitle = New-Font "Consolas" 19 ([System.Drawing.FontStyle]::Regular)
$terminal = New-Font "Consolas" 16
$white = New-Brush "#E8F1EF"; $muted = New-Brush "#A8C1BD"; $green = New-Brush "#71E0C4"; $gold = New-Brush "#E2C477"; $ink = New-Brush "#13202A"; $cmd = New-Brush "#D0D0D0"

$sq = 98; $left = 78; $top = 82
$light = "#E5DBC9"; $dark = "#75573F"
$blackGlyph = @{ "p"=0x265F; "n"=0x265E; "b"=0x265D; "r"=0x265C; "q"=0x265B; "k"=0x265A }
$pieceFormat = [System.Drawing.StringFormat]::new()
$pieceFormat.Alignment = [System.Drawing.StringAlignment]::Center
$pieceFormat.LineAlignment = [System.Drawing.StringAlignment]::Center
$pieceOutline = New-Brush "#26383A"
for ($rankIndex = 0; $rankIndex -lt 8; $rankIndex++) {
    for ($file = 0; $file -lt 8; $file++) {
        $color = if ((($rankIndex + $file) % 2) -eq 0) { $light } else { $dark }
        $fill = New-Brush $color
        $g.FillRectangle($fill, $left + ($file * $sq), $top + ($rankIndex * $sq), $sq, $sq)
        $fill.Dispose()
    }
}
for ($rankIndex = 0; $rankIndex -lt 8; $rankIndex++) {
    $fileIndex = 0
    foreach ($char in $ranks[$rankIndex].ToCharArray()) {
        if ([char]::IsDigit($char)) { $fileIndex += [int][char]::GetNumericValue($char); continue }
        $x = $left + ($fileIndex * $sq); $y = $top + ($rankIndex * $sq)
        $isWhite = [char]::IsUpper($char)
        $pieceColor = if ($isWhite) { $white } else { $ink }
        $code = $blackGlyph[$char.ToString().ToLowerInvariant()]
        if ($isWhite) { $code -= 6 }
        $glyph = [string][char]$code
        $center = [System.Drawing.RectangleF]::new($x, $y - 3, $sq, $sq)
        if ($isWhite) {
            # A restrained outline keeps white pieces visible on light squares.
            foreach ($offset in @(@(-2, 0), @(2, 0), @(0, -2), @(0, 2))) {
                $outlineRect = [System.Drawing.RectangleF]::new($x + $offset[0], $y - 3 + $offset[1], $sq, $sq)
                $g.DrawString($glyph, $piece, $pieceOutline, $outlineRect, $pieceFormat)
            }
        }
        $g.DrawString($glyph, $piece, $pieceColor, $center, $pieceFormat)
        $fileIndex++
    }
}
for ($i = 0; $i -lt 8; $i++) {
    $g.DrawString((8-$i).ToString(), $label, $muted, 42, $top + ($i*$sq) + 37)
    $g.DrawString(([char](97+$i)).ToString(), $label, $muted, $left + ($i*$sq) + 41, $top + 8*$sq + 10)
}

$panelBrush = New-Brush "#050505"; $g.FillRectangle($panelBrush, 928, 38, 800, 926); $panelBrush.Dispose()
$g.DrawString("C:\Users\nward\Projects\Chess AI\chess-ml>", $terminalTitle, $cmd, 968, 78)
$g.DrawString(".venv\Scripts\python.exe tools\capture_live_game.py", $terminalTitle, $cmd, 968, 110)
$g.DrawString("checkpoints\bullet2400-6x128\latest.onnx --plies 28 --budget-ms 100", $terminalTitle, $cmd, 968, 142)
$g.DrawString("", $terminalTitle, $cmd, 968, 174)

$moveLines = $lines | Where-Object { $_ -match "^\s*\d+[WB]" } | Select-Object -Last 20
$g.DrawString("chess-ml local self-play", $terminal, $cmd, 968, 190)
$g.DrawString("checkpoint: latest.onnx", $terminal, $cmd, 968, 218)
$g.DrawString("both sides: alpha-beta search | budget: 100 ms/move", $terminal, $cmd, 968, 246)
$y = 286
foreach ($line in $moveLines) {
    $g.DrawString($line, $terminal, $cmd, 968, $y); $y += 28
}
$status = $lines | Where-Object { $_ -like "status:*" } | Select-Object -First 1
$g.DrawString($status, $terminal, $cmd, 968, 885)
$g.DrawString("C:\Users\nward\Projects\Chess AI\chess-ml>", $terminal, $cmd, 968, 925)

$pieceFormat.Dispose(); $pieceOutline.Dispose()
foreach ($resource in @($title, $label, $piece, $terminalTitle, $terminal, $white, $muted, $green, $gold, $ink, $cmd)) { $resource.Dispose() }
$g.Dispose(); $canvas.Save($output, [System.Drawing.Imaging.ImageFormat]::Png); $canvas.Dispose()
Write-Output $output
