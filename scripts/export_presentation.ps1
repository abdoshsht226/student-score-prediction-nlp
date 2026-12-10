# Render the deck with Microsoft PowerPoint: one PNG per slide (for inspection)
# and/or a PDF export. Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\export_presentation.ps1 -Pptx deck.pptx [-PngDir dir] [-Pdf out.pdf]
param(
    [Parameter(Mandatory = $true)][string]$Pptx,
    [string]$PngDir = "",
    [string]$Pdf = ""
)
$ErrorActionPreference = "Stop"
$Pptx = (Resolve-Path $Pptx).Path
$app = New-Object -ComObject PowerPoint.Application
try {
    # ReadOnly, Untitled=false, WithWindow=false
    $pres = $app.Presentations.Open($Pptx, $true, $false, $false)
    try {
        if ($PngDir) {
            New-Item -ItemType Directory -Force -Path $PngDir | Out-Null
            Get-ChildItem $PngDir -Filter "slide-*.png" | Remove-Item -Force
            foreach ($s in $pres.Slides) {
                $n = "{0:D2}" -f $s.SlideIndex
                $s.Export((Join-Path $PngDir "slide-$n.png"), "PNG", 1600, 900)
            }
            Write-Output ("exported {0} slide images to {1}" -f $pres.Slides.Count, $PngDir)
        }
        if ($Pdf) {
            $pres.SaveAs($Pdf, 32)   # ppSaveAsPDF
            Write-Output "saved PDF $Pdf"
        }
    } finally { $pres.Close() }
} finally { $app.Quit(); [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null }
