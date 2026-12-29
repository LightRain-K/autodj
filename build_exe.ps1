param([switch]$CopyMusic)

# Build autodj.exe (one-folder, no torch).
# Usage: powershell -ExecutionPolicy Bypass -File build_exe.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "missing .venv" }

if (-not (Test-Path "ranker.onnx")) {
    throw "missing ranker.onnx: run robot python export_ranker_onnx.py"
}

Get-Process autodj -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 500
Remove-Item -Recurse -Force build, dist -ErrorAction SilentlyContinue

& $py -m PyInstaller --noconfirm --clean --name autodj --windowed --onedir `
    --exclude-module torch --exclude-module transformers --exclude-module demucs `
    --exclude-module matplotlib --exclude-module tkinter --exclude-module IPython `
    --exclude-module sklearn --exclude-module pandas --exclude-module narwhals `
    --exclude-module pytest --exclude-module _pytest --exclude-module pygments `
    --exclude-module onnxruntime.transformers --exclude-module onnxruntime.tools `
    --exclude-module onnxruntime.datasets --exclude-module onnxruntime.quantization `
    --collect-binaries sounddevice --collect-data sounddevice `
    --collect-binaries soundfile --collect-data soundfile `
    app_launcher.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$dst = "dist\autodj"
$files = @(
    "ranker.onnx", "ranker_meta.json", "pointmodel.json",
    "raveform_prior.json",
    "windows.npz", "embeddings.npz", "vocals.npz", "bands.npz",
    "library.db", "library.online.json"
)
foreach ($f in $files) {
    if (Test-Path $f) { Copy-Item $f (Join-Path $dst $f) -Force }
}

# data/ и tools/ нужны frozen-приложению (ROOT=parents[1] указывает в _internal);
# runtime/ и models/ кладём рядом с exe, как в портативной сборке.
foreach ($d in @("data", "tools")) {
    if (Test-Path $d) {
        $to = Join-Path $dst "_internal\$d"
        if (Test-Path $to) { Remove-Item $to -Recurse -Force -ErrorAction SilentlyContinue }
        Copy-Item $d $to -Recurse -Force
    }
}
foreach ($d in @("runtime", "models")) {
    if (Test-Path $d) {
        $to = Join-Path $dst $d
        if (Test-Path $to) { Remove-Item $to -Recurse -Force -ErrorAction SilentlyContinue }
        Copy-Item $d $to -Recurse -Force
    }
}

# Музыка: по умолчанию junction на папку проекта (без копирования 5 ГБ).
# Для переноса на другой ПК: -CopyMusic (или скопировать music\ вручную).
$musicDst = Join-Path $dst "music"
if ($CopyMusic) {
    if (Test-Path $musicDst) { Remove-Item $musicDst -Recurse -Force -ErrorAction SilentlyContinue }
    Copy-Item "music" $musicDst -Recurse -Force
} elseif (-not (Test-Path $musicDst)) {
    New-Item -ItemType Junction -Path $musicDst -Target (Join-Path $PSScriptRoot "music") | Out-Null
}

# Qt: приложение рисует только виджетами. Quick/Qml/Pdf/OpenGL/Svg не нужны —
# убираем их, чтобы папка была заметно легче (около 40 МБ).
$qt = Join-Path $dst "_internal\PySide6"
$qtTrim = @(
    "opengl32sw.dll", "Qt6Quick.dll", "Qt6Qml.dll", "Qt6QmlModels.dll",
    "Qt6QmlMeta.dll", "Qt6QmlWorkerScript.dll", "Qt6Pdf.dll",
    "Qt6OpenGL.dll", "Qt6Svg.dll", "Qt6VirtualKeyboard.dll"
)
foreach ($name in $qtTrim) {
    $p = Join-Path $qt $name
    if (Test-Path $p) { Remove-Item $p -Force }
}
foreach ($rel in @("plugins\iconengines\qsvgicon.dll",
                   "plugins\imageformats\qsvg.dll")) {
    $p = Join-Path $qt $rel
    if (Test-Path $p) { Remove-Item $p -Force }
}

Write-Host ""
Write-Host "done: $((Resolve-Path "$dst\autodj.exe").Path)"
if ($CopyMusic) { Write-Host "music copied into the folder" }
else { Write-Host "music is a junction; use -CopyMusic for a USB/another PC" }
