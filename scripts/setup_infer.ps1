# 建立 Python 3.10 推理环境。界面本身继续用系统 Python。
# GitHub 在国内时通时断，所以源码先试镜像，最后才试官网。
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Get-CodeFormer {
    $dest = "third_party\CodeFormer"
    if (Test-Path "$dest\basicsr") {
        Write-Host "修脸源码已在。"
        return
    }
    New-Item -ItemType Directory -Force -Path "third_party" | Out-Null
    $clones = @(
        "https://gh-proxy.com/https://github.com/sczhou/CodeFormer.git",
        "https://ghfast.top/https://github.com/sczhou/CodeFormer.git",
        "https://ghproxy.net/https://github.com/sczhou/CodeFormer.git",
        "https://github.com/sczhou/CodeFormer.git"
    )
    foreach ($url in $clones) {
        Write-Host "尝试获取源码：$url"
        if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
        git clone --depth 1 $url $dest
        if ($LASTEXITCODE -eq 0 -and (Test-Path "$dest\basicsr")) { return }
    }
    $zips = @(
        "https://ghproxy.net/https://github.com/sczhou/CodeFormer/archive/refs/heads/master.zip",
        "https://gh-proxy.com/https://codeload.github.com/sczhou/CodeFormer/zip/refs/heads/master",
        "https://codeload.github.com/sczhou/CodeFormer/zip/refs/heads/master"
    )
    foreach ($url in $zips) {
        Write-Host "尝试下载源码压缩包：$url"
        $zip = "third_party\CodeFormer.zip"
        $unpack = "third_party\srczip"
        try {
            if (Test-Path $unpack) { Remove-Item -Recurse -Force $unpack }
            Invoke-WebRequest -Uri $url -OutFile $zip -TimeoutSec 180
            Expand-Archive -Force $zip $unpack
            $folder = Get-ChildItem $unpack -Directory | Select-Object -First 1
            if ($null -eq $folder) { continue }
            if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
            Move-Item $folder.FullName $dest
            if (Test-Path "$dest\basicsr") { return }
        } catch {
            Write-Host $_.Exception.Message
        }
    }
    throw "源码没有下载下来。请让已经下好的人把 third_party\CodeFormer 整个文件夹用网盘或微信发过来，放到同一位置。"
}

Get-CodeFormer

$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) { throw "没有找到 Python 启动器 py。" }
& py -3.10 -c "import sys; print(sys.version)"
if ($LASTEXITCODE -ne 0) { throw "需要先安装 Python 3.10。推理环境不要用 3.13。" }

if (-not (Test-Path "venv-infer\Scripts\python.exe")) {
    & py -3.10 -m venv venv-infer
}
& ".\venv-infer\Scripts\python.exe" -m pip install -U pip
& ".\venv-infer\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
& ".\venv-infer\Scripts\python.exe" -m pip install -r "third_party\CodeFormer\requirements.txt"

Write-Host "推理环境已就绪。回到界面点「下载模型」。GitHub 打不开时，下载会自动改走国内镜像。"
