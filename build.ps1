<#
.SYNOPSIS
    Vokonote 一键构建脚本（CMake + Visual Studio 2022）。

.EXAMPLE
    .\build.ps1
    配置并构建 release 版本（Moonshine），产物在 release\。

.EXAMPLE
    .\build.ps1 -Clean -SelfTest
    清理后完整重建，并运行 Vokonote.exe --selftest 验证 WAML 与模型加载。

.EXAMPLE
    .\build.ps1 -Config Debug -Run
    构建 Debug 版本并启动程序。
#>
[CmdletBinding()]
param(
    [ValidateSet('Debug', 'Release', 'RelWithDebInfo', 'MinSizeRel')]
    [string]$Config = 'Release',
    # Empty means "the sibling ../Werfs checkout"; -WuiRoot overrides it.
    [string]$WuiRoot = '',
    [string]$Generator = 'Visual Studio 17 2022',
    [string]$Platform = 'x64',
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [switch]$UseVcpkgOrt,
    [switch]$Clean,
    [switch]$SelfTest,
    [switch]$Run
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
# Default is the sibling checkout; make it absolute so the script works from any cwd.
if ([string]::IsNullOrWhiteSpace($WuiRoot)) { $WuiRoot = Join-Path $root '..\Werfs' }
$WuiRoot = [System.IO.Path]::GetFullPath($WuiRoot)
$buildDir = Join-Path $root 'build\release'
$exeDir = Join-Path $root 'release'
$exe = Join-Path $exeDir 'Vokonote.exe'

function Write-Step([string]$message) {
    Write-Host "`n==> $message" -ForegroundColor Cyan
}

function Assert-LastExit([string]$step) {
    if ($LASTEXITCODE -ne 0) {
        throw "$step 失败（退出码 $LASTEXITCODE）"
    }
}

# ---------------------------------------------------------------------------
# 前置检查
# ---------------------------------------------------------------------------
# CMake does not have to be installed system-wide: Visual Studio 2022 ships its own
# copy (plus Ninja). Fall back to it when PATH has none.
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vsPath = $null
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * `
            -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    $vsCMakeBin = if ($vsPath) {
        Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
    } else { '' }
    if (-not $vsCMakeBin -or -not (Test-Path (Join-Path $vsCMakeBin 'cmake.exe'))) {
        throw '未找到 cmake：请安装 CMake 3.25+ 并加入 PATH，或安装带 C++ 工作负载的 Visual Studio 2022。'
    }
    $env:PATH = "$vsCMakeBin;$(Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja');$env:PATH"
    Write-Host "使用 Visual Studio 自带 CMake：$vsCMakeBin" -ForegroundColor DarkGray
}

if (-not (Test-Path -LiteralPath $WuiRoot)) {
    throw "Werfs 框架目录不存在：$WuiRoot。请用 -WuiRoot 指定正确路径。"
}

# CMake 的 POST_BUILD 会复制这些文件；缺失会在编译时失败，提前给出提示。
$requiredModels = @(
    'models/MoonshineStreamingMedium/encoder_model_quantized.onnx',
    'models/MoonshineStreamingMedium/decoder_model_merged_quantized.onnx',
    'models/silero-vad-onnx/silero_vad.onnx',
    'models/opus-mt-en-zh-onnx/onnx/encoder_model.onnx',
    'models/opus-mt-en-zh-onnx/onnx/decoder_model_merged.onnx',
    'models/opus-mt-en-zh-onnx/source_vocab.tsv',
    'models/opus-mt-en-zh-onnx/target_vocab.tsv',
    'models/test_output.wav'
)
$missing = @($requiredModels | Where-Object { -not (Test-Path -LiteralPath (Join-Path $root $_)) })
if ($missing.Count -gt 0) {
    throw "缺少模型文件：`n  $($missing -join "`n  ")`n请按 README 获取 models/ 后重试。"
}

# ---------------------------------------------------------------------------
# 配置 / 编译
# ---------------------------------------------------------------------------
if ($Clean) {
    foreach ($dir in @($buildDir, $exeDir)) {
        if (Test-Path -LiteralPath $dir) {
            Write-Step "清理 $dir"
            Remove-Item -LiteralPath $dir -Recurse -Force
        }
    }
}

# 旧缓存（例如项目从 ChatRepo 改名前的 build 目录）会让 CMake 直接报错，自动清理。
$cacheFile = Join-Path $buildDir 'CMakeCache.txt'
if (Test-Path -LiteralPath $cacheFile) {
    $homeLine = Select-String -LiteralPath $cacheFile -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=' |
                Select-Object -First 1
    if ($homeLine) {
        $cachedHome = $homeLine.Line.Split('=', 2)[1]
        if ([System.IO.Path]::GetFullPath($cachedHome) -ne [System.IO.Path]::GetFullPath($root)) {
            Write-Host "检测到旧 CMake 缓存（$cachedHome），自动清理 build 目录。" -ForegroundColor Yellow
            Remove-Item -LiteralPath $buildDir -Recurse -Force
        }
    }
}

$cmakeArgs = @('-S', $root, '-B', $buildDir, '-G', $Generator, '-A', $Platform,
               "-DWUI_ROOT:PATH=$WuiRoot",
               "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE:PATH=$exeDir",
               "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY:PATH=$exeDir")
if ($UseVcpkgOrt) {
    if ([string]::IsNullOrWhiteSpace($VcpkgRoot)) {
        throw '使用 -UseVcpkgOrt 需要设置 VCPKG_ROOT 或传入 -VcpkgRoot。'
    }
    $toolchain = Join-Path $VcpkgRoot 'scripts/buildsystems/vcpkg.cmake'
    if (-not (Test-Path -LiteralPath $toolchain)) {
        throw "未找到 vcpkg 工具链：$toolchain"
    }
    $cmakeArgs += "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=$toolchain"
    $cmakeArgs += '-DVCPKG_TARGET_TRIPLET=x64-windows-static'
    $cmakeArgs += '-DUSE_VCPKG_ORT=ON'
    Write-Step "使用 vcpkg 静态 ONNX Runtime（$VcpkgRoot）"
}
Write-Step "配置 CMake（$Config / $Generator / $Platform）"
& cmake @cmakeArgs
Assert-LastExit 'CMake 配置'

Write-Step "编译 $Config"
& cmake --build $buildDir --config $Config
Assert-LastExit '编译'

if (-not (Test-Path -LiteralPath $exe)) {
    throw "编译完成但未找到 $exe"
}
Write-Host "产物目录：$exeDir" -ForegroundColor Green
Write-Host "ASR 后端：Moonshine streaming-medium" -ForegroundColor Green

# ---------------------------------------------------------------------------
# 可选：自检 / 启动
# ---------------------------------------------------------------------------
if ($SelfTest) {
    Write-Step '运行自检（--selftest）'
    & $exe --selftest
    Assert-LastExit '自检'
    Write-Host "自检日志：$exeDir\vokonote.log" -ForegroundColor Green
}

if ($Run) {
    Write-Step '启动 Vokonote'
    Start-Process -FilePath $exe -WorkingDirectory $exeDir
}
