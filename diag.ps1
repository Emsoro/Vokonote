<#
.SYNOPSIS
    Vokonote 启动失败兜底诊断脚本：不依赖 VC++ 运行库，也不需要编译。
    用法：powershell -ExecutionPolicy Bypass -File .\diag.ps1 [--selftest]
#>
[CmdletBinding()]
param([switch]$SelfTest)

$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$dir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$script:log = Join-Path $dir 'vokonote_diag_ps.log'

function Write-Log([string]$message) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff'), $message
    try {
        Add-Content -LiteralPath $script:log -Value $line -Encoding UTF8 -ErrorAction Stop
    } catch {
        $script:log = Join-Path $env:TEMP 'vokonote_diag_ps.log'
        Add-Content -LiteralPath $script:log -Value $line -Encoding UTF8 -ErrorAction SilentlyContinue
    }
}

Write-Log '=== Vokonote PowerShell diagnostics ==='
Write-Log "log=$script:log"
Write-Log "time=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff')"
Write-Log "os=$([Environment]::OSVersion.VersionString)"
Write-Log "os64=$([Environment]::Is64BitOperatingSystem) proc64=$([Environment]::Is64BitProcess)"
Write-Log "dir=$dir"
Write-Log "cwd=$(Get-Location)"
Write-Log "user=$env:USERNAME computer=$env:COMPUTERNAME"

$required = @(
    'Vokonote.exe',
    'onnxruntime.dll',
    'models/MoonshineStreamingMedium/encoder_model_quantized.onnx',
    'models/MoonshineStreamingMedium/decoder_model_merged_quantized.onnx',
    'models/silero-vad-onnx/silero_vad.onnx',
    'models/opus-mt-en-zh-onnx/onnx/encoder_model.onnx',
    'models/opus-mt-en-zh-onnx/onnx/decoder_model_merged.onnx',
    'models/opus-mt-en-zh-onnx/source_vocab.tsv',
    'models/opus-mt-en-zh-onnx/target_vocab.tsv'
)
foreach ($relative in $required) {
    $ok = Test-Path -LiteralPath (Join-Path $dir $relative)
    Write-Log ("file {0}: {1}" -f $relative, $(if ($ok) { 'OK' } else { 'MISSING' }))
}

foreach ($dll in @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'ucrtbase.dll')) {
    $systemPath = Join-Path $env:SystemRoot "System32\$dll"
    Write-Log ("system DLL {0}: {1}" -f $dll, $(if (Test-Path -LiteralPath $systemPath) { 'OK' } else { 'MISSING' }))
}

$exe = Join-Path $dir 'Vokonote.exe'
if (-not (Test-Path -LiteralPath $exe)) {
    Write-Log 'Vokonote.exe MISSING, cannot launch'
} else {
    $arguments = if ($SelfTest) { @('--selftest') } else { @() }
    try {
        $process = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $dir -PassThru -Wait -ErrorAction Stop
        $code = [uint32]([int64]$process.ExitCode -band 0xFFFFFFFFL)
        Write-Log ("process exit code=0x{0:X8} ({1})" -f $code, $code)
        if ($code -eq 0xC0000142) {
            Write-Log 'HINT: 0xc0000142 = DLL init failed. Usually missing VC++ 2015-2022 x64 redistributable or a broken DLL.'
        }
    } catch {
        Write-Log "Start-Process failed: $($_.Exception.Message)"
    }
}

Write-Log '=== end ==='
Write-Host "诊断日志：$script:log"
