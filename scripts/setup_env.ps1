param(
    [switch]$CpuOnly,
    [switch]$UseMirror,
    [string]$TorchWheelPath
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "命令失败，退出码 $LASTEXITCODE：$Program $($Arguments -join ' ')"
    }
}

Push-Location $projectRoot
try {
    Invoke-Checked 'py' @('-3.11', '-m', 'venv', '.venv')
    if ($env:PIP_NO_INDEX -eq '1') {
        throw 'PIP_NO_INDEX=1，当前禁止从包索引安装。请在允许联网的终端运行，或先准备本地 wheel。'
    }
    if (($CpuOnly -and $UseMirror) -or ($TorchWheelPath -and ($CpuOnly -or $UseMirror))) {
        throw '-CpuOnly、-UseMirror 和 -TorchWheelPath 只能选择一种。'
    }
    if ($CpuOnly) {
        Invoke-Checked $python @('-m', 'pip', 'install', 'torch==2.11.0', 'torchvision==0.26.0', '--index-url', 'https://download.pytorch.org/whl/cpu')
    } elseif ($TorchWheelPath) {
        $wheel = (Resolve-Path -LiteralPath $TorchWheelPath).Path
        if ((Split-Path $wheel -Leaf) -ne 'torch-2.11.0+cu128-cp311-cp311-win_amd64.whl') {
            throw '本项目要求 Python 3.11 / Windows / CUDA 12.8 的 PyTorch 2.11.0 wheel。'
        }
        Invoke-Checked $python @('-m', 'pip', 'install', $wheel, '--index-url', 'https://mirrors.aliyun.com/pypi/simple')
        Invoke-Checked $python @('-m', 'pip', 'install', 'torchvision==0.26.0+cu128', '--no-deps', '--find-links', 'https://mirrors.aliyun.com/pytorch-wheels/cu128/', '--index-url', 'https://mirrors.aliyun.com/pypi/simple')
    } elseif ($UseMirror) {
        Invoke-Checked $python @('-m', 'pip', 'install', 'torch==2.11.0+cu128', 'torchvision==0.26.0+cu128', '--find-links', 'https://mirrors.aliyun.com/pytorch-wheels/cu128/', '--index-url', 'https://mirrors.aliyun.com/pypi/simple')
    } else {
        Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'requirements-gpu.txt')
    }
    $projectInstall = @('-m', 'pip', 'install', '-e', '.[annotation,training,evaluation]')
    if ($TorchWheelPath -or $UseMirror) { $projectInstall += @('--index-url', 'https://mirrors.aliyun.com/pypi/simple') }
    Invoke-Checked $python $projectInstall
    $checkArgs = @('-m', 'captioning.utils.env_check')
    if (-not $CpuOnly) { $checkArgs += '--require-gpu' }
    Invoke-Checked $python $checkArgs
} finally {
    Pop-Location
}
