param(
    [Parameter(Mandatory=$true)][string]$Server,
    [Parameter(Mandatory=$true)][string]$PythonPath,
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [Parameter(Mandatory=$true)][string]$ImagePath,
    [Parameter(Mandatory=$true)][ValidateRange(0,15)][int]$GpuIndex,
    [Parameter(Mandatory=$true)][string]$RunName,
    [switch]$Guided,
    [switch]$SubmitTool,
    [ValidateSet(1,4)][int]$Layouts = 1,
    [ValidateRange(0,999)][int]$FirstImageIndex = 30
)
$ErrorActionPreference = 'Stop'
foreach ($value in @($Server, $PythonPath, $ModelPath, $ImagePath, $RunName)) {
    if ($value -notmatch '^[A-Za-z0-9_./:-]+$') { throw 'Unsafe argument' }
}
if ($RunName -notmatch '^g03_[0-9]{8}_[0-9]{6}_[a-z0-9_]+$') { throw 'Invalid run name' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$runDir = Join-Path $root 'research\goal03_language\runs'
$logDir = Join-Path $root '.tmp'
New-Item -ItemType Directory -Path $runDir -Force | Out-Null
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$out = Join-Path $runDir "$RunName.jsonl"
$log = Join-Path $logDir "$RunName.stderr.log"
if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath $log)) { throw 'Run already exists' }
$benchmark = [IO.File]::ReadAllText((Join-Path $root 'src\acaa_goal03\benchmark.py'))
$runner = [IO.File]::ReadAllText((Join-Path $root 'src\acaa_goal03\fast_rua.py'))
$import = 'from acaa_goal03.benchmark import make_case, semantic_check, tool_schema'
if (!$runner.Contains($import)) { throw 'Unexpected runner imports' }
$source = $benchmark + [char]10 + $runner.Replace($import, '')
$remote = @'
set -eu
idx=GPU_INDEX
line=$(nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, -v i="$idx" '{gsub(/^[ \t]+|[ \t]+$/, "", $1); if ($1 == i) print $0}')
test -n "$line" || { echo 'GPU not found' >&2; exit 31; }
uuid=$(printf '%s\n' "$line" | awk -F, '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')
used=$(printf '%s\n' "$line" | awk -F, '{gsub(/^[ \t]+|[ \t]+$/, "", $4); print $4}')
util=$(printf '%s\n' "$line" | awk -F, '{gsub(/^[ \t]+|[ \t]+$/, "", $5); print $5}')
case "$line" in *"RTX 4090"*) ;; *) echo 'Not an RTX 4090' >&2; exit 32;; esac
test "$used" -le 256 && test "$util" -le 5 || { echo "GPU busy: $line" >&2; exit 33; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
if printf '%s\n' "$apps" | grep -Fq "$uuid"; then echo "GPU has a process: $line" >&2; exit 34; fi
printf 'Preflight %s\n' "$line" >&2
exec env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 PYTHON_PATH -B - --model MODEL_PATH --image IMAGE_PATH --layouts LAYOUT_COUNT --first-image-index FIRST_IMAGE_INDEX GUIDANCE_OPTION SUBMIT_OPTION
'@
$remote = $remote.Replace('GPU_INDEX', [string]$GpuIndex).Replace('PYTHON_PATH', $PythonPath).Replace('MODEL_PATH', $ModelPath).Replace('IMAGE_PATH', $ImagePath)
$remote = $remote.Replace('GUIDANCE_OPTION', $(if ($Guided) { '--guided' } else { '' }))
$remote = $remote.Replace([string][char]13, '')
$remote = $remote.Replace('SUBMIT_OPTION', $(if ($SubmitTool) { '--submit-tool' } else { '' }))
$remote = $remote.Replace('LAYOUT_COUNT', [string]$Layouts).Replace('FIRST_IMAGE_INDEX', [string]$FirstImageIndex)
$OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$source | & ssh -o BatchMode=yes -o ConnectTimeout=10 $Server $remote 2> $log | Out-File -LiteralPath $out -Encoding utf8 -NoClobber
if ($LASTEXITCODE -ne 0) { throw "Remote pilot failed with exit code $LASTEXITCODE. Preserve the run and inspect the local log." }
Write-Host "Completed $RunName"
