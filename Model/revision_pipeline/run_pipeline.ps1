[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]*$')]
    [string]$RunId,

    [ValidateSet('80-10-10', '70-10-20')]
    [string[]]$SplitConfigs = @('80-10-10', '70-10-20'),

    [int[]]$Seeds = @(42),

    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto',

    [string]$RawDir,

    [string]$ProcessedRoot,

    [string]$MissingSeedsReason = ''
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if ([string]::IsNullOrWhiteSpace($RawDir)) {
    $RawDir = Join-Path $projectRoot 'data\retailrocket\raw'
}
if ([string]::IsNullOrWhiteSpace($ProcessedRoot)) {
    $ProcessedRoot = Join-Path $projectRoot 'data\retailrocket\processed'
}
$RawDir = [System.IO.Path]::GetFullPath($RawDir)
$ProcessedRoot = [System.IO.Path]::GetFullPath($ProcessedRoot)
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
$main = Join-Path $projectRoot 'Model\revision_pipeline\main.py'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python executable not found: $python"
}
if ($SplitConfigs.Count -ne @($SplitConfigs | Select-Object -Unique).Count) {
    throw 'SplitConfigs must not contain duplicates.'
}
if ($Seeds.Count -lt 1 -or ($Seeds | Where-Object { $_ -lt 0 }).Count -gt 0) {
    throw 'Seeds must contain non-negative integers.'
}

$script:StageRecords = New-Object 'System.Collections.Generic.List[object]'
$startUtc = [DateTime]::UtcNow
$runToken = $startUtc.ToString('yyyyMMddTHHmmssfffZ')
$summaryDir = Join-Path $ProcessedRoot 'pipeline_run_summaries'
$summaryBase = Join-Path $summaryDir "${RunId}_${runToken}"
$summaryJsonPath = "$($summaryBase).json"
$summaryCsvPath = "$($summaryBase).csv"
$totalWatch = [System.Diagnostics.Stopwatch]::StartNew()
$complete = $false
$fatalError = $null

function Invoke-PipelineStage {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Stage,

        [string]$SplitConfig = '',

        [object]$Seed = $null,

        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,

        [Parameter(Mandatory = $true)]
        [string[]]$ExpectedOutputs
    )

    $stageStartUtc = [DateTime]::UtcNow
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    $status = 'failed'
    $errorMessage = ''
    $missingOutputs = @(
        $ExpectedOutputs | Where-Object {
            -not (Test-Path -LiteralPath $_)
        }
    )
    $wasReusable = $ExpectedOutputs.Count -gt 0 -and $missingOutputs.Count -eq 0

    try {
        & $python @Arguments
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            throw "Python exited with code $exitCode."
        }
        if ($wasReusable) {
            $status = 'reused'
        }
        else {
            $status = 'completed'
        }
    }
    catch {
        $errorMessage = $_.Exception.Message
        throw
    }
    finally {
        $watch.Stop()
        $script:StageRecords.Add(
            [pscustomobject][ordered]@{
                stage = $Stage
                split_config = $SplitConfig
                seed = $Seed
                status = $status
                started_at_utc = $stageStartUtc.ToString('o')
                finished_at_utc = [DateTime]::UtcNow.ToString('o')
                elapsed_seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 3)
                output_paths = $ExpectedOutputs -join ';'
                command = ($Arguments -join ' ')
                error = $errorMessage
            }
        )
    }
}

try {
    $preprocessArgs = @(
        $main, 'preprocess',
        '--run-id', $RunId,
        '--raw-dir', $RawDir,
        '--processed-root', $ProcessedRoot
    )
    Invoke-PipelineStage `
        -Stage 'preprocess' `
        -Arguments $preprocessArgs `
        -ExpectedOutputs @((Join-Path $ProcessedRoot $RunId))

    foreach ($splitConfig in $SplitConfigs) {
        foreach ($seed in $Seeds) {
            $seedText = [string]$seed
            $splitDir = Join-Path $ProcessedRoot "$RunId\split_$splitConfig"
            $retrieveDir = Join-Path $splitDir "retrieve\seed_$seedText"
            $rankOutputs = @(
                (Join-Path $splitDir "rank\loss_infonce\graph_ui_only\seed_$seedText"),
                (Join-Path $splitDir "rank\loss_infonce\graph_ui_item_category\seed_$seedText"),
                (Join-Path $splitDir "rank\loss_bpr\graph_ui_only\seed_$seedText"),
                (Join-Path $splitDir "rank\loss_bpr\graph_ui_item_category\seed_$seedText")
            )
            $categoryOutput = Join-Path $splitDir "category_ablation\seed_$seedText"
            $comparisonOutput = Join-Path $splitDir "model_comparison\seed_$seedText"
            $inventoryOutput = Join-Path $splitDir "inventory\seed_$seedText"
            $finalTestOutput = Join-Path $splitDir "final_test\seed_$seedText"

            $retrieveArgs = @(
                $main, 'retrieve',
                '--run-id', $RunId,
                '--split-config', $splitConfig,
                '--processed-root', $ProcessedRoot,
                '--seed', $seedText,
                '--device', $Device
            )
            Invoke-PipelineStage `
                -Stage 'retrieve' `
                -SplitConfig $splitConfig `
                -Seed $seed `
                -Arguments $retrieveArgs `
                -ExpectedOutputs @($retrieveDir)

            $rankArgs = @(
                $main, 'rank-train',
                '--run-id', $RunId,
                '--split-config', $splitConfig,
                '--processed-root', $ProcessedRoot,
                '--seed', $seedText,
                '--device', $Device
            )
            Invoke-PipelineStage `
                -Stage 'rank-train' `
                -SplitConfig $splitConfig `
                -Seed $seed `
                -Arguments $rankArgs `
                -ExpectedOutputs $rankOutputs

            $categoryArgs = @(
                $main, 'category-ablation',
                '--run-id', $RunId,
                '--split-config', $splitConfig,
                '--processed-root', $ProcessedRoot,
                '--seed', $seedText
            )
            Invoke-PipelineStage `
                -Stage 'category-ablation' `
                -SplitConfig $splitConfig `
                -Seed $seed `
                -Arguments $categoryArgs `
                -ExpectedOutputs @($categoryOutput)

            $comparisonArgs = @(
                $main, 'model-compare',
                '--run-id', $RunId,
                '--split-config', $splitConfig,
                '--processed-root', $ProcessedRoot,
                '--seed', $seedText
            )
            Invoke-PipelineStage `
                -Stage 'model-compare' `
                -SplitConfig $splitConfig `
                -Seed $seed `
                -Arguments $comparisonArgs `
                -ExpectedOutputs @($comparisonOutput)

            $inventoryArgs = @(
                $main, 'inventory-eval',
                '--run-id', $RunId,
                '--split-config', $splitConfig,
                '--processed-root', $ProcessedRoot,
                '--seed', $seedText
            )
            Invoke-PipelineStage `
                -Stage 'inventory-eval' `
                -SplitConfig $splitConfig `
                -Seed $seed `
                -Arguments $inventoryArgs `
                -ExpectedOutputs @($inventoryOutput)

            $finalTestArgs = @(
                $main, 'final-test',
                '--run-id', $RunId,
                '--split-config', $splitConfig,
                '--processed-root', $ProcessedRoot,
                '--seed', $seedText
            )
            Invoke-PipelineStage `
                -Stage 'final-test' `
                -SplitConfig $splitConfig `
                -Seed $seed `
                -Arguments $finalTestArgs `
                -ExpectedOutputs @($finalTestOutput)
        }
    }

    $seedArgs = @($Seeds | ForEach-Object { [string]$_ })
    $reportOutput = Join-Path $ProcessedRoot "$RunId\reports"
    $figuresOutput = Join-Path $ProcessedRoot "$RunId\figures"
    $reportArgs = @(
        $main, 'report',
        '--run-id', $RunId,
        '--processed-root', $ProcessedRoot,
        '--split-configs'
    ) + @($SplitConfigs) + @('--seeds') + $seedArgs
    Invoke-PipelineStage `
        -Stage 'report' `
        -Arguments $reportArgs `
        -ExpectedOutputs @($reportOutput, $figuresOutput)

    $hasBothSplits = ('80-10-10' -in $SplitConfigs) -and ('70-10-20' -in $SplitConfigs)
    $hasAllSeeds = (42 -in $Seeds) -and (43 -in $Seeds) -and (44 -in $Seeds)
    if ($hasBothSplits -and ($hasAllSeeds -or -not [string]::IsNullOrWhiteSpace($MissingSeedsReason))) {
        $verifyArgs = @(
            $main, 'verify',
            '--run-id', $RunId,
            '--processed-root', $ProcessedRoot,
            '--split-configs'
        ) + @($SplitConfigs) + @('--seeds') + $seedArgs
        if (-not [string]::IsNullOrWhiteSpace($MissingSeedsReason)) {
            $verifyArgs += @('--missing-seeds-reason', $MissingSeedsReason)
        }
        $completeOutput = Join-Path $ProcessedRoot "$RunId\complete.json"
        Invoke-PipelineStage `
            -Stage 'verify' `
            -Arguments $verifyArgs `
            -ExpectedOutputs @($completeOutput)
    }

    $complete = $true
}
catch {
    $fatalError = $_.Exception.Message
}
finally {
    $totalWatch.Stop()
    $finishedUtc = [DateTime]::UtcNow
    New-Item -ItemType Directory -Path $summaryDir -Force | Out-Null
    $summary = [ordered]@{
        run_id = $RunId
        status = if ($complete) { 'completed' } else { 'failed' }
        complete = $complete
        started_at_utc = $startUtc.ToString('o')
        finished_at_utc = $finishedUtc.ToString('o')
        total_elapsed_seconds = [Math]::Round($totalWatch.Elapsed.TotalSeconds, 3)
        split_configs = @($SplitConfigs)
        seeds = @($Seeds)
        device = $Device
        error = $fatalError
        stages = @($script:StageRecords.ToArray())
    }
    $summary | ConvertTo-Json -Depth 8 |
        Set-Content -LiteralPath $summaryJsonPath -Encoding UTF8
    $script:StageRecords |
        Export-Csv -LiteralPath $summaryCsvPath -NoTypeInformation -Encoding UTF8
}

if (-not $complete) {
    throw "Pipeline failed. Run summary: $summaryJsonPath. Error: $fatalError"
}

Write-Host "Pipeline complete: $RunId"
Write-Host ("Total elapsed: {0:N2} minutes" -f ($totalWatch.Elapsed.TotalMinutes))
Write-Host "Run summary: $summaryJsonPath"
Write-Host "Stage timings: $summaryCsvPath"
