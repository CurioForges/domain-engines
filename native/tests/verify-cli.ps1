param(
    [Parameter(Mandatory)] [string] $Bundle,
    [Parameter(Mandatory)] [string] $Runtime
)

$ErrorActionPreference = 'Stop'
$nativeRoot = Split-Path -Parent $PSScriptRoot
$binary = Join-Path $nativeRoot 'target/debug/atelier-engines-native.exe'
$report = New-Item -ItemType Directory -Force (Join-Path $nativeRoot 'runtime/verification')
$bundlePath = (Resolve-Path -LiteralPath $Bundle).Path.Replace('\', '/')
$suite = Get-Content -LiteralPath "$Bundle/fixtures/verify.json" -Raw |
    ConvertFrom-Json -AsHashtable

foreach ($case in $suite.backends) {
    $assetId = $case.id
    $configuration = (ConvertTo-Json -InputObject $case.create -Depth 40 -Compress).
        Replace('$' + '{ROOT}', $bundlePath) | ConvertFrom-Json -AsHashtable
    if ($case.request_file) {
        $request = Get-Content -LiteralPath (Join-Path $bundlePath $case.request_file) -Raw |
            ConvertFrom-Json -AsHashtable
    } else {
        $request = (ConvertTo-Json -InputObject $case.request -Depth 40 -Compress).
            Replace('$' + '{ROOT}', $bundlePath) | ConvertFrom-Json -AsHashtable
    }
    if ($request.Contains('output_path')) {
        $request.output_path = Join-Path $report.FullName ([IO.Path]::GetFileName($request.output_path))
    }

    $run = @{
        model = $assetId
        processor = 'native_inference'
        invocations = @(@{})
        assets = @(
            @{
                processors = @('native_inference')
                plan = @{
                    model_id = $assetId
                    backend = $case.id
                    units = @(@{ id = 'weights'; native_config = $configuration })
                    steps = @(@{ id = 'infer'; unit = 'weights'; action = 'infer'; native_input = $request })
                }
            }
        )
    }
    $runFile = Join-Path $report.FullName "$assetId.run.json"
    $run | ConvertTo-Json -Depth 40 -Compress | Set-Content -LiteralPath $runFile -Encoding utf8NoBOM
    $stdout = & $binary run $Runtime $runFile 2> (Join-Path $report.FullName "$assetId.stderr.log")
    $status = $LASTEXITCODE
    $stdout | Set-Content -LiteralPath (Join-Path $report.FullName "$assetId.stdout.log")
    if ($status -ne 0) {
        throw "$assetId exited $status. See its stderr log in $($report.FullName)."
    }
    $resultLine = @($stdout | Where-Object { $_.StartsWith('{"result":') })
    if ($resultLine.Count -ne 1) {
        throw "$assetId emitted $($resultLine.Count) result records."
    }
    $record = $resultLine[0] | ConvertFrom-Json -AsHashtable
    $result = $record.result[0].data
    foreach ($expect in $case.expect) {
        $actual = $result
        foreach ($field in $expect.path.Split('.')) {
            if ($actual -is [System.Collections.IDictionary]) {
                $actual = $actual[$field]
            } else {
                $actual = $actual[[int]$field]
            }
        }
        $passed = switch ($expect.op) {
            'eq' { $null -ne $actual -and $actual -ceq $expect.value }
            'gte' { $null -ne $actual -and $actual -ge $expect.value }
            'lt' { $null -ne $actual -and $actual -lt $expect.value }
            'min_length' { $actual.Count -ge $expect.value }
            'icontains' { $actual -like "*$($expect.value)*" }
            'file_exists' { $actual -and (Test-Path -LiteralPath $actual -PathType Leaf) }
            'argmax_eq' {
                $best = 0
                for ($index = 1; $index -lt $actual.Count; $index++) {
                    if ($actual[$index] -gt $actual[$best]) { $best = $index }
                }
                $actual.Count -gt 0 -and $best -eq $expect.value
            }
            default { throw "Unsupported fixture assertion $($expect.op)." }
        }
        if (!$passed) {
            throw "$assetId failed $($expect.op) on $($expect.path)."
        }
    }
    Write-Output "$assetId passed $($case.expect.Count) checks"
}
