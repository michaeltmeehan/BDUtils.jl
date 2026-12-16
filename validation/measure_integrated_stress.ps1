param([int[]]$Ids = @(1,2,3,4,5,6,7,8), [int]$TimeoutSeconds = 180,
      [long]$WorkingSetLimit = 2147483648, [string]$Worker = "validation/integrated_stress.jl")
$ErrorActionPreference = "Stop"
$julia = (& julia -e 'print(joinpath(Sys.BINDIR, Base.julia_exename()))').Trim()
foreach ($id in $Ids) {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $julia
    $psi.WorkingDirectory = (Get-Location).Path
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($arg in @("--project=.", $Worker, "$id")) {
        [void]$psi.ArgumentList.Add($arg)
    }
    $process = [System.Diagnostics.Process]::Start($psi)
    $stdout = $process.StandardOutput.ReadToEndAsync()
    $stderr = $process.StandardError.ReadToEndAsync()
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    [long]$peak = 0
    $limit = ""
    while (-not $process.HasExited) {
        try {
            $process.Refresh()
            $peak = [Math]::Max($peak, $process.PeakWorkingSet64)
        } catch {}
        if ($peak -gt $WorkingSetLimit) { $limit = "memory" }
        if ($watch.Elapsed.TotalSeconds -gt $TimeoutSeconds) { $limit = "time" }
        if ($limit) { $process.Kill(); break }
        Start-Sleep -Milliseconds 100
    }
    $process.WaitForExit()
    $out = $stdout.GetAwaiter().GetResult().Trim()
    $err = $stderr.GetAwaiter().GetResult().Trim()
    if ($limit -or $process.ExitCode -ne 0) {
        "id=$id failed limit=$limit exit=$($process.ExitCode) peak_working_set_bytes=$peak error=$err"
    } else {
        "$out peak_working_set_bytes=$peak"
    }
    $process.Dispose()
}
