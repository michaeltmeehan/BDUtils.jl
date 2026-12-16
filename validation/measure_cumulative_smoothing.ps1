$ErrorActionPreference = "Stop"
$julia = (& julia -e 'print(joinpath(Sys.BINDIR, Base.julia_exename()))').Trim()
foreach ($fixture in @("overlapping_cumulative_counts", "time_varying_rates")) {
    foreach ($backend in @("functional", "derivative")) {
        $psi = [System.Diagnostics.ProcessStartInfo]::new()
        $psi.FileName = $julia
        $psi.WorkingDirectory = (Get-Location).Path
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        foreach ($arg in @("--project=.", "validation/benchmark_cumulative_smoothing.jl", $fixture, $backend)) {
            [void]$psi.ArgumentList.Add($arg)
        }
        $process = [System.Diagnostics.Process]::Start($psi)
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        [long]$peak = 0
        while (-not $process.HasExited) {
            try {
                $process.Refresh()
                $peak = [Math]::Max($peak, $process.PeakWorkingSet64)
            } catch {}
            Start-Sleep -Milliseconds 100
        }
        $process.WaitForExit()
        $out = $stdout.GetAwaiter().GetResult().Trim()
        $err = $stderr.GetAwaiter().GetResult().Trim()
        if ($process.ExitCode -ne 0) { throw "$fixture $backend failed: $err" }
        "$out peak_working_set_bytes=$peak"
        $process.Dispose()
    }
}
