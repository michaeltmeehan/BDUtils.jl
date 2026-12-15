$ErrorActionPreference = "Stop"
$juliaPath = (Get-Command julia).Source
$cases = @(
    @{ Fixture = "overlapping_cumulative_counts"; Cutoff = 20 },
    @{ Fixture = "overlapping_cumulative_counts"; Cutoff = 40 },
    @{ Fixture = "overlapping_cumulative_counts"; Cutoff = 80 },
    @{ Fixture = "time_varying_rates"; Cutoff = 20 },
    @{ Fixture = "time_varying_rates"; Cutoff = 40 },
    @{ Fixture = "time_varying_rates"; Cutoff = 80 }
)

"Julia path: $juliaPath"
"Method: each scenario runs in a separate Julia process; WMI samples the Julia child process PeakWorkingSetSize (reported in KB) and converts it to bytes. Peak includes Julia startup/package loading; elapsed time and allocation values are warmed steady-state measurements."

foreach ($case in $cases) {
    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = $juliaPath
    $psi.WorkingDirectory = (Get-Location).Path
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    [void]$psi.ArgumentList.Add("--project=.")
    [void]$psi.ArgumentList.Add("validation/analytical_recovery_assessment.jl")
    [void]$psi.ArgumentList.Add("--finite")
    [void]$psi.ArgumentList.Add($case.Fixture)
    [void]$psi.ArgumentList.Add([string]$case.Cutoff)

    $process = [System.Diagnostics.Process]::Start($psi)
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    [long]$peakWorkingSetBytes = 0
    $childFilter = "ParentProcessId = $($process.Id)"
    while (-not $process.HasExited) {
        foreach ($child in Get-CimInstance Win32_Process -Filter $childFilter -ErrorAction SilentlyContinue) {
            if ($child.ExecutablePath -like "*\julia.exe") {
                # WMI reports PeakWorkingSetSize in KB; multiply to bytes.
                [long]$candidate = [long]$child.PeakWorkingSetSize * 1024
                if ($candidate -gt $peakWorkingSetBytes) {
                    $peakWorkingSetBytes = $candidate
                }
            }
        }
        Start-Sleep -Milliseconds 25
    }
    $process.WaitForExit()
    $stdout = $stdoutTask.GetAwaiter().GetResult().Trim()
    $stderr = $stderrTask.GetAwaiter().GetResult().Trim()
    if ($process.ExitCode -ne 0) {
        throw "Scenario $($case.Fixture) cutoff $($case.Cutoff) failed (exit $($process.ExitCode)): $stderr`n$stdout"
    }
    "{0} peak_working_set_bytes={1}" -f $stdout, $peakWorkingSetBytes
    $process.Dispose()
}
