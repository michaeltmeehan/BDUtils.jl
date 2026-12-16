param([int]$TimeoutSeconds=120, [long]$WorkingSetLimit=1073741824)
$ErrorActionPreference="Stop"
$julia=(& julia -e 'print(joinpath(Sys.BINDIR, Base.julia_exename()))').Trim()
foreach($mode in @("distinct","identical")) {
    foreach($p in 0..6) {
        $psi=[Diagnostics.ProcessStartInfo]::new()
        $psi.FileName=$julia; $psi.WorkingDirectory=(Get-Location).Path
        $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true
        $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true
        foreach($arg in @("--project=.","validation/positive_representation_growth.jl","$p",$mode)) {
            [void]$psi.ArgumentList.Add($arg)
        }
        $proc=[Diagnostics.Process]::Start($psi)
        $out=$proc.StandardOutput.ReadToEndAsync(); $err=$proc.StandardError.ReadToEndAsync()
        $watch=[Diagnostics.Stopwatch]::StartNew(); [long]$peak=0; $limit=""
        while(-not $proc.HasExited) {
            try { $proc.Refresh(); $peak=[Math]::Max($peak,$proc.PeakWorkingSet64) } catch {}
            if($peak -gt $WorkingSetLimit) { $limit="memory" }
            if($watch.Elapsed.TotalSeconds -gt $TimeoutSeconds) { $limit="time" }
            if($limit) { $proc.Kill(); break }
            Start-Sleep -Milliseconds 100
        }
        $proc.WaitForExit()
        $o=$out.GetAwaiter().GetResult().Trim(); $e=$err.GetAwaiter().GetResult().Trim()
        if($limit -or $proc.ExitCode -ne 0) { "P=$p mode=$mode failed limit=$limit exit=$($proc.ExitCode) peak_working_set_bytes=$peak error=$e" }
        else { "$o peak_working_set_bytes=$peak" }
        $proc.Dispose()
    }
}
