#Requires -Version 5.1
<#
.SYNOPSIS
Starts the local EcoSort API and frontend without installing or generating artifacts.
.EXAMPLE
.\scripts\start.ps1 -Mode ProductionPreview
#>
[CmdletBinding()]
param(
    [ValidateSet('Development', 'ProductionPreview')]
    [string]$Mode = 'Development',
    [ValidateRange(10, 300)]
    [int]$StartupTimeoutSeconds = 60
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$frontendRoot = Join-Path $repositoryRoot 'frontend'
$pythonExecutable = Join-Path $repositoryRoot '.venv\Scripts\python.exe'
$viteScript = Join-Path $frontendRoot 'node_modules\vite\bin\vite.js'
$processGroup = $null
$exitCode = 0

function Quote-Literal([string]$Value) { return "'" + $Value.Replace("'", "''") + "'" }

function Get-HttpStatus([string]$Url) {
    $response = $null
    try {
        $request = [System.Net.HttpWebRequest]::Create($Url)
        $request.Proxy = $null
        $request.Timeout = 1000
        $request.KeepAlive = $false
        $response = $request.GetResponse()
        return [int]$response.StatusCode
    } catch [System.Net.WebException] {
        $response = $_.Exception.Response
        if ($response) { return [int]$response.StatusCode }
        return 0
    } finally {
        if ($response) { $response.Close() }
    }
}

function Get-LogTail([string]$Path) {
    if (Test-Path -LiteralPath $Path) { return (Get-Content -LiteralPath $Path -Tail 12) -join "`n" }
    return 'No process output was recorded.'
}

try {
    if ($env:OS -ne 'Windows_NT') { throw 'This launcher requires Windows PowerShell. Use the manual README commands on other platforms.' }
    if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) {
        throw "Missing .venv. Create it with Python 3.11.9 and install requirements.txt; see README.md. Repository: $repositoryRoot"
    }
    & $pythonExecutable -c "import sys; assert sys.version_info[:3] == (3, 11, 9), 'Python 3.11.9 is required'; assert sys.prefix != sys.base_prefix, 'Use the local virtual environment'; import fastapi, uvicorn"
    if ($LASTEXITCODE -ne 0) { throw 'The Python 3.11.9 virtual environment or API dependencies are invalid. See README.md installation instructions.' }
    $nodeExecutable = (Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue).Source
    $npmExecutable = (Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue).Source
    if (-not $nodeExecutable -or -not $npmExecutable) { throw 'Node.js and npm are required. Install Node 24 LTS (reference: 24.14.1, npm 11.11.0).' }
    $nodeVersion = (& $nodeExecutable --version).Trim()
    if ($LASTEXITCODE -ne 0 -or $nodeVersion -notmatch '^v(\d+)\.') { throw 'Could not verify Node.js.' }
    $nodeMajor = [int]$Matches[1]
    if ($nodeMajor -ne 24 -and $nodeMajor -lt 26) { throw "Unsupported Node $nodeVersion. Use Node 24 LTS or Node 26+; Node 24.14.1 is the reference environment." }
    $npmVersion = (& $npmExecutable --version).Trim()
    if ($LASTEXITCODE -ne 0 -or $npmVersion -notmatch '^(\d+)\.' -or [int]$Matches[1] -lt 11) { throw 'npm 11 or newer is required (reference: 11.11.0).' }
    if (-not (Test-Path -LiteralPath $viteScript -PathType Leaf)) { throw "Frontend dependencies are missing. Run npm ci in '$frontendRoot'. No dependencies were installed by this script." }
    if ($Mode -eq 'ProductionPreview' -and -not (Test-Path -LiteralPath (Join-Path $frontendRoot 'dist\index.html') -PathType Leaf)) {
        throw "Production build missing. Build it first: npm --prefix `"$frontendRoot`" run build. This launcher never builds automatically."
    }
    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    foreach ($port in @(8000, 5173)) {
        if (@($listeners | Where-Object { $_.Port -eq $port }).Count -gt 0) {
            throw "Port $port is already occupied. Stop its owner yourself or use the README manual commands with other ports/CORS settings. No unrelated process will be terminated."
        }
    }

    # A kill-on-close Windows Job Object owns only processes created suspended
    # below. Assignment happens before execution, so every descendant is covered.
    # Closing the launcher (even terminating its host) closes the job handle.
    if (-not ('EcoSort.LocalProcessGroup' -as [type])) {
        Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
namespace EcoSort {
    public sealed class LocalProcessGroup : IDisposable {
        [StructLayout(LayoutKind.Sequential)] struct BasicLimit {
            public long ProcessTime, JobTime; public uint Flags;
            public UIntPtr MinWorkingSet, MaxWorkingSet; public uint ActiveProcesses;
            public UIntPtr Affinity; public uint Priority, Scheduling;
        }
        [StructLayout(LayoutKind.Sequential)] struct IoCounters { public ulong A, B, C, D, E, F; }
        [StructLayout(LayoutKind.Sequential)] struct ExtendedLimit {
            public BasicLimit Basic; public IoCounters Io;
            public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
        }
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)] struct StartupInfo {
            public int Size; public string Reserved, Desktop, Title;
            public int X, Y, Width, Height, XChars, YChars, Fill, Flags;
            public short Show, ReservedSize; public IntPtr ReservedPointer, Input, Output, Error;
        }
        [StructLayout(LayoutKind.Sequential)] struct ProcessInfo { public IntPtr Process, Thread; public int Id, ThreadId; }
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern IntPtr CreateJobObject(IntPtr attributes, string name);
        [DllImport("kernel32.dll", SetLastError = true)] static extern bool SetInformationJobObject(IntPtr job, int infoClass, ref ExtendedLimit info, uint size);
        [DllImport("kernel32.dll", SetLastError = true)] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] static extern bool CreateProcess(string app, StringBuilder command, IntPtr pa, IntPtr ta, bool inherit, uint flags, IntPtr environment, string cwd, ref StartupInfo startup, out ProcessInfo process);
        [DllImport("kernel32.dll", SetLastError = true)] static extern uint ResumeThread(IntPtr thread);
        [DllImport("kernel32.dll")] static extern bool TerminateProcess(IntPtr process, uint code);
        [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
        [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr handle, uint milliseconds);
        [DllImport("kernel32.dll")] static extern bool GetExitCodeProcess(IntPtr process, out uint code);
        IntPtr job;
        readonly Dictionary<int, IntPtr> children = new Dictionary<int, IntPtr>();
        public LocalProcessGroup() {
            job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) throw new Win32Exception();
            var limits = new ExtendedLimit(); limits.Basic.Flags = 0x2000;
            if (!SetInformationJobObject(job, 9, ref limits, (uint)Marshal.SizeOf(limits))) {
                int error = Marshal.GetLastWin32Error(); CloseHandle(job); job = IntPtr.Zero;
                throw new Win32Exception(error);
            }
        }
        public int Start(string executable, string encodedCommand, string cwd) {
            var startup = new StartupInfo(); startup.Size = Marshal.SizeOf(startup);
            ProcessInfo child;
            var command = new StringBuilder("\"" + executable + "\" -NoLogo -NoProfile -NonInteractive -EncodedCommand " + encodedCommand);
            if (!CreateProcess(executable, command, IntPtr.Zero, IntPtr.Zero, false, 0x08000004, IntPtr.Zero, cwd, ref startup, out child)) throw new Win32Exception();
            try {
                if (!AssignProcessToJobObject(job, child.Process)) throw new Win32Exception();
                if (ResumeThread(child.Thread) == uint.MaxValue) throw new Win32Exception();
                children.Add(child.Id, child.Process);
                return child.Id;
            } catch { TerminateProcess(child.Process, 1); CloseHandle(child.Process); throw; }
            finally { CloseHandle(child.Thread); }
        }
        public bool IsRunning(int id) { return WaitForSingleObject(children[id], 0) == 258; }
        public uint ExitCode(int id) { uint code; GetExitCodeProcess(children[id], out code); return code; }
        public void Dispose() {
            if (job == IntPtr.Zero) return;
            CloseHandle(job); job = IntPtr.Zero;
            foreach (var process in children.Values) { WaitForSingleObject(process, 5000); CloseHandle(process); }
            children.Clear();
        }
    }
}
'@
    }
    $logDirectory = Join-Path $repositoryRoot 'logs\startup'
    New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
    $runId = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 6)
    $backendLog = Join-Path $logDirectory "$runId-backend.log"
    $frontendLog = Join-Path $logDirectory "$runId-frontend.log"
    $shellExecutable = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $backendCommand = '& ' + (Quote-Literal $pythonExecutable) + ' -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 *> ' + (Quote-Literal $backendLog) + '; exit $LASTEXITCODE'
    $viteMode = if ($Mode -eq 'ProductionPreview') { ' preview' } else { '' }
    $frontendCommand = '& ' + (Quote-Literal $nodeExecutable) + ' ' + (Quote-Literal $viteScript) + $viteMode + ' --host 127.0.0.1 --port 5173 --strictPort *> ' + (Quote-Literal $frontendLog) + '; exit $LASTEXITCODE'
    $processGroup = New-Object EcoSort.LocalProcessGroup
    $backendProcessId = $processGroup.Start($shellExecutable, [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($backendCommand)), $repositoryRoot)
    $frontendProcessId = $processGroup.Start($shellExecutable, [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($frontendCommand)), $frontendRoot)
    Write-Host "EcoSort $Mode ($nodeVersion, npm $npmVersion)" -ForegroundColor Green
    Write-Host "Owned process roots: backend=$backendProcessId frontend=$frontendProcessId"
    Write-Host "Logs: $logDirectory"
    Write-Host 'Waiting for local services. Press Q or Ctrl+C to stop both.'
    $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    $announced = $false
    while ($true) {
        if (-not $processGroup.IsRunning($backendProcessId)) { throw "Backend exited ($($processGroup.ExitCode($backendProcessId))).`n$(Get-LogTail $backendLog)" }
        if (-not $processGroup.IsRunning($frontendProcessId)) { throw "Frontend exited ($($processGroup.ExitCode($frontendProcessId))).`n$(Get-LogTail $frontendLog)" }
        if (-not $announced) {
            $apiStatus = Get-HttpStatus 'http://127.0.0.1:8000/api/health'
            $frontendStatus = Get-HttpStatus 'http://127.0.0.1:5173/'
            if ($apiStatus -in @(200, 503) -and $frontendStatus -eq 200) {
                Write-Host 'Application: http://127.0.0.1:5173' -ForegroundColor Green
                Write-Host 'API documentation: http://127.0.0.1:8000/docs'
                if ($apiStatus -eq 503) { Write-Warning 'API is responding with degraded readiness. Check /api/health for missing models, mapping or evaluation artifacts.' }
                Write-Host 'Leave this terminal open. Press Q or Ctrl+C to stop only this launcher''s processes.'
                $announced = $true
            } elseif ((Get-Date) -gt $deadline) {
                throw "Startup timed out. Backend log: $backendLog`n$(Get-LogTail $backendLog)`nFrontend log: $frontendLog`n$(Get-LogTail $frontendLog)"
            }
        }
        $quit = $false
        try { if ([Console]::KeyAvailable) { $quit = [Console]::ReadKey($true).Key -eq [ConsoleKey]::Q } } catch { # Redirected input: use Ctrl+C or close the host process.
        }
        if ($quit) { break }
        Start-Sleep -Milliseconds 250
    }
} catch {
    Write-Host "EcoSort startup failed: $($_.Exception.Message)" -ForegroundColor Red
    $exitCode = 1
} finally {
    if ($processGroup) { $processGroup.Dispose(); Write-Host 'EcoSort-owned services stopped. Other processes were left untouched.' }
}
if ($exitCode -ne 0) { exit $exitCode }
