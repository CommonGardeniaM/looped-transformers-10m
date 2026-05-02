$ErrorActionPreference = "Stop"

$LogDir = "runs\muon_tiny_stories_10m"
if (-not (Test-Path -LiteralPath $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir | Out-Null
}
$ArgsList = @(
    "scripts/train_tiny_stories.py",
    "--architecture", "hyperloop",
    "--output-dir", $LogDir,
    "--max-steps", "15000",
    "--batch-size", "32",
    "--seq-len", "256",
    "--optimizer", "muon",
    "--learning-rate", "1e-3",
    "--weight-decay", "0.1",
    "--muon-adjust-lr-fn", "match_rms_adamw",
    "--muon-momentum", "0.95",
    "--muon-ns-steps", "5",
    "--muon-eps", "1e-7",
    "--loss-implementation", "cut_cross_entropy",
    "--loss-chunk-size", "1024",
    "--loss-assume-all-valid-labels",
    "--assume-full-attention-mask",
    "--torch-compile",
    "--log-every", "50",
    "--eval-every", "500",
    "--save-every", "500",
    "--keep-last-checkpoints", "3",
    "--train-drop-last",
    "--resume-from-checkpoint", "latest",
    "--trackio-run-name", "muon-tiny-stories-10m",
    "--trackio-resume", "allow"
)
$ProcArgs = @("run", "python") + $ArgsList

& uv @ProcArgs
