<#
.SYNOPSIS
    Local deployment helper ("homeship deploy") for vyaparsathi-ai-service.
.DESCRIPTION
    Validates project configuration, encrypts local .env with age, validates
    Kubernetes manifests, and optionally commits & pushes changes to trigger
    the GitHub Actions CI/CD pipeline.
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("deploy", "encrypt", "validate")]
    [string]$Command = "deploy",

    [string]$AgePublicKey = "age1cp4a3ul8jl4mfrnwrg9wsqmhylcw0zw3ew4f5w0hwkuktyvz3c5q9fuawt",

    [switch]$AutoApprove
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

function Assert-Tool($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required tool '$Name' was not found in PATH."
    }
}

function Invoke-Validate {
    Write-Host "[1/4] Validating deployment files..." -ForegroundColor Cyan
    $requiredFiles = @(
        ".deploy/config.yml",
        "Dockerfile",
        ".dockerignore",
        ".gitignore",
        "k8s/deployment.yml",
        "k8s/service.yml",
        ".github/workflows/deploy.yml"
    )
    foreach ($file in $requiredFiles) {
        if (-not (Test-Path $file)) {
            throw "Missing required deployment file: $file"
        }
    }

    # Ensure .env is ignored by git
    git check-ignore -q .env
    if ($LASTEXITCODE -ne 0) {
        throw ".env is NOT ignored by .gitignore! Aborting for safety."
    }

    Write-Host "  All required files present and .env is git-ignored." -ForegroundColor Green
}

function Invoke-Encrypt {
    Write-Host "[2/4] Encrypting .env -> .deploy/app.env.age..." -ForegroundColor Cyan
    Assert-Tool "age"

    if (-not (Test-Path ".env")) {
        throw "Local .env file not found in $RepoRoot"
    }

    if (-not (Test-Path ".deploy")) {
        New-Item -ItemType Directory -Path ".deploy" | Out-Null
    }

    & age -r $AgePublicKey -o ".deploy/app.env.age" ".env"
    if ($LASTEXITCODE -ne 0) {
        throw "age encryption failed."
    }
    Write-Host "  Encrypted .env successfully (plaintext untouched)." -ForegroundColor Green
}

switch ($Command) {
    "validate" {
        Invoke-Validate
    }
    "encrypt" {
        Invoke-Encrypt
    }
    "deploy" {
        Assert-Tool "git"
        Invoke-Validate
        Invoke-Encrypt

        Write-Host "[3/4] Checking Git status..." -ForegroundColor Cyan
        $branch = git rev-parse --abbrev-ref HEAD
        if ($branch -ne "main") {
            Write-Warning "Current branch is '$branch' (deployments trigger on 'main')."
        }

        git status -sb

        if (-not $AutoApprove) {
            $confirm = Read-Host "Stage, commit, and push deployment changes to origin/$branch? (y/N)"
            if ($confirm -notin @("y", "Y", "yes", "YES")) {
                Write-Host "Aborted before commit/push." -ForegroundColor Yellow
                exit 0
            }
        }

        Write-Host "[4/4] Committing and pushing to origin/$branch..." -ForegroundColor Cyan
        git add .deploy/app.env.age .deploy/config.yml Dockerfile .dockerignore .gitignore k8s/ .github/workflows/deploy.yml scripts/homeship.ps1
        git commit -m "chore(deploy): update deployment configuration and encrypted env"
        git push origin $branch

        Write-Host "Push complete! GitHub Actions will now build and deploy to k3s." -ForegroundColor Green
        if (Get-Command gh -ErrorAction SilentlyContinue) {
            Write-Host "Tip: Run 'gh run watch' to monitor the workflow." -ForegroundColor DarkGray
        }
    }
}
