# Build the FarmPulse image for Intel/AMD and ARM (Apple silicon) laptops and push it to Docker Hub.
#
#   .\scripts\publish.ps1 -DockerUser <your-dockerhub-user> -Team <team-name>
#
# Needs Docker Desktop and `docker login` first. Creates <user>/dsai402-2627-<team>:final.
# Then on Docker Hub: make the repository Private and add the three instructors under
# Settings > Collaborators (read access).
param(
    [Parameter(Mandatory = $true)][string]$DockerUser,
    [Parameter(Mandatory = $true)][string]$Team
)
$ErrorActionPreference = "Stop"
$image = "$DockerUser/dsai402-2627-$Team`:final"
Set-Location (Split-Path $PSScriptRoot -Parent)

docker buildx inspect farmpulse-builder *> $null
if ($LASTEXITCODE -ne 0) { docker buildx create --name farmpulse-builder --use | Out-Null } else { docker buildx use farmpulse-builder }

Write-Host "Building and pushing $image for linux/amd64 and linux/arm64..."
docker buildx build --platform linux/amd64,linux/arm64 -t $image --push .
if ($LASTEXITCODE -ne 0) { throw "build failed" }

Write-Host "`nPushed. Check it the way the graders will:"
Write-Host "  docker pull $image"
Write-Host "  docker run --rm -p 8000:8000 $image"
