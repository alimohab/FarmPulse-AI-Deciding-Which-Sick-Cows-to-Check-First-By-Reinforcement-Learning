#!/bin/sh
# Build the FarmPulse image for Intel/AMD and ARM (Apple silicon) laptops and push it to Docker Hub.
#   ./scripts/publish.sh <your-dockerhub-user> <team-name>
# Needs Docker and `docker login` first. Creates <user>/dsai402-2627-<team>:final.
set -e
[ $# -eq 2 ] || { echo "usage: $0 <dockerhub-user> <team-name>"; exit 1; }
IMAGE="$1/dsai402-2627-$2:final"
cd "$(dirname "$0")/.."
docker buildx inspect farmpulse-builder >/dev/null 2>&1 || docker buildx create --name farmpulse-builder >/dev/null
docker buildx use farmpulse-builder
docker buildx build --platform linux/amd64,linux/arm64 -t "$IMAGE" --push .
echo
echo "Pushed. Check it the way the graders will:"
echo "  docker pull $IMAGE"
echo "  docker run --rm -p 8000:8000 $IMAGE"
