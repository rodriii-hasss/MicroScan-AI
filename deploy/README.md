# MicroScan AI 1.1 — private cloud demo / demostración privada

## Windows local (no Docker required)
From the existing project with its virtual environment active:
```
python -m unittest discover -s tests
python backend/server.py
```
This preserves the v1.0 local behavior. Browse http://127.0.0.1:8000/project.

## Docker Desktop local smoke test
Use Linux containers and Docker Compose v2. Start Docker Desktop first, stop the local Python server to free port 8000, then from the project root in PowerShell:
```
New-Item -ItemType Directory -Force -Path models,datasets,reports
docker compose -f compose.yaml -f compose.local.yaml up --build -d
docker compose -f compose.yaml -f compose.local.yaml ps
```
Open http://127.0.0.1:8000/project. Only loopback is published; this is not a public service and does not authenticate. The initial image pulls may be large. CPU only; 2 GB limit is an initial trial, increase after observing resource use. In cloud/container mode OpenCV is limited to four million pixels before decode. Existing frontend file-size limits remain. The SQLite registry in Docker is separate from the Windows registry and is stored in a named volume. `down` stops the containers and retains the volume; do not use `down -v` unless deleting registry data is intended.
```
docker compose -f compose.yaml -f compose.local.yaml logs --tail=50 app
docker compose -f compose.yaml -f compose.local.yaml down
```

## Cloud VPS (Linux x86-64; Docker Engine and Compose v2)
Use a private GitHub repo initially. Confirm hackathon rules and dataset/weight distribution rights before making a demo available. A VPS and a public DNS name pointing to it are needed; no cloud account or domain is provisioned by this patch. As an initial test provision 2 vCPU, 4 GB RAM and 20 GB disk, then measure. Open TCP 80/443; restrict SSH to trusted access. Do not publish backend port 8000. Clone the project securely; for a private repo use a supported deploy key or GitHub login, not a token in shell history. Copy only authorized models/datasets/reports from your PC to the matching project directories (e.g. using SFTP). Do not download arbitrary untrusted model checkpoints. Ensure files are readable by container UID 10001; directories should be traversable. The SQLite volume is created empty; the sync function can import compatible metrics reports. No Windows DB is overwritten.
```
mkdir -p models datasets reports
cp deploy/cloud.env.example .env
chmod 600 .env
docker run --rm -it caddy:2-alpine caddy hash-password
```
Enter a long unique password at the prompt; copy the bcrypt hash into `.env` between single quotes, replace the domain and username, and remove the placeholder. Never commit `.env`, a password or private key. Caddy automatically obtains TLS certificates for a valid public DNS name when port 80/443 are reachable. Check configuration without printing the interpolated hash:
```
docker compose -f compose.yaml -f compose.cloud.yaml config --quiet
docker compose -f compose.yaml -f compose.cloud.yaml up --build -d
docker compose -f compose.yaml -f compose.cloud.yaml ps
```
Visit `https://YOUR_DOMAIN/project`. A fresh private window must prompt for credentials; verify that anonymous requests to /api/health also get 401 (e.g. `curl -I https://YOUR_DOMAIN/` may test HEAD at the proxy; use GET for API). Then sign in and test sample analysis, research sync and the other modules. If TLS fails, inspect `docker compose -f compose.yaml -f compose.cloud.yaml logs proxy`. To stop use `docker compose -f compose.yaml -f compose.cloud.yaml down` (without -v). Never use the local override alongside the cloud override.

## Security scope / limitations
This is a small trusted-team demo, not production multi-tenant infrastructure. Caddy provides shared HTTP Basic authentication over HTTPS; no individual accounts, quotas, audit identities, password reset or per-user isolation. Only trusted participants should receive the shared credentials; distribute separately from the repo. The backend is not independently authenticated and must stay behind Caddy in cloud mode. Two concurrent requests, body/pixel limits and a container memory limit are safeguards, not comprehensive DoS protection. No brute-force rate limiter is configured. All authenticated users can see shared reports and mutate the shared registry. Do not upload personal, clinical, confidential or sensitive images. The underlying Python HTTP server is a prototype; use a hardened application server and review/authentication/rate limiting before opening to unrestricted audiences. Back up the named volume separately. Docker images and dependencies use version ranges, not immutable digests; pin verified versions before a formal release. Docker build and live TLS must be tested on the target system. The microscope remains a simulation, and deployment is not evidence of scientific superiority.
