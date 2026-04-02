#!/usr/bin/env bash
# =============================================================================
#  Vocal-PD-Classifier — Setup Script
# =============================================================================
# Usage:
#   chmod +x scripts/setup.sh
#   ./scripts/setup.sh [--docker | --local]
# =============================================================================

set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

MODE="${1:---docker}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

echo -e "${BOLD}"
echo "  ╔══════════════════════════════════════════════════╗"
echo "  ║   Vocal-PD-Classifier — Setup Script             ║"
echo "  ║   BSc Final Year Project · Brunel University     ║"
echo "  ╚══════════════════════════════════════════════════╝"
echo -e "${NC}"
info "Project : ${PROJECT_DIR}"
info "Mode    : ${MODE}"

# ---------------------------------------------------------------------------
# Shared — create required data directories
# ---------------------------------------------------------------------------
create_data_dirs() {
    info "Creating data directory structure …"
    mkdir -p \
        "${PROJECT_DIR}/data/audio/HC_AH" \
        "${PROJECT_DIR}/data/audio/PD_AH" \
        "${PROJECT_DIR}/data/metadata" \
        "${PROJECT_DIR}/data/processed/pipeline2" \
        "${PROJECT_DIR}/outputs/classic/unified" \
        "${PROJECT_DIR}/outputs/novel/runs" \
        "${PROJECT_DIR}/outputs/reports"
    success "Directories ready"
}

# ---------------------------------------------------------------------------
# Docker mode
# ---------------------------------------------------------------------------
setup_docker() {
    command -v docker >/dev/null 2>&1 || error "Docker is not installed or not in PATH"

    if docker compose version >/dev/null 2>&1; then
        DC="docker compose"
    elif command -v docker-compose >/dev/null 2>&1; then
        DC="docker-compose"
    else
        error "Neither 'docker compose' nor 'docker-compose' found"
    fi

    create_data_dirs
    cd "${PROJECT_DIR}"

    info "Pulling base images …"
    $DC pull mlflow frontend 2>/dev/null || true

    info "Building FastAPI image …"
    $DC build --no-cache fastapi

    info "Starting MLflow …"
    $DC up -d mlflow

    info "Waiting for MLflow to be ready …"
    local retries=0
    until curl -sf http://localhost:5000 >/dev/null 2>&1 || [[ $retries -ge 15 ]]; do
        sleep 2
        retries=$((retries + 1))
    done
    success "MLflow ready"

    info "Starting FastAPI …"
    $DC up -d fastapi

    info "Waiting for FastAPI health check …"
    retries=0
    until curl -sf http://localhost:8000/health >/dev/null 2>&1 || [[ $retries -ge 20 ]]; do
        sleep 3
        retries=$((retries + 1))
    done

    if curl -sf http://localhost:8000/health >/dev/null 2>&1; then
        success "FastAPI ready"
    else
        warn "FastAPI health check timed out — check logs: docker compose logs fastapi"
    fi

    info "Starting Frontend …"
    $DC up -d frontend

    echo ""
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════${NC}"
    echo -e "${GREEN}${BOLD}  Services running:${NC}"
    echo -e "${GREEN}  Frontend  → http://localhost:3000${NC}"
    echo -e "${GREEN}  FastAPI   → http://localhost:8000/docs${NC}"
    echo -e "${GREEN}  MLflow    → http://localhost:5000${NC}"
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════${NC}"
    echo ""
    echo -e "${CYAN}  Next steps — train the models (from project root):${NC}"
    echo -e "  source .venv/bin/activate"
    echo -e "  python scripts/run_pipeline_1.py"
    echo -e "  python scripts/run_pipeline_2.py"
    echo ""
    echo -e "${CYAN}  Then restart the API to load the new registries:${NC}"
    echo -e "  docker compose restart fastapi"
}

# ---------------------------------------------------------------------------
# Local mode
# ---------------------------------------------------------------------------
setup_local() {
    PYTHON_VERSION=$($PYTHON --version 2>&1 | grep -oP '\d+\.\d+' | head -1)
    PYTHON_VERSION_INT=$(echo "${PYTHON_VERSION}" | tr -d '.')
    [[ "${PYTHON_VERSION_INT}" -ge 310 ]] || \
        error "Python 3.10+ required (found ${PYTHON_VERSION})"
    success "Python ${PYTHON_VERSION}"

    if command -v node >/dev/null 2>&1; then
        success "Node.js $(node --version)"
    else
        warn "Node.js not found — frontend npm install will be skipped"
    fi

    create_data_dirs

    if [[ ! -d "${PROJECT_DIR}/.venv" ]]; then
        info "Creating virtualenv …"
        $PYTHON -m venv "${PROJECT_DIR}/.venv"
        success "Virtualenv created at ${PROJECT_DIR}/.venv"
    fi

    source "${PROJECT_DIR}/.venv/bin/activate"

    info "Upgrading pip …"
    pip install --upgrade pip --quiet

    info "Installing Python dependencies …"
    pip install -e .
    pip install -r "${PROJECT_DIR}/requirements.txt"
    success "Python packages installed"

    if command -v node >/dev/null 2>&1; then
        info "Installing frontend npm packages …"
        cd "${PROJECT_DIR}/frontend"
        npm install --silent
        cd "${PROJECT_DIR}"
        success "npm packages installed"
    fi

    echo ""
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════${NC}"
    echo -e "${GREEN}${BOLD}  Setup complete. Start services manually:${NC}"
    echo -e "${GREEN}${BOLD}══════════════════════════════════════════════════${NC}"
    echo ""
    echo -e "${CYAN}  Terminal 1 — MLflow tracking server:${NC}"
    echo -e "  source ${PROJECT_DIR}/.venv/bin/activate"
    echo -e "  mlflow server --host 0.0.0.0 --port 5000 \\"
    echo -e "    --backend-store-uri ${PROJECT_DIR}/mlruns"
    echo ""
    echo -e "${CYAN}  Terminal 2 — FastAPI:${NC}"
    echo -e "  source ${PROJECT_DIR}/.venv/bin/activate"
    echo -e "  uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload"
    echo ""
    echo -e "${CYAN}  Terminal 3 — React frontend:${NC}"
    echo -e "  cd ${PROJECT_DIR}/frontend"
    echo -e "  REACT_APP_API_URL=http://localhost:8000 npm start"
    echo ""
    echo -e "${CYAN}  Terminal 4 — Train models (after adding data):${NC}"
    echo -e "  source ${PROJECT_DIR}/.venv/bin/activate"
    echo -e "  python scripts/run_pipeline_1.py"
    echo -e "  python scripts/run_pipeline_2.py"
}

main() {
    case "${MODE}" in
        --docker) setup_docker ;;
        --local)  setup_local  ;;
        *)
            if command -v docker >/dev/null 2>&1; then
                info "No mode specified — defaulting to --docker"
                setup_docker
            else
                warn "Docker not found — defaulting to --local"
                setup_local
            fi
            ;;
    esac
    echo ""
    success "Done."
}

main