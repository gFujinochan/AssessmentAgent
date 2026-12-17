terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# Enable core Google Cloud APIs required by Kaze Triage Agent
locals {
  required_apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudtrace.googleapis.com",
    "compute.googleapis.com",
    "dlp.googleapis.com",
    "logging.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
  ])
}

resource "google_project_service" "enabled_apis" {
  for_each           = local.required_apis
  service            = each.value
  disable_on_destroy = false
}

# Container registry for agent and MCP server images
resource "google_artifact_registry_repository" "kaze_repo" {
  location      = var.region
  repository_id = var.artifact_repo_name
  description   = "Container repository for Kaze Triage Agent and Clinical Guideline MCP Server"
  format        = "DOCKER"

  depends_on = [google_project_service.enabled_apis]
}

# Bucket storing curated, versioned public clinical guideline artifacts
resource "google_storage_bucket" "guideline_artifacts" {
  name                        = "${var.project_id}-kaze-guidelines-${var.environment}"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = var.environment != "prod"

  versioning {
    enabled = true
  }

  depends_on = [google_project_service.enabled_apis]
}

# Least-privilege service accounts
resource "google_service_account" "kaze_agent_sa" {
  account_id   = "kaze-triage-agent-${var.environment}"
  display_name = "Kaze Triage Agent Runtime Service Account"
}

resource "google_service_account" "kaze_mcp_sa" {
  account_id   = "kaze-guideline-mcp-${var.environment}"
  display_name = "Kaze Clinical Guideline MCP Server Service Account"
}

resource "google_project_iam_member" "agent_vertex_ai_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}

resource "google_storage_bucket_iam_member" "mcp_guideline_reader" {
  bucket = google_storage_bucket.guideline_artifacts.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.kaze_mcp_sa.email}"
}

# Cloud Run microservice hosting the Pre-Indexed Clinical Guideline MCP Server (internal only)
resource "google_cloud_run_v2_service" "guideline_mcp_server" {
  name     = "kaze-guideline-mcp-${var.environment}"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_ONLY"

  template {
    service_account = google_service_account.kaze_mcp_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }

    containers {
      image = var.mcp_container_image

      ports {
        container_port = 8081
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }

      env {
        name  = "KAZE_MCP_SERVER_TRANSPORT"
        value = "streamable-http"
      }
      env {
        name  = "KAZE_GUIDELINE_BACKEND"
        value = var.guideline_backend
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "KAZE_VERTEX_DATA_STORE_ID"
        value = var.vertex_data_store_id
      }
    }
  }

  depends_on = [google_project_service.enabled_apis]
}

# Allow ONLY the agent service account to invoke the internal MCP service
resource "google_cloud_run_v2_service_iam_member" "agent_invoke_mcp" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.guideline_mcp_server.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}

# Cloud Run service hosting Kaze Triage Agent (fronted by IAM / IAP / Load Balancer)
resource "google_cloud_run_v2_service" "kaze_triage_agent" {
  name     = "kaze-triage-agent-${var.environment}"
  location = var.region
  ingress  = var.agent_ingress

  template {
    service_account = google_service_account.kaze_agent_sa.email

    scaling {
      min_instance_count = 0
      max_instance_count = var.max_instances
    }

    # Direct VPC Egress enables private routing to internal-only guideline_mcp_server
    dynamic "vpc_access" {
      for_each = var.vpc_network != "" && var.vpc_subnetwork != "" ? [1] : []
      content {
        egress = "PRIVATE_RANGES_ONLY"
        network_interfaces {
          network    = var.vpc_network
          subnetwork = var.vpc_subnetwork
        }
      }
    }

    containers {
      image = var.agent_container_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }

      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = tostring(var.use_vertex_ai)
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "KAZE_SECRET_BACKEND"
        value = "gcp_secret_manager"
      }
      env {
        name  = "KAZE_GEMINI_API_KEY_SECRET_ID"
        value = google_secret_manager_secret.gemini_api_key.secret_id
      }
      env {
        name  = "KAZE_SESSION_DB_URL_SECRET_ID"
        value = google_secret_manager_secret.session_db_url.secret_id
      }
      env {
        name  = "KAZE_FLASH_MODEL"
        value = var.flash_model
      }
      env {
        name  = "KAZE_PRO_MODEL"
        value = var.pro_model
      }
      env {
        name  = "KAZE_MCP_TRANSPORT"
        value = "http"
      }
      env {
        name  = "KAZE_MCP_SERVER_URL"
        value = "${google_cloud_run_v2_service.guideline_mcp_server.uri}/mcp"
      }
      env {
        name  = "KAZE_MCP_OIDC_AUDIENCE"
        value = google_cloud_run_v2_service.guideline_mcp_server.uri
      }
      env {
        name  = "KAZE_OTEL_EXPORTER"
        value = "cloud_trace"
      }
      env {
        name  = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
        value = "false"
      }
      env {
        name  = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"
        value = "false"
      }
      env {
        name  = "ADK_TELEMETRY_IGNORE_RUN_CONFIG"
        value = "true"
      }
      env {
        name  = "KAZE_ENFORCE_IDENTITY_HEADER"
        value = "true"
      }
      env {
        name  = "KAZE_ENABLE_CLOUD_DLP"
        value = "true"
      }
      env {
        name  = "KAZE_ENABLE_LLM_SELF_EVAL"
        value = "true"
      }
      env {
        name  = "KAZE_FAIL_CLOSED_GUARDRAILS"
        value = "true"
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_secret_manager_secret_iam_member.agent_session_db_accessor,
  ]
}
