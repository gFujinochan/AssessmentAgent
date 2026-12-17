# Observability, Distributed Tracing, Active PII Redaction (Cloud DLP), and Optional Search IAM

resource "google_project_iam_member" "agent_cloud_trace_writer" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}

resource "google_project_iam_member" "agent_log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}

resource "google_project_iam_member" "agent_dlp_user" {
  project = var.project_id
  role    = "roles/dlp.user"
  member  = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}

resource "google_project_iam_member" "mcp_cloud_trace_writer" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.kaze_mcp_sa.email}"
}

resource "google_project_iam_member" "mcp_log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.kaze_mcp_sa.email}"
}

# Least privilege: grant Vertex AI Search viewer to MCP SA only when vertex_ai_search is enabled
resource "google_project_iam_member" "mcp_discoveryengine_viewer" {
  count   = var.guideline_backend == "vertex_ai_search" ? 1 : 0
  project = var.project_id
  role    = "roles/discoveryengine.viewer"
  member  = "serviceAccount:${google_service_account.kaze_mcp_sa.email}"
}
