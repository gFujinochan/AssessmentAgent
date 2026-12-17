# Secret Manager containers — secret versions are populated out-of-band (NEVER hardcoded in TF)

resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = "kaze-gemini-api-key-${var.environment}"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "session_db_url" {
  secret_id = "kaze-session-db-url-${var.environment}"

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled_apis]
}

# Least privilege: only grant Gemini API key secret access when NOT using Vertex AI ADC
resource "google_secret_manager_secret_iam_member" "agent_gemini_key_accessor" {
  count     = var.use_vertex_ai ? 0 : 1
  secret_id = google_secret_manager_secret.gemini_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}

resource "google_secret_manager_secret_iam_member" "agent_session_db_accessor" {
  secret_id = google_secret_manager_secret.session_db_url.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.kaze_agent_sa.email}"
}
