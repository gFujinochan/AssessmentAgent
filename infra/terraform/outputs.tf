output "kaze_triage_agent_url" {
  description = "Deployed URL of the Kaze Triage Agent Cloud Run service."
  value       = google_cloud_run_v2_service.kaze_triage_agent.uri
}

output "guideline_mcp_server_url" {
  description = "Internal URL of the Kaze Clinical Guideline MCP Server."
  value       = google_cloud_run_v2_service.guideline_mcp_server.uri
}

output "kaze_agent_service_account" {
  description = "Least-privilege service account email for Kaze Triage Agent."
  value       = google_service_account.kaze_agent_sa.email
}

output "guideline_artifacts_bucket" {
  description = "GCS bucket storing versioned curated guideline datasets."
  value       = google_storage_bucket.guideline_artifacts.name
}

output "gemini_api_key_secret_name" {
  description = "Secret Manager resource name for the Gemini API key."
  value       = google_secret_manager_secret.gemini_api_key.name
}
