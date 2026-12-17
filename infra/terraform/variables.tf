variable "project_id" {
  description = "Google Cloud project ID for synthetic Kaze Triage Agent deployment."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Artifact Registry, and Vertex AI."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment suffix (e.g., dev, staging)."
  type        = string
  default     = "dev"
}

variable "artifact_repo_name" {
  description = "Artifact Registry Docker repository name."
  type        = string
  default     = "kaze-triage-agent"
}

variable "agent_container_image" {
  description = "Immutable container image URI (pinned by @sha256 digest) for Kaze Triage Agent."
  type        = string
}

variable "mcp_container_image" {
  description = "Immutable container image URI (pinned by @sha256 digest) for Clinical Guideline MCP Server."
  type        = string
}

variable "agent_ingress" {
  description = "Cloud Run ingress policy for Kaze Triage Agent (recommend INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER behind IAP)."
  type        = string
  default     = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"
}

variable "max_instances" {
  description = "Upper bound on Cloud Run autoscaling instances to prevent denial-of-wallet."
  type        = number
  default     = 5
}

variable "vpc_network" {
  description = "Optional VPC network name for Direct VPC Egress to internal-only MCP server."
  type        = string
  default     = ""
}

variable "vpc_subnetwork" {
  description = "Optional VPC subnetwork name for Direct VPC Egress."
  type        = string
  default     = ""
}

variable "use_vertex_ai" {
  description = "Use Vertex AI with Workload Identity (true) or Secret Manager Gemini API key (false)."
  type        = bool
  default     = true
}

variable "flash_model" {
  description = "Fast Gemini model for routing, intake, compaction, self-eval, and actions."
  type        = string
  default     = "gemini-3.5-flash-lite"
}

variable "pro_model" {
  description = "High-reasoning Gemini model for guideline triage synthesis."
  type        = string
  default     = "gemini-3.8-flash"
}

variable "guideline_backend" {
  description = "Guideline store backend for the MCP server (sqlite or vertex_ai_search)."
  type        = string
  default     = "sqlite"
}

variable "vertex_data_store_id" {
  description = "Optional Vertex AI Search data store ID when guideline_backend is vertex_ai_search."
  type        = string
  default     = ""
}
