import "server-only";

/**
 * Validated server-side frontend configuration.
 * Never expose backend credentials via NEXT_PUBLIC_* variables.
 */

const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";
const DEFAULT_SESSION_TTL_SECONDS = 3600;

export function getApiBaseUrl(): string {
  const raw = process.env.EVIDENCEDESK_API_BASE_URL?.trim() || DEFAULT_API_BASE_URL;
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    throw new Error(`Invalid EVIDENCEDESK_API_BASE_URL: "${raw}"`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Unsupported EVIDENCEDESK_API_BASE_URL protocol: "${parsed.protocol}"`);
  }
  return parsed.toString().replace(/\/+$/, "");
}

export function getSessionTtlSeconds(): number {
  const raw = process.env.EVIDENCEDESK_SESSION_TTL_SECONDS?.trim();
  if (!raw) {
    return DEFAULT_SESSION_TTL_SECONDS;
  }
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 60 || value > 86400) {
    throw new Error("EVIDENCEDESK_SESSION_TTL_SECONDS must be an integer between 60 and 86400.");
  }
  return value;
}

export function getConfiguredWebOrigin(): string | null {
  const raw = process.env.EVIDENCEDESK_WEB_ORIGIN?.trim();
  if (!raw) {
    return null;
  }
  try {
    return new URL(raw).origin;
  } catch {
    throw new Error(`Invalid EVIDENCEDESK_WEB_ORIGIN: "${raw}"`);
  }
}
