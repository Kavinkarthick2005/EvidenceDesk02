import "server-only";
import crypto from "node:crypto";
import type { NextRequest, NextResponse } from "next/server";
import { getConfiguredWebOrigin, getSessionTtlSeconds } from "@/lib/config/env";
import type { WorkspaceResponse } from "@/types/api";

if (typeof window !== "undefined" && !process.env.VITEST) {
  throw new Error("apps/web/src/lib/auth/session.ts is server-only.");
}

export const SESSION_COOKIE_NAME = "ed_session";
const MAX_SESSIONS = 1000;

export interface ServerSession {
  id: string;
  apiKey: string;
  keyPrefix: string | null;
  workspaceId: string | null;
  workspace: WorkspaceResponse | null;
  workspaces: WorkspaceResponse[];
  createdAt: number;
  expiresAt: number;
}

export function extractKeyPrefix(rawKey: string): string | null {
  const match = /^(ed_[a-z0-9]{1,4}_[a-f0-9]{8})_/i.exec(rawKey.trim());
  return match?.[1] ?? null;
}

type SessionMap = Map<string, ServerSession>;

const globalForSession = globalThis as unknown as {
  __evidencedeskSessionStore?: SessionMap;
};

function getSessionStore(): SessionMap {
  if (!globalForSession.__evidencedeskSessionStore) {
    globalForSession.__evidencedeskSessionStore = new Map<string, ServerSession>();
  }
  return globalForSession.__evidencedeskSessionStore;
}

export function pruneExpiredSessions(now = Date.now()): void {
  const store = getSessionStore();
  for (const [id, session] of store.entries()) {
    if (session.expiresAt <= now) {
      store.delete(id);
    }
  }
}

export function createSession(params: {
  apiKey: string;
  workspaceId: string | null;
  workspace: WorkspaceResponse | null;
  workspaces: WorkspaceResponse[];
}): ServerSession {
  const now = Date.now();
  pruneExpiredSessions(now);
  const store = getSessionStore();

  // Enforce bounded in-memory session storage by evicting the oldest entry.
  while (store.size >= MAX_SESSIONS) {
    const oldestKey = store.keys().next().value;
    if (!oldestKey) {
      break;
    }
    store.delete(oldestKey);
  }

  const ttlMs = getSessionTtlSeconds() * 1000;
  const session: ServerSession = {
    id: crypto.randomBytes(32).toString("base64url"),
    apiKey: params.apiKey,
    keyPrefix: extractKeyPrefix(params.apiKey),
    workspaceId: params.workspaceId,
    workspace: params.workspace,
    workspaces: params.workspaces,
    createdAt: now,
    expiresAt: now + ttlMs,
  };
  store.set(session.id, session);
  return session;
}

export function getSessionById(sessionId: string | undefined | null): ServerSession | null {
  if (!sessionId) {
    return null;
  }
  const now = Date.now();
  const store = getSessionStore();
  const session = store.get(sessionId);
  if (!session) {
    return null;
  }
  if (session.expiresAt <= now) {
    store.delete(sessionId);
    return null;
  }
  return session;
}

export function getSessionFromRequest(request: NextRequest): ServerSession | null {
  const cookie = request.cookies.get(SESSION_COOKIE_NAME)?.value;
  return getSessionById(cookie);
}

export function deleteSession(sessionId: string | undefined | null): void {
  if (!sessionId) {
    return;
  }
  getSessionStore().delete(sessionId);
}

export function clearAllSessionsForTests(): void {
  getSessionStore().clear();
}

export function shouldUseSecureCookie(request: NextRequest): boolean {
  if (process.env.EVIDENCEDESK_COOKIE_SECURE === "true") {
    return true;
  }
  const proto = request.headers.get("x-forwarded-proto") || request.nextUrl.protocol;
  return proto.replace(":", "").toLowerCase() === "https";
}

export function attachSessionCookie(
  response: NextResponse,
  session: ServerSession,
  request: NextRequest
): void {
  const maxAgeSeconds = Math.max(1, Math.floor((session.expiresAt - Date.now()) / 1000));
  response.cookies.set({
    name: SESSION_COOKIE_NAME,
    value: session.id,
    httpOnly: true,
    sameSite: "lax",
    secure: shouldUseSecureCookie(request),
    path: "/",
    maxAge: maxAgeSeconds,
  });
}

export function clearSessionCookie(response: NextResponse, request: NextRequest): void {
  response.cookies.set({
    name: SESSION_COOKIE_NAME,
    value: "",
    httpOnly: true,
    sameSite: "lax",
    secure: shouldUseSecureCookie(request),
    path: "/",
    maxAge: 0,
  });
}

/**
 * Validate same-origin / CSRF protection for state-changing BFF requests.
 */
export function validateSameOrigin(request: NextRequest): boolean {
  const secFetchSite = request.headers.get("sec-fetch-site");
  if (secFetchSite && secFetchSite !== "same-origin" && secFetchSite !== "none") {
    return false;
  }

  const host = request.headers.get("x-forwarded-host") || request.headers.get("host");
  const expectedOrigins = new Set<string>();
  const configuredOrigin = getConfiguredWebOrigin();
  if (configuredOrigin) {
    expectedOrigins.add(configuredOrigin);
  }
  if (host) {
    const proto =
      request.headers.get("x-forwarded-proto")?.split(",")[0]?.trim() ||
      request.nextUrl.protocol.replace(":", "") ||
      "http";
    expectedOrigins.add(`${proto}://${host}`);
  }
  if (request.nextUrl?.origin && request.nextUrl.origin !== "null") {
    expectedOrigins.add(request.nextUrl.origin);
  }

  const originHeader = request.headers.get("origin");
  if (originHeader) {
    return expectedOrigins.has(originHeader);
  }

  const refererHeader = request.headers.get("referer");
  if (refererHeader) {
    try {
      return expectedOrigins.has(new URL(refererHeader).origin);
    } catch {
      return false;
    }
  }

  // Non-browser local CLI callers (no Origin, no Referer, no cross-site Sec-Fetch-Site)
  // are allowed only when Sec-Fetch-Site is absent.
  return !secFetchSite;
}
