import { NextRequest, NextResponse } from "next/server";
import { fetchBackendHealthSummary } from "@/lib/api/backend-client";

export async function GET(request: NextRequest): Promise<NextResponse> {
  const requestId = request.headers.get("x-request-id");
  const summary = await fetchBackendHealthSummary(requestId);
  const headers: Record<string, string> = { "Cache-Control": "no-store" };
  if (summary.request_id) {
    headers["X-Request-ID"] = summary.request_id;
  }
  return NextResponse.json(summary, {
    status: 200,
    headers,
  });
}
