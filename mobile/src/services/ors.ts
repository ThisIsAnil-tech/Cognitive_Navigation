/**
 * OpenRouteService client. Only the trip's start and destination leave the phone;
 * the user model and trip history never do. The API key is entered in Settings
 * and kept in the Android keystore (expo-secure-store), never in the code.
 */
import type { Route } from "../engine/types";
import type { LonLat } from "./geo";
import { dedupe, routeFromOrs, type OrsFeature } from "./orsParse";

export interface OrsSettings {
  host: string; // e.g. https://api.openrouteservice.org
  apiKey: string;
  country?: string; // ISO-3166 alpha-2 to bias search, optional
}

export class OrsError extends Error {}

async function call(url: string, init: RequestInit, timeoutMs = 15000): Promise<any> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...init, signal: ctl.signal });
    const text = await res.text();
    let body: any = null;
    try {
      body = text ? JSON.parse(text) : null;
    } catch {
      /* non-JSON error page */
    }
    if (!res.ok) {
      const msg = body?.error?.message ?? body?.error ?? text.slice(0, 200);
      if (res.status === 401 || res.status === 403) throw new OrsError(`ORS rejected the API key (${res.status}). Check it in Settings.`);
      if (res.status === 429) throw new OrsError("ORS rate limit reached. Wait a minute and try again.");
      throw new OrsError(`ORS ${res.status}: ${typeof msg === "string" ? msg : JSON.stringify(msg)}`);
    }
    return body;
  } catch (e: any) {
    if (e?.name === "AbortError") throw new OrsError("ORS request timed out. Check your connection.");
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

const base = (s: OrsSettings) => s.host.replace(/\/+$/, "");

export interface Place {
  label: string;
  coord: LonLat;
}

export async function searchPlaces(s: OrsSettings, text: string, focus?: LonLat): Promise<Place[]> {
  const q = new URLSearchParams({ api_key: s.apiKey, text, size: "6" });
  if (focus) {
    q.set("focus.point.lon", String(focus[0]));
    q.set("focus.point.lat", String(focus[1]));
  }
  if (s.country) q.set("boundary.country", s.country);
  const body = await call(`${base(s)}/geocode/autocomplete?${q.toString()}`, { method: "GET" });
  return (body?.features ?? []).map((f: any) => ({
    label: f.properties?.label ?? f.properties?.name ?? "Unnamed place",
    coord: [f.geometry.coordinates[0], f.geometry.coordinates[1]] as LonLat,
  }));
}

async function directions(s: OrsSettings, from: LonLat, to: LonLat, extra: Record<string, unknown>): Promise<OrsFeature[]> {
  const body = await call(`${base(s)}/v2/directions/driving-car/geojson`, {
    method: "POST",
    headers: { Authorization: s.apiKey, "Content-Type": "application/json", Accept: "application/geo+json, application/json" },
    body: JSON.stringify({
      coordinates: [from, to],
      instructions: true,
      extra_info: ["waytype", "waycategory"],
      units: "m",
      ...extra,
    }),
  });
  return body?.features ?? [];
}

/**
 * Candidate route set (207): ORS alternatives + shortest + highway-avoiding,
 * de-duplicated. Requests that fail (e.g. alternatives are refused for long
 * trips) are skipped as long as one succeeds.
 */
export async function candidateRoutes(s: OrsSettings, from: LonLat, to: LonLat): Promise<Route[]> {
  const reqs: [string, Record<string, unknown>][] = [
    ["fastest", { preference: "fastest", alternative_routes: { target_count: 3, weight_factor: 1.6, share_factor: 0.6 } }],
    ["shortest", { preference: "shortest" }],
    ["no-highway", { preference: "fastest", options: { avoid_features: ["highways"] } }],
  ];
  const results = await Promise.allSettled(reqs.map(([, extra]) => directions(s, from, to, extra)));
  // the plain fastest route is the fallback if the alternatives request is refused
  if (results[0].status === "rejected") {
    try {
      results[0] = { status: "fulfilled", value: await directions(s, from, to, { preference: "fastest" }) };
    } catch {
      /* keep the original rejection */
    }
  }
  const routes: Route[] = [];
  results.forEach((r, k) => {
    if (r.status !== "fulfilled") return;
    r.value.forEach((f, j) => routes.push(routeFromOrs(f, routes.length, j === 0 ? reqs[k][0] : `alternative ${j}`)));
  });
  if (!routes.length) {
    const err = results.find((r) => r.status === "rejected") as PromiseRejectedResult | undefined;
    throw err?.reason instanceof Error ? err.reason : new OrsError("No route found between these points.");
  }
  return dedupe(routes.filter((r) => r.coords && r.coords.length >= 2));
}
