/** Pure geometry helpers: no React Native imports, so they run under node tests. Coordinates are [lon, lat]. */
export type LonLat = [number, number];

const R = 6371008.8;
const rad = (d: number) => (d * Math.PI) / 180;

export function haversine(a: LonLat, b: LonLat): number {
  const dLat = rad(b[1] - a[1]);
  const dLon = rad(b[0] - a[0]);
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(rad(a[1])) * Math.cos(rad(b[1])) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(h)));
}

/** Cumulative distance (m) along a polyline; out[i] = distance from start to vertex i. */
export function cumulative(line: LonLat[]): number[] {
  const out = [0];
  for (let i = 1; i < line.length; i++) out.push(out[i - 1] + haversine(line[i - 1], line[i]));
  return out;
}

export interface Projection {
  distance: number; // metres from p to the polyline
  segment: number; // index i of segment [i, i+1]
  t: number; // position along that segment, 0..1
  along: number; // metres from the start of the line to the projected point
}

/** Nearest point on a polyline (local equirectangular approximation, fine at < 1 km scales). */
export function project(p: LonLat, line: LonLat[], cum?: number[], from = 0, to = line.length - 1): Projection {
  const c = cum ?? cumulative(line);
  const kx = Math.cos(rad(p[1])) * rad(1) * R;
  const ky = rad(1) * R;
  let best: Projection = { distance: Infinity, segment: 0, t: 0, along: 0 };
  if (line.length === 1) return { distance: haversine(p, line[0]), segment: 0, t: 0, along: 0 };
  const lo = Math.max(0, from);
  const hi = Math.min(line.length - 1, to);
  for (let i = lo; i < hi; i++) {
    const ax = (line[i][0] - p[0]) * kx;
    const ay = (line[i][1] - p[1]) * ky;
    const bx = (line[i + 1][0] - p[0]) * kx;
    const by = (line[i + 1][1] - p[1]) * ky;
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy;
    const t = len2 > 0 ? Math.min(1, Math.max(0, -(ax * dx + ay * dy) / len2)) : 0;
    const x = ax + t * dx;
    const y = ay + t * dy;
    const d = Math.sqrt(x * x + y * y);
    if (d < best.distance) best = { distance: d, segment: i, t, along: c[i] + t * (c[i + 1] - c[i]) };
  }
  return best;
}

/** Points every `step` metres along a polyline (always includes both ends). */
export function resample(line: LonLat[], step = 50): LonLat[] {
  if (line.length < 2) return line.slice();
  const out: LonLat[] = [line[0]];
  let carry = 0;
  for (let i = 1; i < line.length; i++) {
    const a = line[i - 1];
    const b = line[i];
    const d = haversine(a, b);
    let pos = step - carry;
    while (pos <= d) {
      const f = pos / d;
      out.push([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]);
      pos += step;
    }
    carry = d - (pos - step);
  }
  const last = line[line.length - 1];
  if (haversine(out[out.length - 1], last) > 1) out.push(last);
  return out;
}

/** Share of `points` lying within `tol` metres of `line`. */
export function coverage(points: LonLat[], line: LonLat[], tol = 40): number {
  if (!points.length || line.length < 1) return 0;
  const cum = cumulative(line);
  let hit = 0;
  for (const p of points) if (project(p, line, cum).distance <= tol) hit++;
  return hit / points.length;
}

/** Symmetric route overlap: the smaller of the two directional coverages. */
export function overlap(a: LonLat[], b: LonLat[], tol = 30): number {
  return Math.min(coverage(resample(a), b, tol), coverage(resample(b), a, tol));
}

export function bounds(lines: LonLat[][]): [number, number, number, number] {
  let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  for (const l of lines) for (const [x, y] of l) {
    w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, y); n = Math.max(n, y);
  }
  return [w, s, e, n];
}
