/** Environmental context (203) from Open-Meteo (free, no key). Falls back to clock-based night and dry. */
import type { LonLat } from "./geo";

export interface Weather {
  rain: number; // 0..1, 5 mm/h or more = 1
  night: boolean;
  source: "open-meteo" | "fallback";
}

export async function currentWeather(at: LonLat, hour: number): Promise<Weather> {
  const fallback: Weather = { rain: 0, night: hour < 6 || hour >= 19, source: "fallback" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 6000);
  try {
    const url = `https://api.open-meteo.com/v1/forecast?latitude=${at[1].toFixed(4)}&longitude=${at[0].toFixed(4)}` +
      "&current=precipitation,rain,is_day";
    const res = await fetch(url, { signal: ctl.signal });
    if (!res.ok) return fallback;
    const cur = (await res.json())?.current;
    if (!cur) return fallback;
    const mm = Math.max(Number(cur.precipitation ?? 0), Number(cur.rain ?? 0));
    return { rain: Math.min(1, mm / 5), night: cur.is_day === 0, source: "open-meteo" };
  } catch {
    return fallback;
  } finally {
    clearTimeout(timer);
  }
}
