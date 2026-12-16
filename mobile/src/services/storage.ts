/**
 * Local persistence. The user model (307) and the study log are encrypted with
 * AES-256-GCM; the key is generated on first launch and kept in the Android
 * keystore via expo-secure-store. Nothing is uploaded: data leaves the phone
 * only when the participant taps "Export" and shares the file themselves.
 */
import { gcm } from "@noble/ciphers/aes.js";
import { bytesToHex, bytesToUtf8, concatBytes, hexToBytes, utf8ToBytes } from "@noble/ciphers/utils.js";
import { getRandomBytes } from "expo-crypto";
import { File, Paths } from "expo-file-system";
import * as SecureStore from "expo-secure-store";

const KEY_NAME = "cognav.datakey.v1";
const ORS_KEY_NAME = "cognav.orskey.v1";
const AAD = utf8ToBytes("cognav-pilot-v1");

let cachedKey: Uint8Array | null = null;

async function dataKey(): Promise<Uint8Array> {
  if (cachedKey) return cachedKey;
  let hex = await SecureStore.getItemAsync(KEY_NAME);
  if (!hex) {
    hex = bytesToHex(getRandomBytes(32));
    await SecureStore.setItemAsync(KEY_NAME, hex);
  }
  cachedKey = hexToBytes(hex);
  return cachedKey;
}

async function writeEncrypted(name: string, value: unknown) {
  const nonce = getRandomBytes(12);
  const ct = gcm(await dataKey(), nonce, AAD).encrypt(utf8ToBytes(JSON.stringify(value)));
  const f = new File(Paths.document, name);
  if (!f.exists) f.create();
  await f.write(concatBytes(nonce, ct));
}

async function readEncrypted<T>(name: string): Promise<T | null> {
  const f = new File(Paths.document, name);
  if (!f.exists) return null;
  const buf = await f.bytes();
  if (buf.length < 13) return null;
  const pt = gcm(await dataKey(), buf.slice(0, 12), AAD).decrypt(buf.slice(12));
  return JSON.parse(bytesToUtf8(pt)) as T;
}

function remove(name: string) {
  const f = new File(Paths.document, name);
  if (f.exists) f.delete();
}

// ---- plain settings (nothing secret in here) ----
export interface Settings {
  consentAt: string | null;
  participantId: string;
  orsHost: string;
  orsCountry: string;
  mapStyle: string;
  voice: boolean;
}

export const DEFAULT_SETTINGS: Settings = {
  consentAt: null,
  participantId: "",
  orsHost: "https://api.openrouteservice.org",
  orsCountry: "",
  mapStyle: "https://tiles.openfreemap.org/styles/liberty",
  voice: true,
};

export async function loadSettings(): Promise<Settings> {
  const f = new File(Paths.document, "settings.json");
  let s: Settings = { ...DEFAULT_SETTINGS };
  if (f.exists) {
    try {
      s = { ...s, ...JSON.parse(await f.text()) };
    } catch {
      /* corrupted settings: fall back to defaults */
    }
  }
  if (!s.participantId) {
    s.participantId = "P-" + bytesToHex(getRandomBytes(4)).toUpperCase();
    await saveSettings(s);
  }
  return s;
}

export async function saveSettings(s: Settings) {
  const f = new File(Paths.document, "settings.json");
  if (!f.exists) f.create();
  await f.write(JSON.stringify(s));
}

export const getOrsKey = () => SecureStore.getItemAsync(ORS_KEY_NAME);
export const setOrsKey = (k: string) => SecureStore.setItemAsync(ORS_KEY_NAME, k.trim());

// ---- encrypted model and study log ----
export const loadModel = <T>() => readEncrypted<T>("model.enc");
export const saveModel = (m: unknown) => writeEncrypted("model.enc", m);
export const loadStudyLog = async <T>() => (await readEncrypted<T[]>("study.enc")) ?? [];
export const saveStudyLog = (log: unknown[]) => writeEncrypted("study.enc", log);

/** Writes a plain JSON export to the cache folder and returns its URI for the share sheet. */
export async function writeExport(payload: unknown, participantId: string): Promise<string> {
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  const f = new File(Paths.cache, `cognav-pilot-${participantId}-${stamp}.json`);
  if (f.exists) f.delete();
  f.create();
  await f.write(JSON.stringify(payload, null, 1));
  return f.uri;
}

export async function wipeAll() {
  remove("model.enc");
  remove("study.enc");
  remove("settings.json");
  await SecureStore.deleteItemAsync(KEY_NAME);
  await SecureStore.deleteItemAsync(ORS_KEY_NAME);
  cachedKey = null;
}
