/** App state: the on-device navigator (105), settings, the active trip and the study log. */
import Constants from "expo-constants";
import { getRandomBytes } from "expo-crypto";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { CognitiveNavigator, type Recommendation } from "../engine/core";
import type { DriftDecision } from "../engine/drift";
import type { TelemetryEvent, TripContext, UserProfile } from "../engine/types";
import { migrate, type LocalUserModel } from "../engine/userModel";
import type { LonLat } from "../services/geo";
import { candidateRoutes, type OrsSettings } from "../services/ors";
import * as store from "../services/storage";
import { buildRecord, type StudyRecord, type Survey } from "../services/study";
import { TripRecorder } from "../services/trip";
import { currentWeather } from "../services/weather";

export interface ActiveTrip {
  recorder: TripRecorder;
  destLabel: string;
  weatherSource: string;
  urgency: number;
}

interface AppState {
  ready: boolean;
  settings: store.Settings;
  hasOrsKey: boolean;
  navigator: CognitiveNavigator | null;
  trip: ActiveTrip | null;
  pendingRecord: StudyRecord | null;
  tripCount: number;
  version: number; // bumped to re-render after in-place mutations
  orsSettings: () => Promise<OrsSettings>;
  acceptConsent: () => Promise<void>;
  setProfile: (p: UserProfile) => Promise<void>;
  updateSettings: (patch: Partial<store.Settings>) => Promise<void>;
  saveOrsKey: (k: string) => Promise<void>;
  plan: (from: LonLat, to: LonLat, urgency: number) => Promise<{ rec: Recommendation; weatherSource: string }>;
  startTrip: (rec: Recommendation, selectedId: number, dest: LonLat, destLabel: string, urgency: number, weatherSource: string) => void;
  reroute: (from: LonLat) => Promise<Recommendation>;
  finishTrip: (arrived: boolean) => Promise<StudyRecord | null>;
  submitSurvey: (s: Survey | null) => Promise<void>;
  exportData: () => Promise<string>;
  resetModel: () => Promise<void>;
  wipe: () => Promise<void>;
  bump: () => void;
}

const Ctx = createContext<AppState | null>(null);
const nowS = () => Date.now() / 1000;
const appVersion = Constants.expoConfig?.version ?? "dev";
const hex = (n: number) => Array.from(getRandomBytes(n), (b) => b.toString(16).padStart(2, "0")).join("");

export function AppProvider({ children }: { children: ReactNode }) {
  const [ready, setReady] = useState(false);
  const [settings, setSettings] = useState<store.Settings>(store.DEFAULT_SETTINGS);
  const [hasOrsKey, setHasOrsKey] = useState(false);
  const [tripCount, setTripCount] = useState(0);
  const [version, setVersion] = useState(0);
  const [pendingRecord, setPending] = useState<StudyRecord | null>(null);
  const nav = useRef<CognitiveNavigator | null>(null);
  const trip = useRef<ActiveTrip | null>(null);
  const telemetry = useRef<TelemetryEvent[]>([]); // rolling, in memory only
  const bump = useCallback(() => setVersion((v) => v + 1), []);

  useEffect(() => {
    (async () => {
      try {
        setSettings(await store.loadSettings());
        setHasOrsKey(!!(await store.getOrsKey()));
        const raw = await store.loadModel<LocalUserModel>();
        if (raw) nav.current = new CognitiveNavigator(raw.profile, migrate(raw));
        setTripCount((await store.loadStudyLog()).length);
      } catch (e) {
        console.warn("load failed", e);
      } finally {
        setReady(true);
      }
    })();
  }, []);

  const orsSettings = useCallback(async (): Promise<OrsSettings> => {
    const apiKey = await store.getOrsKey();
    if (!apiKey) throw new Error("Add your OpenRouteService API key in Settings first.");
    return { host: settings.orsHost, apiKey, country: settings.orsCountry || undefined };
  }, [settings]);

  const updateSettings = useCallback(async (patch: Partial<store.Settings>) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    await store.saveSettings(next);
  }, [settings]);

  const pruneTelemetry = () => {
    // in place: the active TripRecorder holds a reference to this same array
    const cut = nowS() - 3600;
    const buf = telemetry.current;
    const keep = buf.filter((e) => e.t >= cut);
    buf.length = 0;
    buf.push(...keep);
  };

  const recommend = useCallback(async (from: LonLat, to: LonLat, urgency: number) => {
    if (!nav.current) throw new Error("Set up your driver profile first.");
    const ors = await orsSettings();
    const hour = new Date().getHours() + new Date().getMinutes() / 60;
    const [routes, wx] = await Promise.all([candidateRoutes(ors, from, to), currentWeather(from, Math.floor(hour))]);
    const ctx: TripContext = { hour, urgency, rain: wx.rain, night: wx.night };
    pruneTelemetry();
    const t = nowS();
    const quality = trip.current ? trip.current.recorder.quality(t) : 1;
    return { rec: nav.current.recommend(routes, ctx, telemetry.current, t, quality), weatherSource: wx.source };
  }, [orsSettings]);

  const value = useMemo<AppState>(() => ({
    ready, settings, hasOrsKey, navigator: nav.current, trip: trip.current, pendingRecord, tripCount, version,
    orsSettings, updateSettings, bump,
    acceptConsent: () => updateSettings({ consentAt: new Date().toISOString() }),
    setProfile: async (p) => {
      nav.current = new CognitiveNavigator(p);
      await store.saveModel(nav.current.model);
      bump();
    },
    saveOrsKey: async (k) => {
      await store.setOrsKey(k);
      setHasOrsKey(!!k.trim());
    },
    plan: (from, to, urgency) => recommend(from, to, urgency),
    startTrip: (rec, selectedId, dest, destLabel, urgency, weatherSource) => {
      const t = nowS();
      const r = new TripRecorder(dest, telemetry.current, t);
      r.startEpisode(rec, "start", t, selectedId);
      trip.current = { recorder: r, destLabel, weatherSource, urgency };
      bump();
    },
    reroute: async (from) => {
      const tr = trip.current;
      if (!tr) throw new Error("No active trip");
      try {
        const { rec } = await recommend(from, tr.recorder.dest, tr.urgency);
        tr.recorder.startEpisode(rec, "auto_reroute", nowS());
        bump();
        return rec;
      } catch (e) {
        tr.recorder.rerouteFailed(nowS());
        throw e;
      }
    },
    finishTrip: async (arrived) => {
      const tr = trip.current;
      const n = nav.current;
      trip.current = null;
      if (!tr || !n) return null;
      const r = tr.recorder;
      const labels = r.label(arrived);
      // 302-307, in the order the recommendations were made
      const decisions: (DriftDecision | null)[] = r.episodes.map((e, i) =>
        labels[i].skipped ? null : n.feedback(e.rec, labels[i].chosenId, labels[i].outcome));
      await store.saveModel(n.model);
      const record = buildRecord({ tripId: hex(6), participantId: settings.participantId, appVersion, rec: r,
        endedAt: nowS(), arrived, labels, decisions, model: n.model, weatherSource: tr.weatherSource });
      setPending(record);
      bump();
      return record;
    },
    submitSurvey: async (s) => {
      if (!pendingRecord) return;
      const log = await store.loadStudyLog<StudyRecord>();
      log.push({ ...pendingRecord, survey: s });
      await store.saveStudyLog(log);
      setTripCount(log.length);
      setPending(null);
    },
    exportData: async () => {
      const log = await store.loadStudyLog<StudyRecord>();
      const m = nav.current?.model ?? null;
      return store.writeExport({
        format: "cognav-pilot-export", version: 1, exportedAt: new Date().toISOString(), appVersion,
        participantId: settings.participantId, consentAt: settings.consentAt,
        profile: m?.profile ?? null, trips: log,
        model: m && { layerLogits: m.layerLogits, styleLogits: m.styleLogits, tripCount: m.tripCount,
          nRecalibrations: m.nRecalibrations, nSuppressedStress: m.nSuppressedStress, nRollbacks: m.nRollbacks },
      }, settings.participantId);
    },
    resetModel: async () => {
      if (!nav.current) return;
      nav.current = new CognitiveNavigator(nav.current.model.profile);
      await store.saveModel(nav.current.model);
      bump();
    },
    wipe: async () => {
      await store.wipeAll();
      nav.current = null;
      trip.current = null;
      telemetry.current.length = 0;
      setPending(null);
      setTripCount(0);
      setSettings(await store.loadSettings());
      bump();
    },
  }), [ready, settings, hasOrsKey, pendingRecord, tripCount, version, orsSettings, updateSettings, bump, recommend]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp outside AppProvider");
  return v;
}
