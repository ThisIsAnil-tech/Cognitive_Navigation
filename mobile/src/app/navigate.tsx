/** Navigation screen: follows the route, records telemetry (302) and reroutes with fresh recommendations. */
import * as Location from "expo-location";
import { Redirect, router } from "expo-router";
import { useKeepAwake } from "expo-keep-awake";
import * as Speech from "expo-speech";
import { useEffect, useRef, useState } from "react";
import { Alert, Modal, ScrollView, StyleSheet, Text, View } from "react-native";
import { RouteMap } from "../components/RouteMap";
import { Banner, Button, C, Card, fmtKm, fmtMin, P } from "../components/ui";
import type { LonLat } from "../services/geo";
import type { Progress } from "../services/trip";
import { useApp } from "../state/AppContext";

export default function NavigateScreen() {
  useKeepAwake();
  const app = useApp();
  const trip = app.trip;
  const [progress, setProgress] = useState<Progress | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [picker, setPicker] = useState(false);
  const busy = useRef(false);
  const done = useRef(false);
  const appRef = useRef(app);
  appRef.current = app;

  const say = (text: string) => {
    if (appRef.current.settings.voice) Speech.speak(text);
  };

  const finish = async (arrived: boolean) => {
    if (done.current) return;
    done.current = true;
    Speech.stop();
    if (arrived) say("You have arrived.");
    await appRef.current.finishTrip(arrived);
    router.replace("/survey");
  };

  useEffect(() => {
    if (!trip) return;
    let sub: Location.LocationSubscription | null = null;
    let alive = true;
    (async () => {
      sub = await Location.watchPositionAsync(
        { accuracy: Location.Accuracy.BestForNavigation, timeInterval: 1000, distanceInterval: 0 },
        async (loc) => {
          if (!alive || done.current) return;
          const p: LonLat = [loc.coords.longitude, loc.coords.latitude];
          const res = trip.recorder.onFix({ t: loc.timestamp / 1000, p, acc: loc.coords.accuracy ?? 999,
            speed: loc.coords.speed ?? null });
          setProgress(res.progress);
          if (res.arrived) return finish(true);
          if (res.speak) say(res.speak);
          if (res.needReroute && !busy.current) {
            busy.current = true;
            setStatus("Off route: finding new routes…");
            try {
              const rec = await appRef.current.reroute(p);
              const top = rec.presented[0];
              setStatus(null);
              say(`New route. ${rec.cognitive.elevated ? "Choosing a calmer route. " : ""}${rec.explanation.short}`);
              if (top.route.steps?.[1]) say(top.route.steps[1].instruction);
            } catch (e: any) {
              setStatus(`Reroute failed: ${e.message}. Will retry.`);
            } finally {
              busy.current = false;
            }
          }
        },
      );
    })();
    return () => {
      alive = false;
      sub?.remove();
    };
    // the subscription lives for the whole trip
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trip]);

  if (!trip) return <Redirect href="/" />;
  const ep = trip.recorder.current;
  const active = ep.rec.routes[ep.activeId];

  const endTrip = () => Alert.alert("End trip?", "Use this if you are stopping before the destination.", [
    { text: "Keep driving", style: "cancel" },
    { text: "End trip", style: "destructive", onPress: () => finish(false) },
  ]);

  return (
    <View style={{ flex: 1, backgroundColor: C.bg }}>
      <View style={st.banner}>
        <Text style={st.instr} numberOfLines={2}>{progress?.nextInstruction ?? "Follow the highlighted route"}</Text>
        {progress?.distToNextM != null && <Text style={st.dist}>{fmtKm(progress.distToNextM / 1000)}</Text>}
      </View>
      <View style={{ flex: 1 }}>
        <RouteMap mapStyle={app.settings.mapStyle} routes={ep.rec.presented.map((s) => s.route)} activeId={ep.activeId}
          dest={trip.recorder.dest} center={null} follow />
      </View>
      <View style={st.footer}>
        {status && <Banner>{status}</Banner>}
        {ep.rec.cognitive.elevated && <Banner tone="calm">Calmer routing is on for this part of the trip.</Banner>}
        {progress?.offRoute && !status && <Banner>Off route ({Math.round(progress.distanceToRoute)} m)</Banner>}
        <P sub>To {trip.destLabel}{progress ? ` · ${fmtKm(progress.remainingM / 1000)} left` : ""} · route planned for {fmtMin(active.timeMin)}</P>
        <View style={{ flexDirection: "row", gap: 10 }}>
          <Button style={{ flex: 1 }} kind="secondary" title="Change route" onPress={() => setPicker(true)} />
          <Button style={{ flex: 1 }} kind="danger" title="End trip" onPress={endTrip} />
        </View>
      </View>
      <Modal visible={picker} animationType="slide" transparent onRequestClose={() => setPicker(false)}>
        <View style={st.modalBg}>
          <ScrollView style={st.modal} contentContainerStyle={{ gap: 10, padding: 16 }}>
            <P>Pick another route (passenger, or when parked):</P>
            {ep.rec.presented.map((s, i) => (
              <Card key={s.route.id} selected={s.route.id === ep.activeId} onPress={() => {
                trip.recorder.changeRoute(s.route.id, Date.now() / 1000);
                setPicker(false);
                app.bump();
              }}>
                <Text style={{ fontWeight: "700" }}>{i === 0 ? "Recommended · " : ""}{fmtMin(s.route.timeMin)} · {fmtKm(s.route.distanceKm)}</Text>
                <P sub>suitability {Math.round(s.C * 100)}</P>
              </Card>
            ))}
            <Button kind="secondary" title="Cancel" onPress={() => setPicker(false)} />
          </ScrollView>
        </View>
      </Modal>
    </View>
  );
}

const st = StyleSheet.create({
  banner: { backgroundColor: C.primary, padding: 14, flexDirection: "row", alignItems: "center", gap: 12 },
  instr: { flex: 1, color: "#fff", fontSize: 18, fontWeight: "700" },
  dist: { color: "#fff", fontSize: 20, fontWeight: "800" },
  footer: { padding: 12, gap: 8, backgroundColor: C.bg, borderTopWidth: 1, borderColor: C.line },
  modalBg: { flex: 1, backgroundColor: "rgba(0,0,0,0.35)", justifyContent: "flex-end" },
  modal: { maxHeight: "70%", backgroundColor: C.bg, borderTopLeftRadius: 16, borderTopRightRadius: 16 },
});
