/** Plan screen: pick a destination, get ranked routes (301) with confidence (206) and explanation (400). */
import * as Location from "expo-location";
import { Link, Redirect, Stack, router } from "expo-router";
import * as Speech from "expo-speech";
import { useEffect, useState } from "react";
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from "react-native";
import { Explanation } from "../components/Explanation";
import { Consent, ProfileSetup } from "../components/Onboarding";
import { RouteMap } from "../components/RouteMap";
import { Banner, Button, C, Card, Chips, fmtKm, fmtMin, P } from "../components/ui";
import type { Recommendation } from "../engine/core";
import type { LonLat } from "../services/geo";
import { searchPlaces, type Place } from "../services/ors";
import { useApp } from "../state/AppContext";

const TYPE_TEXT = { highway: "Main roads", arterial: "Mixed roads", local: "Quiet streets" } as const;

export default function PlanScreen() {
  const app = useApp();
  const [here, setHere] = useState<LonLat | null>(null);
  const [locErr, setLocErr] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [places, setPlaces] = useState<Place[]>([]);
  const [dest, setDest] = useState<Place | null>(null);
  const [urgency, setUrgency] = useState(0.5);
  const [rec, setRec] = useState<Recommendation | null>(null);
  const [wxSource, setWxSource] = useState("fallback");
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState<"search" | "routes" | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const ready = app.ready && !!app.settings.consentAt && !!app.navigator;

  useEffect(() => {
    if (!ready) return;
    (async () => {
      const perm = await Location.requestForegroundPermissionsAsync();
      if (!perm.granted) {
        setLocErr("Location permission is needed to plan and follow routes.");
        return;
      }
      try {
        const p = await Location.getCurrentPositionAsync({ accuracy: Location.Accuracy.High });
        setHere([p.coords.longitude, p.coords.latitude]);
      } catch {
        setLocErr("Could not get your position. Is location turned on?");
      }
    })();
  }, [ready]);

  if (!app.ready) return <ActivityIndicator style={{ flex: 1 }} />;
  if (!app.settings.consentAt) return <Consent />;
  if (!app.navigator) return <ProfileSetup />;
  if (app.pendingRecord) return <Redirect href="/survey" />;
  if (app.trip) return <Redirect href="/navigate" />;

  const doSearch = async () => {
    if (!query.trim()) return;
    setBusy("search");
    setErr(null);
    try {
      const res = await searchPlaces(await app.orsSettings(), query.trim(), here ?? undefined);
      setPlaces(res);
      if (!res.length) setErr("No places found.");
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(null);
    }
  };

  const pickDest = (p: Place) => {
    setDest(p);
    setPlaces([]);
    setRec(null);
  };

  const getRoutes = async () => {
    if (!here || !dest) return;
    setBusy("routes");
    setErr(null);
    try {
      const { rec: r, weatherSource } = await app.plan(here, dest.coord, urgency);
      setRec(r);
      setWxSource(weatherSource);
      setSelected(r.presented[0].route.id);
      if (app.settings.voice) Speech.speak(r.explanation.short);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(null);
    }
  };

  const start = () => {
    if (!rec || selected === null || !dest) return;
    Speech.stop();
    app.startTrip(rec, selected, dest.coord, dest.label, urgency, wxSource);
    router.push("/navigate");
  };

  return (
    <View style={{ flex: 1, backgroundColor: C.bg }}>
      <Stack.Screen options={{ headerRight: () => (
        <Link href="/settings" asChild><Pressable hitSlop={10}><Text style={st.headerLink}>Settings</Text></Pressable></Link>
      ) }} />
      <View style={{ flex: 1 }}>
        <RouteMap mapStyle={app.settings.mapStyle} routes={rec ? rec.presented.map((s) => s.route) : []}
          activeId={selected} dest={dest?.coord ?? null} center={here}
          onLongPress={(p) => pickDest({ label: `Pinned point ${p[1].toFixed(5)}, ${p[0].toFixed(5)}`, coord: p })} />
      </View>
      <ScrollView style={st.sheet} contentContainerStyle={{ padding: 14, gap: 10 }} keyboardShouldPersistTaps="handled">
        {!app.hasOrsKey && <Banner>Add your free OpenRouteService API key in Settings to get routes.</Banner>}
        {locErr && <Banner>{locErr}</Banner>}
        {!rec && (
          <>
            <View style={st.searchRow}>
              <TextInput style={st.input} placeholder="Where to? (or long-press the map)" value={query}
                onChangeText={setQuery} onSubmitEditing={doSearch} returnKeyType="search" />
              <Button title="Search" kind="secondary" onPress={doSearch} busy={busy === "search"} />
            </View>
            {places.map((p) => (
              <Card key={`${p.coord[0]},${p.coord[1]}`} onPress={() => pickDest(p)}><P>{p.label}</P></Card>
            ))}
            {dest && <P sub>To: {dest.label}</P>}
            <P>How urgent is this trip?</P>
            <Chips value={urgency} onChange={setUrgency} options={[
              { label: "Relaxed", value: 0.2 }, { label: "Normal", value: 0.5 }, { label: "In a hurry", value: 0.9 }]} />
            <Button title="Find routes" onPress={getRoutes} disabled={!here || !dest || !app.hasOrsKey}
              busy={busy === "routes"} />
          </>
        )}
        {err && <Banner>{err}</Banner>}
        {rec && (
          <>
            {rec.cognitive.elevated && <Banner tone="calm">Recent driving looked stressful, so calmer routes are favoured.</Banner>}
            <Explanation e={rec.explanation} />
            {rec.presented.map((s, i) => (
              <Card key={s.route.id} selected={selected === s.route.id} onPress={() => setSelected(s.route.id)}>
                <View style={st.routeRow}>
                  <View style={{ flex: 1 }}>
                    <Text style={st.routeTitle}>{i === 0 ? "Recommended · " : ""}{fmtMin(s.route.timeMin)} · {fmtKm(s.route.distanceKm)}</Text>
                    <P sub>{TYPE_TEXT[s.route.routeType]} · {s.route.turns} turns</P>
                  </View>
                  <View style={st.conf}>
                    <Text style={st.confNum}>{Math.round(s.C * 100)}</Text>
                    <Text style={st.confLbl}>suitability</Text>
                  </View>
                </View>
              </Card>
            ))}
            <P sub>Travel times are free-flow estimates and do not include live traffic.</P>
            <View style={{ flexDirection: "row", gap: 10 }}>
              <Button style={{ flex: 1 }} kind="secondary" title="Back" onPress={() => { setRec(null); Speech.stop(); }} />
              <Button style={{ flex: 2 }} title="Start trip" onPress={start} />
            </View>
          </>
        )}
      </ScrollView>
    </View>
  );
}

const st = StyleSheet.create({
  headerLink: { color: C.primary, fontWeight: "600", fontSize: 15 },
  sheet: { maxHeight: "55%", backgroundColor: C.bg, borderTopWidth: 1, borderColor: C.line },
  searchRow: { flexDirection: "row", gap: 8, alignItems: "center" },
  input: { flex: 1, backgroundColor: C.card, borderWidth: 1, borderColor: C.line, borderRadius: 10, paddingHorizontal: 12,
    paddingVertical: 12, fontSize: 15 },
  routeRow: { flexDirection: "row", alignItems: "center", gap: 10 },
  routeTitle: { fontSize: 16, fontWeight: "700", color: C.text },
  conf: { alignItems: "center", minWidth: 64 },
  confNum: { fontSize: 22, fontWeight: "800", color: C.primary },
  confLbl: { fontSize: 11, color: C.sub },
});
