import { useState } from "react";
import { ScrollView, StyleSheet, View } from "react-native";
import type { UserProfile } from "../engine/types";
import { useApp } from "../state/AppContext";
import { Button, C, Card, Chips, H, P } from "./ui";

export function Consent() {
  const app = useApp();
  return (
    <ScrollView contentContainerStyle={st.page}>
      <H>CogNav Pilot: research study</H>
      <Card style={{ gap: 10 }}>
        <P>This app is a research prototype that recommends driving routes and learns your preferences on this phone.</P>
        <P>What is recorded, on this phone only: the routes you were offered and which one you drove; how often you
          left the route, rerouted, or braked or accelerated hard; and your answers to a short survey after each trip.
          Raw GPS tracks are not stored.</P>
        <P>What leaves the phone: the start and destination of each trip are sent to OpenRouteService to get routes,
          and the approximate start position goes to Open-Meteo for the current weather. Nothing else is uploaded.
          The study data leaves the phone only if you tap "Export" and share the file yourself.</P>
        <P>Your data is encrypted on the phone. You can stop at any time and delete everything in Settings.</P>
        <P>Safety: set the destination before you start driving, or let a passenger operate the phone. Always follow
          the traffic rules and road signs, not the app.</P>
      </Card>
      <Button title="I agree to take part" onPress={app.acceptConsent} />
    </ScrollView>
  );
}

const STYLE: Record<string, UserProfile["statedStyle"]> = {
  highways: { highway: 0.6, arterial: 0.3, local: 0.1 },
  balanced: { highway: 0.34, arterial: 0.33, local: 0.33 },
  quiet: { highway: 0.1, arterial: 0.3, local: 0.6 },
};

export function ProfileSetup({ onDone }: { onDone?: () => void }) {
  const app = useApp();
  const [vehicle, setVehicle] = useState<UserProfile["vehicle"]>("car");
  const [style, setStyle] = useState("balanced");
  const [speed, setSpeed] = useState(0.6);
  const [busy, setBusy] = useState(false);
  return (
    <ScrollView contentContainerStyle={st.page}>
      <H>Your driving profile</H>
      <P sub>This is only the starting point. The app adjusts it from how you actually drive.</P>
      <Card style={{ gap: 10 }}>
        <P>Vehicle</P>
        <Chips value={vehicle} onChange={setVehicle} options={[
          { label: "Car", value: "car" }, { label: "Two-wheeler", value: "two_wheeler" },
          { label: "EV", value: "ev" }, { label: "Truck", value: "truck" }]} />
        <P>Which roads do you prefer?</P>
        <Chips value={style} onChange={setStyle} options={[
          { label: "Highways / main roads", value: "highways" }, { label: "No preference", value: "balanced" },
          { label: "Quiet streets", value: "quiet" }]} />
        <P>How important is arriving as fast as possible?</P>
        <Chips value={speed} onChange={setSpeed} options={[
          { label: "Not very", value: 0.3 }, { label: "Somewhat", value: 0.6 }, { label: "Very", value: 0.9 }]} />
      </Card>
      <View>
        <Button title="Save profile" busy={busy} onPress={async () => {
          setBusy(true);
          await app.setProfile({ vehicle, statedStyle: STYLE[style], speedPref: speed });
          setBusy(false);
          onDone?.();
        }} />
      </View>
    </ScrollView>
  );
}

const st = StyleSheet.create({ page: { padding: 16, gap: 14, backgroundColor: C.bg } });
