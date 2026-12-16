import * as Sharing from "expo-sharing";
import { router } from "expo-router";
import { useState } from "react";
import { Alert, ScrollView, StyleSheet, Switch, TextInput, View } from "react-native";
import { ProfileSetup } from "../components/Onboarding";
import { Banner, Button, C, Card, H, P } from "../components/ui";
import { DEFAULT_SETTINGS } from "../services/storage";
import { weightsOf } from "../engine/userModel";
import { LAYERS } from "../engine/config";
import { useApp } from "../state/AppContext";

export default function SettingsScreen() {
  const app = useApp();
  const [key, setKey] = useState("");
  const [host, setHost] = useState(app.settings.orsHost);
  const [country, setCountry] = useState(app.settings.orsCountry);
  const [style, setStyle] = useState(app.settings.mapStyle);
  const [msg, setMsg] = useState<string | null>(null);
  const [editProfile, setEditProfile] = useState(false);
  const m = app.navigator?.model;

  if (editProfile) return <ProfileSetup onDone={() => setEditProfile(false)} />;

  const save = async () => {
    if (key.trim()) await app.saveOrsKey(key);
    await app.updateSettings({ orsHost: host.trim() || DEFAULT_SETTINGS.orsHost, orsCountry: country.trim().toUpperCase(),
      mapStyle: style.trim() || DEFAULT_SETTINGS.mapStyle });
    setKey("");
    setMsg("Saved.");
  };

  const exportData = async () => {
    try {
      const uri = await app.exportData();
      if (await Sharing.isAvailableAsync()) await Sharing.shareAsync(uri, { mimeType: "application/json", dialogTitle: "Export study data" });
      else setMsg(`Saved to ${uri}`);
    } catch (e: any) {
      setMsg(`Export failed: ${e.message}`);
    }
  };

  return (
    <ScrollView contentContainerStyle={st.page} keyboardShouldPersistTaps="handled">
      <H>Routing</H>
      <Card style={{ gap: 8 }}>
        <P>OpenRouteService API key {app.hasOrsKey ? "(saved)" : "(missing)"}</P>
        <TextInput style={st.input} value={key} onChangeText={setKey} secureTextEntry autoCapitalize="none"
          autoCorrect={false} placeholder={app.hasOrsKey ? "Enter a new key to replace it" : "Paste your key"} />
        <P sub>Free key: sign up at openrouteservice.org, then Dashboard, then create a token.</P>
        <P>Server</P>
        <TextInput style={st.input} value={host} onChangeText={setHost} autoCapitalize="none" autoCorrect={false} />
        <P>Limit place search to a country (2-letter code, optional)</P>
        <TextInput style={st.input} value={country} onChangeText={setCountry} autoCapitalize="characters" maxLength={2}
          placeholder="e.g. IN" />
        <P>Map style URL</P>
        <TextInput style={st.input} value={style} onChangeText={setStyle} autoCapitalize="none" autoCorrect={false} />
        <View style={st.row}>
          <P>Voice guidance</P>
          <Switch value={app.settings.voice} onValueChange={(v) => app.updateSettings({ voice: v })} />
        </View>
        <Button title="Save" onPress={save} />
        {msg && <Banner tone="calm">{msg}</Banner>}
      </Card>

      <H>Study data</H>
      <Card style={{ gap: 8 }}>
        <P>Participant ID: {app.settings.participantId}</P>
        <P>Trips recorded: {app.tripCount}</P>
        {m && <P sub>Model: {m.tripCount} trips learned, {m.nRecalibrations} updates, {m.nSuppressedStress} stress-only updates.
          Layer weights: {weightsOf(m).map((w, i) => `${LAYERS[i]} ${(w * 100).toFixed(0)}%`).join(", ")}</P>}
        <Button title="Export data (JSON)" onPress={exportData} />
        <P sub>The export contains your trips' route choices, outcomes, survey answers and model state, but no GPS tracks.
          Share it only with the research team.</P>
      </Card>

      <H>Profile</H>
      <Card style={{ gap: 8 }}>
        <Button kind="secondary" title="Change profile (restarts learning)" onPress={() => setEditProfile(true)} />
        <Button kind="secondary" title="Reset learned model" onPress={() => Alert.alert("Reset model?",
          "The learned preferences are cleared. Your recorded trips are kept.", [
            { text: "Cancel", style: "cancel" },
            { text: "Reset", style: "destructive", onPress: () => app.resetModel() }])} />
        <Button kind="danger" title="Delete all data and withdraw" onPress={() => Alert.alert("Delete everything?",
          "Model, trips, settings and consent are removed from this phone. Export first if you want to keep a copy.", [
            { text: "Cancel", style: "cancel" },
            { text: "Delete", style: "destructive", onPress: async () => { await app.wipe(); router.replace("/"); } }])} />
      </Card>
    </ScrollView>
  );
}

const st = StyleSheet.create({
  page: { padding: 16, gap: 12, backgroundColor: C.bg },
  input: { backgroundColor: "#fff", borderWidth: 1, borderColor: C.line, borderRadius: 8, padding: 10, fontSize: 14 },
  row: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
});
