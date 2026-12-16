/** Post-trip survey: self-reported stress is ground truth for the detector and is never shown to the model. */
import { Redirect, router } from "expo-router";
import { useState } from "react";
import { ScrollView, StyleSheet, TextInput } from "react-native";
import { Button, C, Card, Chips, H, P } from "../components/ui";
import type { Survey } from "../services/study";
import { useApp } from "../state/AppContext";

const OUTCOME_TEXT = {
  full_adherence: "followed the recommended route",
  partial_deviation: "partly followed it",
  complete_abandonment: "took a different way",
} as const;

export default function SurveyScreen() {
  const app = useApp();
  const [stress, setStress] = useState<number | null>(null);
  const [helpful, setHelpful] = useState<number | null>(null);
  const [followed, setFollowed] = useState<Survey["followed"] | null>(null);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const rec = app.pendingRecord;
  if (!rec) return <Redirect href="/" />;
  const first = rec.episodes[0];

  const submit = async (skip: boolean) => {
    setBusy(true);
    await app.submitSurvey(skip ? null : { stress: stress!, explanationHelpful: helpful === 0 ? null : helpful,
      followed: followed!, comment: comment.trim() });
    router.replace("/");
  };

  return (
    <ScrollView contentContainerStyle={st.page} keyboardShouldPersistTaps="handled">
      <H>Trip finished</H>
      <P sub>{rec.drivenKm.toFixed(1)} km in {Math.round(rec.durationMin)} min{rec.arrived ? "" : " (ended early)"}.
        {first && !first.label.skipped ? ` The app thinks you ${OUTCOME_TEXT[first.label.outcome]}.` : ""}</P>
      <Card style={{ gap: 10 }}>
        <P>How stressed did you feel during this trip?</P>
        <Chips value={stress} onChange={setStress} options={[
          { label: "1 Calm", value: 1 }, { label: "2", value: 2 }, { label: "3", value: 3 }, { label: "4", value: 4 },
          { label: "5 Very", value: 5 }]} />
        <P>Did you follow the route the app recommended?</P>
        <Chips value={followed} onChange={setFollowed} options={[
          { label: "Yes", value: "yes" }, { label: "Partly", value: "partly" }, { label: "No", value: "no" }]} />
        <P>Was the explanation ("{first?.explanation.short.slice(0, 60)}…") helpful?</P>
        <Chips value={helpful} onChange={setHelpful} options={[
          { label: "1 Not at all", value: 1 }, { label: "2", value: 2 }, { label: "3", value: 3 }, { label: "4", value: 4 },
          { label: "5 Very", value: 5 }, { label: "Didn't read it", value: 0 }]} />
        <P>Anything else? (optional)</P>
        <TextInput style={st.input} multiline value={comment} onChangeText={setComment} placeholder="e.g. why you changed route" />
      </Card>
      <Button title="Save" busy={busy} disabled={stress === null || followed === null || helpful === null}
        onPress={() => submit(false)} />
      <Button title="Skip survey" kind="secondary" disabled={busy} onPress={() => submit(true)} />
    </ScrollView>
  );
}

const st = StyleSheet.create({
  page: { padding: 16, gap: 14, backgroundColor: C.bg },
  input: { minHeight: 70, backgroundColor: C.card, borderWidth: 1, borderColor: C.line, borderRadius: 10, padding: 10,
    textAlignVertical: "top" },
});
