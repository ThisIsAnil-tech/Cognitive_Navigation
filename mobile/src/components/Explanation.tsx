/** 400: short text, detailed text and per-factor contribution bars of the top recommendation. */
import { useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";
import type { Explanation as Expl } from "../engine/explain";
import { C } from "./ui";

export function Explanation({ e }: { e: Expl }) {
  const [open, setOpen] = useState(false);
  const top = [...e.contributions].filter((c) => Math.abs(c.value) > 1e-4)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 6);
  const max = Math.max(1e-6, ...top.map((c) => Math.abs(c.value)));
  return (
    <View style={st.box}>
      <Text style={st.short}>{e.short}</Text>
      <Pressable onPress={() => setOpen(!open)} accessibilityRole="button">
        <Text style={st.link}>{open ? "Hide details" : "Why this route?"}</Text>
      </Pressable>
      {open && (
        <View style={{ gap: 6, marginTop: 6 }}>
          <Text style={st.detail}>{e.detailed}</Text>
          {top.map((c) => (
            <View key={c.factor} style={st.barRow}>
              <Text style={st.barLabel} numberOfLines={2}>{c.factor}</Text>
              <View style={st.barTrack}>
                <View style={[st.bar, { width: `${(Math.abs(c.value) / max) * 100}%`,
                  backgroundColor: c.value >= 0 ? C.calm : C.danger }]} />
              </View>
              <Text style={st.barVal}>{c.value >= 0 ? "+" : "−"}{Math.abs(c.value).toFixed(3)}</Text>
            </View>
          ))}
          <Text style={st.note}>Green bars favour this route over the best alternative of another road type; red bars count against it.</Text>
        </View>
      )}
    </View>
  );
}

const st = StyleSheet.create({
  box: { backgroundColor: "#EEF3FC", borderRadius: 10, padding: 12 },
  short: { fontSize: 15, color: C.text, lineHeight: 21 },
  link: { color: C.primary, fontWeight: "600", marginTop: 6 },
  detail: { fontSize: 13, color: C.sub, lineHeight: 19 },
  barRow: { flexDirection: "row", alignItems: "center", gap: 6 },
  barLabel: { width: 120, fontSize: 12, color: C.text },
  barTrack: { flex: 1, height: 10, backgroundColor: "#DDE4EE", borderRadius: 5, overflow: "hidden" },
  bar: { height: 10, borderRadius: 5 },
  barVal: { width: 52, fontSize: 11, color: C.sub, textAlign: "right" },
  note: { fontSize: 11, color: C.sub },
});
