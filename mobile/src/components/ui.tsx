import type { ReactNode } from "react";
import { ActivityIndicator, Pressable, StyleSheet, Text, View, type ViewStyle } from "react-native";

export const C = {
  bg: "#F6F7F9", card: "#FFFFFF", text: "#16202A", sub: "#5B6672", line: "#E1E5EA",
  primary: "#1B5FD1", primaryText: "#FFFFFF", warn: "#B5530A", warnBg: "#FFF3E6", danger: "#B3261E",
  calm: "#1E7F4F", calmBg: "#E8F5EE", route: "#1B5FD1", alt: "#8A96A3",
};

export function Button({ title, onPress, kind = "primary", disabled, busy, style }: {
  title: string; onPress: () => void; kind?: "primary" | "secondary" | "danger"; disabled?: boolean; busy?: boolean;
  style?: ViewStyle;
}) {
  const bg = kind === "primary" ? C.primary : kind === "danger" ? C.danger : C.card;
  const fg = kind === "secondary" ? C.primary : C.primaryText;
  return (
    <Pressable accessibilityRole="button" onPress={onPress} disabled={disabled || busy}
      style={({ pressed }) => [s.btn, { backgroundColor: bg, opacity: disabled ? 0.45 : pressed ? 0.8 : 1 },
        kind === "secondary" && s.btnOutline, style]}>
      {busy ? <ActivityIndicator color={fg} /> : <Text style={[s.btnText, { color: fg }]}>{title}</Text>}
    </Pressable>
  );
}

export function Card({ children, style, selected, onPress }: {
  children: ReactNode; style?: ViewStyle; selected?: boolean; onPress?: () => void;
}) {
  const body = <View style={[s.card, selected && s.cardSel, style]}>{children}</View>;
  return onPress ? <Pressable onPress={onPress} accessibilityRole="button">{body}</Pressable> : body;
}

export function Chips<T extends string | number>({ options, value, onChange }: {
  options: { label: string; value: T }[]; value: T | null; onChange: (v: T) => void;
}) {
  return (
    <View style={s.row}>
      {options.map((o) => (
        <Pressable key={String(o.value)} onPress={() => onChange(o.value)} accessibilityRole="radio"
          accessibilityState={{ selected: o.value === value }}
          style={[s.chip, o.value === value && s.chipOn]}>
          <Text style={[s.chipText, o.value === value && s.chipTextOn]}>{o.label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

export const H = ({ children }: { children: ReactNode }) => <Text style={s.h}>{children}</Text>;
export const P = ({ children, sub }: { children: ReactNode; sub?: boolean }) =>
  <Text style={[s.p, sub && { color: C.sub }]}>{children}</Text>;

export function Banner({ children, tone = "warn" }: { children: ReactNode; tone?: "warn" | "calm" }) {
  return (
    <View style={[s.banner, { backgroundColor: tone === "warn" ? C.warnBg : C.calmBg }]}>
      <Text style={{ color: tone === "warn" ? C.warn : C.calm }}>{children}</Text>
    </View>
  );
}

export const fmtMin = (m: number) => (m >= 60 ? `${Math.floor(m / 60)} h ${Math.round(m % 60)} min` : `${Math.round(m)} min`);
export const fmtKm = (km: number) => (km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(1)} km`);

const s = StyleSheet.create({
  btn: { paddingVertical: 14, paddingHorizontal: 18, borderRadius: 10, alignItems: "center", justifyContent: "center", minHeight: 48 },
  btnOutline: { borderWidth: 1, borderColor: C.primary },
  btnText: { fontSize: 16, fontWeight: "600" },
  card: { backgroundColor: C.card, borderRadius: 12, padding: 14, borderWidth: 1, borderColor: C.line },
  cardSel: { borderColor: C.primary, borderWidth: 2 },
  row: { flexDirection: "row", flexWrap: "wrap", gap: 8 },
  chip: { paddingVertical: 8, paddingHorizontal: 14, borderRadius: 18, borderWidth: 1, borderColor: C.line, backgroundColor: C.card },
  chipOn: { backgroundColor: C.primary, borderColor: C.primary },
  chipText: { color: C.text, fontSize: 14 },
  chipTextOn: { color: C.primaryText, fontWeight: "600" },
  h: { fontSize: 18, fontWeight: "700", color: C.text, marginBottom: 6 },
  p: { fontSize: 15, color: C.text, lineHeight: 21 },
  banner: { padding: 10, borderRadius: 8 },
});
