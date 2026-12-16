import { Stack } from "expo-router";
import { StatusBar } from "expo-status-bar";
import { AppProvider } from "../state/AppContext";

export default function RootLayout() {
  return (
    <AppProvider>
      <StatusBar style="dark" />
      <Stack screenOptions={{ headerTitleStyle: { fontWeight: "700" } }}>
        <Stack.Screen name="index" options={{ title: "CogNav Pilot" }} />
        <Stack.Screen name="navigate" options={{ title: "Navigation", headerBackVisible: false, gestureEnabled: false }} />
        <Stack.Screen name="survey" options={{ title: "Trip survey", headerBackVisible: false, gestureEnabled: false }} />
        <Stack.Screen name="settings" options={{ title: "Settings & data" }} />
      </Stack>
    </AppProvider>
  );
}
