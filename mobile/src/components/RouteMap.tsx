import { Camera, GeoJSONSource, Layer, Map, Marker, UserLocation, type CameraRef, type LngLat } from "@maplibre/maplibre-react-native";
import { useEffect, useMemo, useRef } from "react";
import { StyleSheet, View, type NativeSyntheticEvent } from "react-native";
import type { Route } from "../engine/types";
import { bounds, type LonLat } from "../services/geo";
import { C } from "./ui";

export function RouteMap({ mapStyle, routes, activeId, dest, center, follow, onLongPress }: {
  mapStyle: string;
  routes: Route[];
  activeId: number | null;
  dest: LonLat | null;
  center: LonLat | null;
  follow?: boolean;
  onLongPress?: (p: LonLat) => void;
}) {
  const cam = useRef<CameraRef>(null);

  const others = useMemo<GeoJSON.FeatureCollection>(() => ({
    type: "FeatureCollection",
    features: routes.filter((r) => r.id !== activeId && r.coords).map((r) => ({
      type: "Feature", properties: { id: r.id }, geometry: { type: "LineString", coordinates: r.coords! },
    })),
  }), [routes, activeId]);
  const active = useMemo<GeoJSON.FeatureCollection>(() => {
    const r = routes.find((x) => x.id === activeId);
    return { type: "FeatureCollection", features: r?.coords
      ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: r.coords } }] : [] };
  }, [routes, activeId]);

  useEffect(() => {
    if (follow) return;
    const lines = routes.map((r) => r.coords ?? []).filter((l) => l.length);
    if (lines.length) {
      cam.current?.fitBounds(bounds(lines), { padding: { top: 60, bottom: 60, left: 40, right: 40 }, duration: 600 });
    } else if (center) {
      cam.current?.easeTo({ center, zoom: 13, duration: 400 });
    }
  }, [routes, center, follow]);

  return (
    <View style={StyleSheet.absoluteFill}>
      <Map style={StyleSheet.absoluteFill} mapStyle={mapStyle} compass logo={false} attribution
        onLongPress={(e: NativeSyntheticEvent<{ lngLat: LngLat }>) => onLongPress?.(e.nativeEvent.lngLat as LonLat)}>
        <Camera ref={cam} initialViewState={center ? { center, zoom: 13 } : { zoom: 2 }}
          trackUserLocation={follow ? "course" : undefined} zoom={follow ? 16 : undefined} />
        <GeoJSONSource id="others" data={others}>
          <Layer id="others-line" type="line" style={{ lineColor: C.alt, lineWidth: 5, lineOpacity: 0.7, lineCap: "round", lineJoin: "round" }} />
        </GeoJSONSource>
        <GeoJSONSource id="active" data={active}>
          <Layer id="active-casing" type="line" style={{ lineColor: "#FFFFFF", lineWidth: 9, lineCap: "round", lineJoin: "round" }} />
          <Layer id="active-line" type="line" style={{ lineColor: C.route, lineWidth: 6, lineCap: "round", lineJoin: "round" }} />
        </GeoJSONSource>
        {dest && (
          <Marker id="dest" lngLat={dest} anchor="bottom">
            <View style={st.pin} />
          </Marker>
        )}
        <UserLocation heading accuracy />
      </Map>
    </View>
  );
}

const st = StyleSheet.create({
  pin: { width: 18, height: 18, borderRadius: 9, backgroundColor: C.danger, borderWidth: 3, borderColor: "#fff" },
});
