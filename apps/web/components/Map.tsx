"use client";

import { useEffect, useRef, useCallback } from "react";
import type { Map as MapLibreMap, GeoJSONSource } from "maplibre-gl";
import { CROP_COLORS } from "@/lib/utils";
import type { BBox } from "@/lib/api";

// Dynamic import to avoid SSR issues
let maplibregl: typeof import("maplibre-gl") | null = null;
let MapboxDraw: any = null;

interface MapProps {
  onBBoxChange: (bbox: BBox | null) => void;
  resultGeoJSON: GeoJSON.FeatureCollection | null;
  isDrawing: boolean;
  onMapReady?: (map: MapLibreMap) => void;
}

export function KhetSARMap({ onBBoxChange, resultGeoJSON, isDrawing, onMapReady }: MapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const drawRef = useRef<any>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    let mounted = true;

    (async () => {
      maplibregl = await import("maplibre-gl");
      const DrawModule = await import("@mapbox/mapbox-gl-draw");
      MapboxDraw = DrawModule.default;

      if (!mounted || !containerRef.current) return;

      const map = new maplibregl.Map({
        container: containerRef.current,
        // OpenStreetMap tiles — completely free
        style: {
          version: 8,
          sources: {
            osm: {
              type: "raster",
              tiles: ["https://a.tile.openstreetmap.org/{z}/{x}/{y}.png"],
              tileSize: 256,
              attribution: "© OpenStreetMap contributors",
              maxzoom: 19,
            },
          },
          layers: [{ id: "osm", type: "raster", source: "osm" }],
        },
        center: [77.0, 23.5],  // Centre of India
        zoom: 5,
      });

      mapRef.current = map;

      map.on("load", () => {
        if (!mounted) return;

        // Add crop result source (empty initially)
        map.addSource("crops", { type: "geojson", data: { type: "FeatureCollection", features: [] } });

        // Fill layer per crop class
        map.addLayer({
          id: "crops-fill",
          type: "fill",
          source: "crops",
          paint: {
            "fill-color": [
              "match", ["get", "crop_name"],
              "rice",      CROP_COLORS.rice,
              "wheat",     CROP_COLORS.wheat,
              "cotton",    CROP_COLORS.cotton,
              "sugarcane", CROP_COLORS.sugarcane,
              "maize",     CROP_COLORS.maize,
              "mustard",   CROP_COLORS.mustard,
              CROP_COLORS.other,
            ],
            "fill-opacity": 0.65,
          },
        });

        map.addLayer({
          id: "crops-outline",
          type: "line",
          source: "crops",
          paint: { "line-color": "#fff", "line-width": 0.5, "line-opacity": 0.6 },
        });

        // Tooltip on hover
        const popup = new maplibregl.Popup({ closeButton: false, closeOnClick: false });
        map.on("mousemove", "crops-fill", (e) => {
          if (!e.features?.length) return;
          const f = e.features[0].properties;
          map.getCanvas().style.cursor = "pointer";
          popup
            .setLngLat(e.lngLat)
            .setHTML(
              `<div style="font-size:13px;line-height:1.5">
                <b>${f.crop_name?.toUpperCase()}</b><br>
                Area: ${parseFloat(f.area_ha || 0).toFixed(1)} ha<br>
                Confidence: ${f.confidence ? (parseFloat(f.confidence) * 100).toFixed(0) + "%" : "N/A"}
                ${f.yield_mean_kg_ha ? `<br>Yield: ${parseFloat(f.yield_mean_kg_ha).toFixed(0)} kg/ha` : ""}
              </div>`
            )
            .addTo(map);
        });
        map.on("mouseleave", "crops-fill", () => {
          map.getCanvas().style.cursor = "";
          popup.remove();
        });

        // Draw control for AOI
        const draw = new MapboxDraw({
          displayControlsDefault: false,
          controls: { polygon: false, trash: true },
          defaultMode: "simple_select",
          styles: [
            { id: "gl-draw-polygon-fill", type: "fill", filter: ["all", ["==", "$type", "Polygon"]],
              paint: { "fill-color": "#1976D2", "fill-opacity": 0.15 } },
            { id: "gl-draw-polygon-stroke", type: "line", filter: ["all", ["==", "$type", "Polygon"]],
              paint: { "line-color": "#1976D2", "line-width": 2 } },
            { id: "gl-draw-vertex", type: "circle", filter: ["all", ["==", "meta", "vertex"]],
              paint: { "circle-radius": 5, "circle-color": "#1976D2" } },
          ],
        });

        // @ts-ignore — MapboxDraw is compatible with MapLibre
        map.addControl(draw);
        drawRef.current = draw;

        map.on("draw.create", updateBBox);
        map.on("draw.update", updateBBox);
        map.on("draw.delete", () => onBBoxChange(null));

        function updateBBox() {
          const data = draw.getAll();
          if (!data.features.length) { onBBoxChange(null); return; }
          const coords = (data.features[0].geometry as GeoJSON.Polygon).coordinates[0];
          const lons = coords.map((c) => c[0]);
          const lats = coords.map((c) => c[1]);
          onBBoxChange({
            min_lon: Math.min(...lons), min_lat: Math.min(...lats),
            max_lon: Math.max(...lons), max_lat: Math.max(...lats),
          });
        }

        map.addControl(new maplibregl.NavigationControl(), "top-right");
        map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");

        onMapReady?.(map);
      });
    })();

    return () => {
      mounted = false;
      mapRef.current?.remove();
      mapRef.current = null;
    };
  }, []);

  // Switch draw mode when isDrawing changes
  useEffect(() => {
    if (!drawRef.current) return;
    if (isDrawing) {
      drawRef.current.deleteAll();
      drawRef.current.changeMode("draw_polygon");
    } else {
      drawRef.current.changeMode("simple_select");
    }
  }, [isDrawing]);

  // Update result layer when GeoJSON changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !map.isStyleLoaded()) return;
    const source = map.getSource("crops") as GeoJSONSource | undefined;
    if (!source) return;
    source.setData(resultGeoJSON ?? { type: "FeatureCollection", features: [] });

    if (resultGeoJSON?.features.length) {
      // Fit map to results
      const coords = resultGeoJSON.features.flatMap((f) => {
        const g = f.geometry as GeoJSON.MultiPolygon | GeoJSON.Polygon;
        if (g.type === "Polygon") return g.coordinates[0];
        return g.coordinates.flatMap((r) => r[0]);
      });
      const lons = coords.map((c) => c[0]);
      const lats = coords.map((c) => c[1]);
      map.fitBounds(
        [[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
        { padding: 40, duration: 800 }
      );
    }
  }, [resultGeoJSON]);

  return <div ref={containerRef} className="w-full h-full rounded-lg overflow-hidden" />;
}
