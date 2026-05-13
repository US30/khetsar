"use client";

import { useState, useCallback } from "react";
import dynamic from "next/dynamic";
import { JobPanel } from "@/components/JobPanel";
import type { BBox } from "@/lib/api";

// Dynamic import prevents MapLibre SSR crash
const KhetSARMap = dynamic(
  () => import("@/components/Map").then((m) => ({ default: m.KhetSARMap })),
  { ssr: false, loading: () => <div className="w-full h-full bg-slate-100 animate-pulse rounded-lg" /> }
);

export default function Home() {
  const [bbox, setBBox] = useState<BBox | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [resultGeoJSON, setResultGeoJSON] = useState<GeoJSON.FeatureCollection | null>(null);

  const handleResult = useCallback((geojson: GeoJSON.FeatureCollection) => {
    setResultGeoJSON(geojson);
  }, []);

  const handleStartDraw = useCallback(() => {
    setIsDrawing(true);
    setBBox(null);
    setResultGeoJSON(null);
  }, []);

  const handleStopDraw = useCallback(() => {
    setIsDrawing(false);
  }, []);

  return (
    <main className="flex h-screen w-screen overflow-hidden bg-background">
      {/* Sidebar */}
      <aside className="w-80 shrink-0 border-r bg-card shadow-sm p-4 flex flex-col gap-0 overflow-hidden">
        <JobPanel
          bbox={bbox}
          isDrawing={isDrawing}
          onStartDraw={handleStartDraw}
          onStopDraw={handleStopDraw}
          onResult={handleResult}
        />
      </aside>

      {/* Map */}
      <section className="flex-1 relative">
        <KhetSARMap
          onBBoxChange={(b) => { setBBox(b); setIsDrawing(false); }}
          resultGeoJSON={resultGeoJSON}
          isDrawing={isDrawing}
        />

        {/* Drawing hint banner */}
        {isDrawing && (
          <div className="absolute top-4 left-1/2 -translate-x-1/2 bg-blue-600 text-white text-sm px-4 py-2 rounded-full shadow-lg pointer-events-none z-10">
            Click to draw polygon · Double-click to finish
          </div>
        )}
      </section>
    </main>
  );
}
