"use client";

import { useState, useEffect, useRef } from "react";
import { Loader2, MapPin, Satellite, ChevronDown, Download, AlertCircle, CheckCircle2 } from "lucide-react";
import { cn, CROP_COLORS, CROP_NAMES_HI, formatArea, formatYield } from "@/lib/utils";
import type { BBox, JobStatus } from "@/lib/api";
import { submitInference, pollJob, fetchGeoJSON } from "@/lib/api";

interface JobPanelProps {
  bbox: BBox | null;
  isDrawing: boolean;
  onStartDraw: () => void;
  onStopDraw: () => void;
  onResult: (geojson: GeoJSON.FeatureCollection) => void;
}

type Season = "rabi" | "kharif";

export function JobPanel({ bbox, isDrawing, onStartDraw, onStopDraw, onResult }: JobPanelProps) {
  const [season, setSeason] = useState<Season>("rabi");
  const [year, setYear] = useState<number>(2024);
  const [includeYield, setIncludeYield] = useState(true);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cropStats, setCropStats] = useState<Record<string, number> | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const isRunning = job?.status === "pending" || job?.status === "running";

  const clearPoll = () => {
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null; }
  };

  useEffect(() => () => clearPoll(), []);

  async function handleSubmit() {
    if (!bbox) { setError("Draw an area on the map first."); return; }
    const areaDeg2 = (bbox.max_lon - bbox.min_lon) * (bbox.max_lat - bbox.min_lat);
    if (areaDeg2 > 1.0) { setError("AOI too large — keep under 1°×1° (~100 km²)."); return; }

    setError(null);
    setCropStats(null);
    setJob(null);

    try {
      const newJob = await submitInference({ bbox, season, year, include_yield: includeYield, include_change: false });
      setJob(newJob);

      pollRef.current = setInterval(async () => {
        try {
          const updated = await pollJob(newJob.job_id);
          setJob(updated);

          if (updated.status === "completed") {
            clearPoll();
            if (updated.result_url) {
              const geojson = await fetchGeoJSON(updated.result_url);
              onResult(geojson);
              // Build crop area stats
              const stats: Record<string, number> = {};
              geojson.features.forEach((f) => {
                const name = (f.properties?.crop_name as string) ?? "other";
                stats[name] = (stats[name] ?? 0) + (f.properties?.area_ha ?? 0);
              });
              setCropStats(stats);
            }
          } else if (updated.status === "failed") {
            clearPoll();
            setError(updated.error ?? "Job failed");
          }
        } catch (e) {
          // Network blip — keep polling
        }
      }, 3000);
    } catch (e: any) {
      setError(e.message ?? "Submission failed");
    }
  }

  return (
    <div className="flex flex-col gap-4 h-full overflow-y-auto">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-green-700">KhetSAR 🌾</h1>
        <p className="text-xs text-muted-foreground mt-0.5">Satellite Crop Monitoring · Indian Agriculture</p>
      </div>

      {/* Draw AOI */}
      <div className="rounded-lg border p-3 space-y-2">
        <p className="text-sm font-medium flex items-center gap-1.5">
          <MapPin size={14} className="text-green-600" />
          Area of Interest
        </p>
        <button
          onClick={isDrawing ? onStopDraw : onStartDraw}
          className={cn(
            "w-full rounded-md px-3 py-2 text-sm font-medium transition-colors",
            isDrawing
              ? "bg-red-100 text-red-700 hover:bg-red-200"
              : "bg-green-100 text-green-700 hover:bg-green-200"
          )}
        >
          {isDrawing ? "✕ Cancel drawing" : "✏️ Draw AOI on map"}
        </button>
        {bbox && (
          <p className="text-xs text-muted-foreground font-mono">
            [{bbox.min_lon.toFixed(3)}, {bbox.min_lat.toFixed(3)}] →
            [{bbox.max_lon.toFixed(3)}, {bbox.max_lat.toFixed(3)}]
          </p>
        )}
      </div>

      {/* Season & Year */}
      <div className="rounded-lg border p-3 space-y-3">
        <p className="text-sm font-medium flex items-center gap-1.5">
          <Satellite size={14} className="text-green-600" />
          Acquisition Parameters
        </p>

        <div className="space-y-1">
          <label className="text-xs text-muted-foreground">Season</label>
          <div className="flex gap-2">
            {(["rabi", "kharif"] as Season[]).map((s) => (
              <button
                key={s}
                onClick={() => setSeason(s)}
                className={cn(
                  "flex-1 rounded-md py-1.5 text-sm font-medium capitalize transition-colors",
                  season === s ? "bg-green-600 text-white" : "bg-muted hover:bg-green-50"
                )}
              >
                {s}
                <span className="block text-[10px] font-normal opacity-75">
                  {s === "rabi" ? "Nov–Apr" : "Jun–Oct"}
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-1">
          <label className="text-xs text-muted-foreground">Year</label>
          <select
            value={year}
            onChange={(e) => setYear(parseInt(e.target.value))}
            className="w-full rounded-md border px-3 py-1.5 text-sm bg-background"
          >
            {[2021, 2022, 2023, 2024].map((y) => (
              <option key={y} value={y}>{y}</option>
            ))}
          </select>
        </div>

        <label className="flex items-center gap-2 cursor-pointer">
          <input type="checkbox" checked={includeYield} onChange={(e) => setIncludeYield(e.target.checked)}
            className="rounded" />
          <span className="text-sm">Include yield forecast</span>
        </label>
      </div>

      {/* Submit */}
      <button
        onClick={handleSubmit}
        disabled={!bbox || isRunning}
        className={cn(
          "w-full rounded-lg py-2.5 text-sm font-semibold transition-colors",
          !bbox || isRunning
            ? "bg-muted text-muted-foreground cursor-not-allowed"
            : "bg-green-600 text-white hover:bg-green-700 active:bg-green-800"
        )}
      >
        {isRunning ? (
          <span className="flex items-center justify-center gap-2">
            <Loader2 size={15} className="animate-spin" /> Analysing...
          </span>
        ) : "Run Analysis"}
      </button>

      {/* Error */}
      {error && (
        <div className="flex items-start gap-2 rounded-lg bg-red-50 border border-red-200 p-3">
          <AlertCircle size={14} className="text-red-500 mt-0.5 shrink-0" />
          <p className="text-xs text-red-700">{error}</p>
        </div>
      )}

      {/* Job status */}
      {job && (
        <div className="rounded-lg border p-3 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium">Job {job.job_id.slice(0, 8)}...</span>
            <StatusBadge status={job.status} />
          </div>
          {isRunning && (
            <div className="h-1.5 rounded-full bg-muted overflow-hidden">
              <div className="h-full bg-green-500 rounded-full animate-pulse" style={{ width: "60%" }} />
            </div>
          )}
        </div>
      )}

      {/* Results legend */}
      {cropStats && (
        <div className="rounded-lg border p-3 space-y-2">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium flex items-center gap-1.5">
              <CheckCircle2 size={14} className="text-green-600" />
              Crop Map
            </p>
            {job?.result_url && (
              <a
                href={job.result_url.replace("result.geojson", "report.pdf")}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-1 text-xs text-green-700 hover:underline"
              >
                <Download size={12} /> PDF
              </a>
            )}
          </div>
          <div className="space-y-1.5">
            {Object.entries(cropStats)
              .sort((a, b) => b[1] - a[1])
              .map(([name, ha]) => (
                <div key={name} className="flex items-center gap-2">
                  <div
                    className="w-3 h-3 rounded-sm shrink-0"
                    style={{ backgroundColor: CROP_COLORS[name] ?? "#9E9E9E" }}
                  />
                  <span className="text-xs flex-1 capitalize">
                    {name} <span className="text-muted-foreground">/ {CROP_NAMES_HI[name]}</span>
                  </span>
                  <span className="text-xs font-mono text-muted-foreground">{formatArea(ha)}</span>
                </div>
              ))}
          </div>
        </div>
      )}

      {/* Attribution */}
      <p className="text-[10px] text-muted-foreground mt-auto text-center">
        Data: Sentinel-1/2 © ESA/Copernicus · Model: U-TAE + ViT-S/16 MAE
      </p>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const styles: Record<string, string> = {
    pending: "bg-yellow-100 text-yellow-700",
    running: "bg-blue-100 text-blue-700",
    completed: "bg-green-100 text-green-700",
    failed: "bg-red-100 text-red-700",
  };
  return (
    <span className={cn("text-[10px] font-semibold px-2 py-0.5 rounded-full capitalize", styles[status] ?? "bg-muted")}>
      {status}
    </span>
  );
}
