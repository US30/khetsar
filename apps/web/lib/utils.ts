import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const CROP_COLORS: Record<string, string> = {
  rice:      "#4CAF50",
  wheat:     "#FFC107",
  cotton:    "#9C27B0",
  sugarcane: "#FF5722",
  maize:     "#2196F3",
  mustard:   "#FF9800",
  other:     "#9E9E9E",
};

export const CROP_NAMES_HI: Record<string, string> = {
  rice: "धान", wheat: "गेहूँ", cotton: "कपास",
  sugarcane: "गन्ना", maize: "मक्का", mustard: "सरसों", other: "अन्य",
};

export function formatArea(ha: number): string {
  if (ha >= 1000) return `${(ha / 1000).toFixed(1)}k ha`;
  return `${ha.toFixed(1)} ha`;
}

export function formatYield(kgHa: number): string {
  return `${kgHa.toFixed(0)} kg/ha`;
}
