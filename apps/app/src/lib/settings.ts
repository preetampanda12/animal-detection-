import { DEFAULT_CALIBRATION, type Language } from '@road-hazard/core';

/** User settings. Persisted in localStorage on web (AsyncStorage on native later). */
export interface Settings {
  language: Language;
  horizontalFovDeg: number;
  mountHeightM: number;
  horizonY: number;
  /** Where our dashboard starts (fraction of image height); 1 = not visible. */
  dashboardY: number;
  wetRoad: boolean;
  /** Speed used for uploaded videos (they have no GPS), km/h. */
  demoSpeedKmh: number;
  modelName: string;
}

export const DEFAULT_SETTINGS: Settings = {
  language: 'hi',
  horizontalFovDeg: DEFAULT_CALIBRATION.horizontalFovDeg,
  mountHeightM: DEFAULT_CALIBRATION.mountHeightM,
  horizonY: DEFAULT_CALIBRATION.horizonY,
  dashboardY: DEFAULT_CALIBRATION.dashboardY,
  wetRoad: false,
  demoSpeedKmh: 60,
  modelName: 'yolo11n-coco-640',
};

const KEY = 'road-hazard.settings.v1';

export function loadSettings(): Settings {
  try {
    const raw = globalThis.localStorage?.getItem(KEY);
    return raw ? { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<Settings>) } : DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(s: Settings): void {
  try {
    globalThis.localStorage?.setItem(KEY, JSON.stringify(s));
  } catch {
    // storage full / private mode: settings just won't persist
  }
}
