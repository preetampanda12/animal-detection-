/**
 * Smooths raw GPS speed readings. Phone GPS speed is noisy (jumps of several
 * km/h) and arrives about once per second, sometimes not at all (tunnels,
 * indoor testing). We use an exponential moving average (each new reading moves
 * the estimate part of the way, `alpha`), and report the speed as stale when no
 * reading arrived recently, so the app can fall back to an assumed speed.
 */
export interface SpeedReading {
  /** Metres/second, or null if the device did not report speed. */
  speedMps: number | null;
  timestampMs: number;
  /** Reported accuracy of the speed, m/s, if known. */
  accuracyMps?: number | null;
}

export interface SpeedState {
  speedMps: number;
  /** 'gps' = recent real reading, 'assumed' = no recent reading, fallback value used. */
  source: 'gps' | 'assumed';
}

export interface SpeedSmootherOptions {
  alpha: number;
  staleAfterMs: number;
  /** Used when GPS is unavailable/stale. Conservative = assume fairly fast. */
  fallbackSpeedMps: number;
}

export const DEFAULT_SPEED_OPTIONS: SpeedSmootherOptions = {
  alpha: 0.4,
  staleAfterMs: 4000,
  fallbackSpeedMps: 60 / 3.6,
};

export class SpeedSmoother {
  private value: number | null = null;
  private lastMs = -Infinity;

  constructor(private readonly opts: SpeedSmootherOptions = DEFAULT_SPEED_OPTIONS) {}

  push(r: SpeedReading): void {
    if (r.speedMps === null || !Number.isFinite(r.speedMps) || r.speedMps < 0) return;
    this.value = this.value === null ? r.speedMps : this.value + this.opts.alpha * (r.speedMps - this.value);
    this.lastMs = r.timestampMs;
  }

  get(nowMs: number): SpeedState {
    if (this.value === null || nowMs - this.lastMs > this.opts.staleAfterMs) {
      return { speedMps: this.opts.fallbackSpeedMps, source: 'assumed' };
    }
    return { speedMps: this.value, source: 'gps' };
  }

  reset(): void {
    this.value = null;
    this.lastMs = -Infinity;
  }
}
