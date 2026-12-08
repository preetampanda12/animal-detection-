import type { SpeedReading, SpeedSource } from '@road-hazard/core';

/** `SpeedSource` for the web: Geolocation API `coords.speed` (m/s, often null when stationary). */
export class GeolocationSpeedSource implements SpeedSource {
  private watchId: number | null = null;

  start(onReading: (r: SpeedReading) => void, onError: (message: string) => void): void {
    if (!('geolocation' in navigator)) {
      onError('GPS not available in this browser.');
      return;
    }
    this.watchId = navigator.geolocation.watchPosition(
      (pos) => onReading({ speedMps: pos.coords.speed, timestampMs: pos.timestamp }),
      (err) => onError(err.code === err.PERMISSION_DENIED ? 'Location permission denied: speed is assumed.' : err.message),
      { enableHighAccuracy: true, maximumAge: 0, timeout: 10_000 },
    );
  }

  stop(): void {
    if (this.watchId !== null) navigator.geolocation.clearWatch(this.watchId);
    this.watchId = null;
  }
}

/** Fixed speed (for uploaded videos, which have no GPS). */
export class ManualSpeedSource implements SpeedSource {
  private timer: ReturnType<typeof setInterval> | null = null;
  constructor(private readonly getSpeedMps: () => number) {}

  start(onReading: (r: SpeedReading) => void): void {
    const tick = () => onReading({ speedMps: this.getSpeedMps(), timestampMs: Date.now() });
    tick();
    this.timer = setInterval(tick, 500);
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }
}
