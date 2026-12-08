import {
  BaselineAlertPolicy,
  DEFAULT_CALIBRATION,
  DEFAULT_WARNING_PARAMS,
  SpeedSmoother,
  WET_ROAD_FRICTION,
  buildHazardMessage,
  corridorPolygon,
  isAnimal,
  kmhToMps,
  mpsToKmh,
  processFrame,
  type AlertEvent,
  type AlertLevel,
  type CameraCalibration,
  type FrameResult,
  type Size,
  type SpeedSource,
  type WarningParams,
} from '@road-hazard/core';
import { Link } from 'expo-router';
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';

import { GeolocationSpeedSource, ManualSpeedSource } from '@/adapters/web/geolocationSpeedSource.web';
import { OnnxWorkerDetector } from '@/adapters/web/onnxWorkerDetector.web';
import { CameraFrameSource, VideoFileFrameSource } from '@/adapters/web/videoFrameSource.web';
import { ScreenWakeLock } from '@/adapters/web/wakeLock.web';
import { WebAudioOutput } from '@/adapters/web/webAudioOutput.web';
import { loadSettings, type Settings } from '@/lib/settings';

type Source = 'camera' | 'video';
type Phase = 'idle' | 'loading' | 'running' | 'error';

interface Hud {
  fps: number;
  inferMs: number;
  latencyMs: number;
  speedKmh: number;
  speedSource: 'gps' | 'assumed' | 'demo';
  requiredM: number;
  frame: Size | null;
  top: { level: AlertLevel; label: string } | null;
  counts: { animals: number; vehicles: number };
}

const LEVEL_COLOR: Record<AlertLevel, string> = { info: '#7dd3fc', caution: '#fbbf24', danger: '#ef4444' };

export default function DriveScreen({ source }: { source: Source }) {
  const settings = useMemo<Settings>(() => loadSettings(), []);
  const calibration = useMemo<CameraCalibration>(
    () => ({
      ...DEFAULT_CALIBRATION,
      horizontalFovDeg: settings.horizontalFovDeg,
      mountHeightM: settings.mountHeightM,
      horizonY: settings.horizonY,
      dashboardY: settings.dashboardY,
    }),
    [settings],
  );

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const running = useRef(false);
  const cleanup = useRef<(() => void) | null>(null);
  const demoSpeed = useRef(settings.demoSpeedKmh);
  const [demoSpeedUi, setDemoSpeedUi] = useState(settings.demoSpeedKmh);

  const [phase, setPhase] = useState<Phase>('idle');
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [backend, setBackend] = useState<string>('');
  const [notes, setNotes] = useState<string[]>([]);
  const [alerts, setAlerts] = useState<AlertEvent[]>([]);
  const [wasHidden, setWasHidden] = useState(false);
  const [hud, setHud] = useState<Hud>({
    fps: 0,
    inferMs: 0,
    latencyMs: 0,
    speedKmh: 0,
    speedSource: 'assumed',
    requiredM: 0,
    frame: null,
    top: null,
    counts: { animals: 0, vehicles: 0 },
  });

  const stop = useCallback(() => {
    running.current = false;
    cleanup.current?.();
    cleanup.current = null;
    setPhase('idle');
  }, []);

  useEffect(() => stop, [stop]);

  useEffect(() => {
    const onVis = () => {
      if (document.hidden && running.current) setWasHidden(true);
    };
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, []);

  const start = useCallback(async () => {
    const video = videoRef.current;
    if (!video) return;
    setError(null);
    setPhase('loading');
    const newNotes: string[] = [];

    // Everything below until the first `await` runs inside the tap → audio unlock is allowed.
    const audio = new WebAudioOutput();
    const unlock = audio.unlock();
    const wake = new ScreenWakeLock();
    const detector = new OnnxWorkerDetector({ modelName: settings.modelName, preferWebGPU: true });
    const frames = source === 'camera' ? new CameraFrameSource(video) : new VideoFileFrameSource(video, file!);
    const smoother = new SpeedSmoother();
    const speedSrc: SpeedSource =
      source === 'camera' ? new GeolocationSpeedSource() : new ManualSpeedSource(() => kmhToMps(demoSpeed.current));
    const policy = new BaselineAlertPolicy();

    cleanup.current = () => {
      frames.stop();
      speedSrc.stop();
      detector.dispose();
      wake.release();
      window.speechSynthesis?.cancel();
    };

    try {
      await unlock;
      await wake.acquire().catch(() => undefined);
      if (!wake.supported) newNotes.push('Screen Wake Lock not supported: the screen may sleep.');
      if (calibration.dashboardY >= 1 && source === 'camera') {
        newNotes.push('Dashboard line not set: objects on your dashboard may cause false alerts. Set it on the home screen.');
      }
      await detector.load();
      setBackend(detector.description);
      if (detector.backend === 'wasm') newNotes.push('WebGPU not available: running on CPU (WASM), slower.');
      if (!self.crossOriginIsolated) newNotes.push('Not cross-origin isolated: WASM runs single-threaded.');
      const size = await frames.start();
      const canvas = canvasRef.current!;
      canvas.width = size.width;
      canvas.height = size.height;
      if (source === 'camera' && frames instanceof CameraFrameSource) {
        const s = frames.trackSettings();
        if (s?.width && s.width < 1920) newNotes.push(`Camera gave ${s.width}×${s.height}; far animals need 1080p+.`);
      }
      speedSrc.start(
        (r) => smoother.push(r),
        (m) => newNotes.push(m),
      );
      const voice = audio.voiceStatus(settings.language);
      if (voice.spoken !== settings.language) {
        newNotes.push(
          voice.spoken
            ? `No ${settings.language.toUpperCase()} voice on this device: speaking ${voice.spoken.toUpperCase()} instead.`
            : 'No text-to-speech voice on this device: tones only.',
        );
      }
      setNotes(newNotes);
    } catch (e) {
      cleanup.current?.();
      cleanup.current = null;
      setError(e instanceof Error ? e.message : String(e));
      setPhase('error');
      return;
    }

    running.current = true;
    setPhase('running');

    let fpsEma = 0;
    let latEma = 0.3;
    let lastDone = performance.now();
    let lastHud = 0;
    let consecutiveErrors = 0;

    const onAlert = (a: AlertEvent) => {
      setAlerts((prev) => [a, ...prev].slice(0, 20));
      if (a.level === 'caution') {
        audio.playTone('caution');
      } else if (a.level === 'danger') {
        audio.playTone('danger');
        const lang = audio.voiceStatus(settings.language).spoken;
        if (lang) void audio.speak(buildHazardMessage(a.cls, a.distanceM, lang), lang);
      }
    };

    while (running.current) {
      const g = await frames.grab();
      if (!g || document.hidden) {
        await new Promise((r) => setTimeout(r, 50));
        continue;
      }
      let res;
      try {
        res = await detector.detect({ frame: g.frame, size: g.size });
        // Transient errors (e.g. a video frame not decodable while the file loops) clear on the next success.
        if (consecutiveErrors > 0) setError(null);
        consecutiveErrors = 0;
      } catch (e) {
        if (!running.current) break;
        const message = e instanceof Error ? e.message : String(e);
        setError(message);
        // Back off: a detector that fails instantly must not spin the main thread.
        if (++consecutiveErrors >= 20) {
          running.current = false;
          cleanup.current?.();
          cleanup.current = null;
          setPhase('error');
          break;
        }
        await new Promise((r) => setTimeout(r, 250));
        continue;
      }
      if (!running.current) break;
      const now = performance.now();
      latEma = latEma * 0.9 + ((now - g.timestampMs) / 1000) * 0.1;
      const speed = smoother.get(Date.now());
      const warning: WarningParams = {
        ...DEFAULT_WARNING_PARAMS,
        systemLatencyS: latEma, // measured, not guessed (brief §8)
        friction: settings.wetRoad ? WET_ROAD_FRICTION : DEFAULT_WARNING_PARAMS.friction,
      };
      const fr = processFrame(res.detections, { frame: g.size, calibration, speedMps: speed.speedMps, warning, nowMs: now }, policy);
      draw(canvasRef.current, fr, g.size, calibration);
      if (fr.alert) onAlert(fr.alert);

      const dt = now - lastDone;
      lastDone = now;
      fpsEma = fpsEma === 0 ? 1000 / dt : fpsEma * 0.9 + (1000 / dt) * 0.1;
      if (now - lastHud > 250) {
        lastHud = now;
        setHud({
          fps: fpsEma,
          inferMs: res.timings.inferMs,
          latencyMs: latEma * 1000,
          speedKmh: mpsToKmh(speed.speedMps),
          speedSource: source === 'video' ? 'demo' : speed.source,
          requiredM: fr.warning.totalM,
          frame: g.size,
          top: topHazard(fr),
          counts: {
            animals: fr.hazards.filter((h) => isAnimal(h.detection.cls)).length,
            vehicles: fr.hazards.filter((h) => !isAnimal(h.detection.cls)).length,
          },
        });
      }
    }
  }, [calibration, file, settings, source]);

  const canStart = phase !== 'loading' && phase !== 'running' && (source === 'camera' || file !== null);

  return (
    <div style={styles.root}>
      <video ref={videoRef} style={styles.media} playsInline muted />
      <canvas ref={canvasRef} style={styles.media} />

      {phase === 'running' && (
        <>
          <div style={{ ...styles.panel, top: 12, left: 12 }}>
            <div style={styles.big}>{Math.round(hud.speedKmh)} km/h</div>
            <div style={styles.small}>
              speed: {hud.speedSource === 'gps' ? 'GPS' : hud.speedSource === 'demo' ? 'demo (manual)' : 'assumed (no GPS)'}
            </div>
            <div style={styles.small}>warn distance: {Math.round(hud.requiredM)} m</div>
          </div>
          <div style={{ ...styles.panel, top: 12, right: 12, textAlign: 'right' }}>
            <div style={styles.small}>{backend}</div>
            <div style={styles.small}>
              {hud.fps.toFixed(1)} FPS · model {hud.inferMs.toFixed(0)} ms · end-to-end {hud.latencyMs.toFixed(0)} ms
            </div>
            <div style={styles.small}>
              {hud.frame ? `${hud.frame.width}×${hud.frame.height}` : ''} · animals {hud.counts.animals} · vehicles {hud.counts.vehicles}
            </div>
          </div>
          {hud.top && (
            <div style={{ ...styles.banner, background: LEVEL_COLOR[hud.top.level] }}>{hud.top.label}</div>
          )}
        </>
      )}

      {phase !== 'running' && (
        <div style={styles.startCard}>
          <h2 style={{ margin: '0 0 8px' }}>{source === 'camera' ? 'Live drive' : 'Demo with a dashcam video'}</h2>
          {source === 'video' && (
            <input
              type="file"
              accept="video/*"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              style={{ marginBottom: 12, color: 'white' }}
            />
          )}
          <button disabled={!canStart} onClick={() => void start()} style={{ ...styles.startBtn, opacity: canStart ? 1 : 0.5 }}>
            {phase === 'loading' ? 'Loading model…' : 'Start drive'}
          </button>
          {error && <p style={{ color: '#fca5a5' }}>Error: {error}</p>}
          <p style={styles.disclaimer}>
            Assistive warning only. This app never controls the vehicle. Keep your eyes on the road. M1 baseline: a general
            (COCO) model, not yet trained on Indian roads — it will miss buffaloes, goats, nilgai, camels and many far or night
            animals. Distances are rough estimates.
          </p>
          <Link href="/" style={{ color: '#93c5fd' }}>
            ← Back
          </Link>
        </div>
      )}

      {phase === 'running' && (
        <div style={styles.bottomBar}>
          {source === 'video' && (
            <label style={styles.small}>
              demo speed {demoSpeedUi} km/h{' '}
              <input
                type="range"
                min={0}
                max={120}
                step={5}
                value={demoSpeedUi}
                onChange={(e) => {
                  demoSpeed.current = Number(e.target.value);
                  setDemoSpeedUi(Number(e.target.value));
                }}
              />
            </label>
          )}
          <button onClick={stop} style={styles.stopBtn}>
            Stop
          </button>
          <span style={styles.small}>Assistive only — never controls the vehicle.</span>
        </div>
      )}

      {phase === 'running' && (notes.length > 0 || wasHidden || alerts.length > 0 || error) && (
        <div style={styles.log}>
          {wasHidden && <div style={{ color: '#fbbf24' }}>Detection pauses while the app is in the background (browser limit).</div>}
          {error && <div style={{ color: '#fca5a5' }}>Detector error: {error}</div>}
          {notes.map((n) => (
            <div key={n} style={{ color: '#fbbf24' }}>
              {n}
            </div>
          ))}
          {alerts.slice(0, 5).map((a) => (
            <div key={a.timestampMs} style={{ color: LEVEL_COLOR[a.level] }}>
              {a.level.toUpperCase()} · {a.reason}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function topHazard(fr: FrameResult): Hud['top'] {
  const rank = { info: 0, caution: 1, danger: 2 };
  const top = fr.display
    .filter((d) => d.level !== 'info')
    .sort((a, b) => rank[b.level] - rank[a.level] || (a.hazard.distance?.meters ?? 1e9) - (b.hazard.distance?.meters ?? 1e9))[0];
  if (!top) return null;
  const d = top.hazard.distance;
  const where = top.hazard.zone === 'on_road' ? 'ON ROAD' : top.hazard.zone === 'shoulder' ? 'ROAD EDGE' : 'ROADSIDE';
  return {
    level: top.level,
    label: `${top.hazard.detection.cls.toUpperCase()} · ${d ? `~${Math.round(d.meters)} m` : '? m'} · ${where}`,
  };
}

function draw(canvas: HTMLCanvasElement | null, fr: FrameResult, size: Size, cal: CameraCalibration) {
  const ctx = canvas?.getContext('2d');
  if (!canvas || !ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const lw = Math.max(2, size.width / 640);

  // Corridor (where we drive) and shoulder.
  const poly = (pts: { x: number; y: number }[]) => {
    ctx.beginPath();
    pts.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.closePath();
  };
  ctx.lineWidth = lw;
  poly(corridorPolygon(size, cal, cal.shoulderMargin));
  ctx.strokeStyle = 'rgba(251,191,36,0.35)';
  ctx.stroke();
  poly(corridorPolygon(size, cal));
  ctx.fillStyle = 'rgba(59,130,246,0.10)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(59,130,246,0.6)';
  ctx.stroke();
  // Horizon line used for ground-plane distance.
  ctx.setLineDash([lw * 4, lw * 4]);
  ctx.strokeStyle = 'rgba(255,255,255,0.3)';
  ctx.beginPath();
  ctx.moveTo(0, cal.horizonY * size.height);
  ctx.lineTo(size.width, cal.horizonY * size.height);
  ctx.stroke();
  ctx.setLineDash([]);

  // Dashboard line: detections mostly below it are our own car (e.g. a dashboard idol) and never alert.
  if (cal.dashboardY < 1) {
    const y = cal.dashboardY * size.height;
    ctx.setLineDash([lw * 4, lw * 3]);
    ctx.lineWidth = lw * 1.5;
    ctx.strokeStyle = 'rgba(192,132,252,0.95)';
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(size.width, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = `${Math.round(lw * 8)}px system-ui, sans-serif`;
    ctx.fillStyle = 'rgba(192,132,252,0.95)';
    ctx.fillText('dashboard line — below = our car, ignored', lw * 4, y - lw * 3);
  }

  ctx.font = `${Math.round(lw * 9)}px system-ui, sans-serif`;
  for (const det of fr.ownVehicle) {
    const [x1, y1, x2, y2] = det.box;
    ctx.strokeStyle = 'rgba(168,85,247,0.6)';
    ctx.lineWidth = lw;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = 'rgba(168,85,247,0.9)';
    ctx.fillText(`ignored: on dashboard (${det.cls})`, x1, Math.max(lw * 10, y1 - lw * 2));
  }
  for (const { hazard, level } of fr.display) {
    const [x1, y1, x2, y2] = hazard.detection.box;
    const animal = isAnimal(hazard.detection.cls);
    const color = animal ? LEVEL_COLOR[level] : 'rgba(255,255,255,0.75)';
    ctx.strokeStyle = color;
    ctx.lineWidth = level === 'danger' ? lw * 2 : lw;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const d = hazard.distance;
    const label = `${hazard.detection.cls} ${d ? `${Math.round(d.meters)}m (${Math.round(d.low)}–${Math.round(d.high)})` : ''} ${hazard.detection.score.toFixed(2)}`;
    const tw = ctx.measureText(label).width;
    const th = lw * 11;
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(x1, Math.max(0, y1 - th), tw + lw * 4, th);
    ctx.fillStyle = color;
    ctx.fillText(label, x1 + lw * 2, Math.max(th - lw * 2, y1 - lw * 2));
  }
}

const styles: Record<string, CSSProperties> = {
  root: { position: 'fixed', inset: 0, background: '#000', color: 'white', fontFamily: 'system-ui, sans-serif', overflow: 'hidden' },
  media: { position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' },
  panel: { position: 'absolute', background: 'rgba(0,0,0,0.55)', padding: '8px 12px', borderRadius: 10 },
  big: { fontSize: 32, fontWeight: 700, lineHeight: 1.1 },
  small: { fontSize: 13, opacity: 0.9 },
  banner: {
    position: 'absolute',
    top: 12,
    left: '50%',
    transform: 'translateX(-50%)',
    color: '#000',
    fontWeight: 800,
    fontSize: 26,
    padding: '10px 22px',
    borderRadius: 12,
  },
  startCard: {
    position: 'absolute',
    top: '50%',
    left: '50%',
    transform: 'translate(-50%, -50%)',
    background: 'rgba(17,24,39,0.95)',
    padding: 24,
    borderRadius: 16,
    width: 'min(92vw, 520px)',
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'stretch',
  },
  startBtn: {
    fontSize: 24,
    fontWeight: 800,
    padding: '18px 0',
    borderRadius: 14,
    border: 'none',
    background: '#22c55e',
    color: '#000',
    cursor: 'pointer',
  },
  stopBtn: { fontSize: 18, fontWeight: 700, padding: '10px 26px', borderRadius: 10, border: 'none', background: '#ef4444', color: 'white' },
  bottomBar: {
    position: 'absolute',
    bottom: 12,
    left: 12,
    right: 12,
    display: 'flex',
    gap: 16,
    alignItems: 'center',
    background: 'rgba(0,0,0,0.55)',
    padding: '8px 12px',
    borderRadius: 10,
  },
  log: {
    position: 'absolute',
    bottom: 70,
    left: 12,
    maxWidth: '60vw',
    fontSize: 12,
    background: 'rgba(0,0,0,0.55)',
    padding: '6px 10px',
    borderRadius: 8,
  },
  disclaimer: { fontSize: 13, opacity: 0.8, lineHeight: 1.4 },
};
