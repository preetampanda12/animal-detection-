import type { SpeedReading } from './speed';
import type { Detection, Rect, Size } from './types';
import type { Language, MessagePart } from './voice';

/**
 * Platform adapters (brief §2 "portability rule"). The core never talks to a
 * camera, model runtime, GPS or speaker directly; each platform (web, React
 * Native, Phase-2 hardware) implements these interfaces.
 *
 * `TFrame` is the platform's frame type (web: ImageBitmap/HTMLVideoElement,
 * RN: VisionCamera Frame, hardware: a raw buffer). The core never looks inside it.
 */
export interface FrameSource<TFrame> {
  start(): Promise<Size>;
  stop(): void;
  /** Latest frame and its capture time, or null if none yet. */
  grab(): Promise<{ frame: TFrame; size: Size; timestampMs: number } | null>;
}

export interface DetectRequest<TFrame> {
  frame: TFrame;
  size: Size;
  /** Optional crop (e.g. far-range region); default = whole frame. */
  roi?: Rect;
}

export interface DetectResult {
  detections: Detection[];
  /** Time spent in the detector, ms (pre + inference + post). */
  timings: { preMs: number; inferMs: number; postMs: number };
}

export interface Detector<TFrame> {
  /** e.g. "yolo11n-coco-640 (webgpu)" — shown in the UI and logged. */
  readonly description: string;
  load(): Promise<void>;
  detect(req: DetectRequest<TFrame>): Promise<DetectResult>;
  dispose(): void;
}

export interface SpeedSource {
  start(onReading: (r: SpeedReading) => void, onError: (message: string) => void): void;
  stop(): void;
}

export interface AudioOutput {
  /** Must be called from a user gesture on web (autoplay rules). */
  unlock(): Promise<void>;
  playTone(kind: 'caution' | 'danger'): void;
  speak(parts: readonly MessagePart[], lang: Language): Promise<void>;
  isSpeaking(): boolean;
}
