import type { FrameSource, Size } from '@road-hazard/core';

/**
 * `FrameSource` adapters for the web. Both wrap an <video> element:
 * - CameraFrameSource: live rear camera via getUserMedia (needs HTTPS or localhost)
 * - VideoFileFrameSource: an uploaded dashcam video file (demo / evaluation)
 */
abstract class VideoElementSource implements FrameSource<HTMLVideoElement> {
  constructor(protected readonly video: HTMLVideoElement) {}

  abstract start(): Promise<Size>;
  abstract stop(): void;

  protected size(): Size {
    return { width: this.video.videoWidth, height: this.video.videoHeight };
  }

  async grab() {
    const v = this.video;
    if (v.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || v.videoWidth === 0) return null;
    return { frame: v, size: this.size(), timestampMs: performance.now() };
  }
}

export class CameraFrameSource extends VideoElementSource {
  private stream: MediaStream | null = null;

  async start(): Promise<Size> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API not available. Open the app over HTTPS (or localhost).');
    }
    // Ask for the highest practical resolution: distant animals are only a few pixels tall (brief §7).
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        frameRate: { ideal: 30 },
      },
    });
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.playsInline = true;
    await this.video.play();
    return this.size();
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  /** Actual settings the browser granted (may be lower than requested). */
  trackSettings(): MediaTrackSettings | null {
    return this.stream?.getVideoTracks()[0]?.getSettings() ?? null;
  }
}

export class VideoFileFrameSource extends VideoElementSource {
  private url: string | null = null;

  constructor(
    video: HTMLVideoElement,
    private readonly file: File,
  ) {
    super(video);
  }

  async start(): Promise<Size> {
    this.url = URL.createObjectURL(this.file);
    this.video.srcObject = null;
    this.video.src = this.url;
    this.video.muted = true;
    this.video.playsInline = true;
    this.video.loop = true;
    await new Promise<void>((resolve, reject) => {
      this.video.onloadeddata = () => resolve();
      this.video.onerror = () => reject(new Error('This video format cannot be played by the browser.'));
    });
    await this.video.play();
    return this.size();
  }

  stop(): void {
    this.video.pause();
    this.video.removeAttribute('src');
    this.video.load();
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = null;
  }
}
