import type { ProjectClass } from './types';

/**
 * Voice messages (brief §9). Primary method = pre-recorded clips joined from
 * parts (object + distance bucket + action), because phone TTS voices differ and
 * Odia TTS is often missing. Fallback = device TTS using the same text.
 *
 * Each message is a list of "parts". Each part has a clip id (file name of a
 * recording, e.g. `hi/obj.cow.mp3`) and the text to speak if no clip exists.
 *
 * NOTE: the Hindi and Odia texts below must be reviewed by native speakers
 * before recording the clips.
 */
export type Language = 'en' | 'hi' | 'or';

export const LANGUAGE_TAGS: Record<Language, string> = { en: 'en-IN', hi: 'hi-IN', or: 'or-IN' };

/** Distance buckets used in messages; we always round DOWN (say nearer, never farther). */
export const DISTANCE_BUCKETS_M = [20, 30, 40, 50, 60, 70, 80, 100] as const;

export function distanceBucket(meters: number): number | null {
  if (!Number.isFinite(meters)) return null;
  let bucket: number | null = null;
  for (const b of DISTANCE_BUCKETS_M) if (meters >= b) bucket = b;
  return bucket; // null = closer than 20 m → message without a number ("right ahead")
}

const OBJECT_WORDS: Record<Language, Partial<Record<ProjectClass, string>>> = {
  en: {
    cow: 'cow', buffalo: 'buffalo', dog: 'dog', goat: 'goat', sheep: 'sheep', pig: 'pig',
    horse_donkey: 'horse', deer_nilgai: 'nilgai', elephant: 'elephant', camel: 'camel',
    person: 'person', two_wheeler: 'two-wheeler', auto_rickshaw: 'auto', car: 'car',
    bus_truck: 'truck', tractor: 'tractor',
  },
  hi: {
    cow: 'गाय', buffalo: 'भैंस', dog: 'कुत्ता', goat: 'बकरी', sheep: 'भेड़', pig: 'सुअर',
    horse_donkey: 'घोड़ा', deer_nilgai: 'नीलगाय', elephant: 'हाथी', camel: 'ऊँट',
    person: 'आदमी', two_wheeler: 'बाइक', auto_rickshaw: 'ऑटो', car: 'गाड़ी',
    bus_truck: 'ट्रक', tractor: 'ट्रैक्टर',
  },
  or: {
    cow: 'ଗାଈ', buffalo: 'ମଇଁଷି', dog: 'କୁକୁର', goat: 'ଛେଳି', sheep: 'ମେଣ୍ଢା', pig: 'ଘୁଷୁରି',
    horse_donkey: 'ଘୋଡ଼ା', deer_nilgai: 'ନୀଳଗାଈ', elephant: 'ହାତୀ', camel: 'ଓଟ',
    person: 'ଲୋକ', two_wheeler: 'ବାଇକ', auto_rickshaw: 'ଅଟୋ', car: 'ଗାଡ଼ି',
    bus_truck: 'ଟ୍ରକ', tractor: 'ଟ୍ରାକ୍ଟର',
  },
};

export interface MessagePart {
  clipId: string;
  text: string;
}

/**
 * Build "Aage 60 meter par gaay hai, speed kam karo" style messages.
 * Kept short on purpose: speaking time also eats distance (brief §8).
 */
export function buildHazardMessage(cls: ProjectClass, distanceM: number | null, lang: Language): MessagePart[] {
  const obj: MessagePart = { clipId: `obj.${cls}`, text: OBJECT_WORDS[lang][cls] ?? cls };
  const bucket = distanceM === null ? null : distanceBucket(distanceM);
  switch (lang) {
    case 'en':
      return [
        { ...obj, text: obj.text[0]!.toUpperCase() + obj.text.slice(1) },
        { clipId: 'pre.ahead', text: bucket === null ? 'right ahead.' : 'ahead,' },
        ...(bucket === null ? [] : [{ clipId: `dist.${bucket}`, text: `${bucket} metres.` }]),
        { clipId: 'act.slow_down', text: 'Slow down.' },
      ];
    case 'hi':
      return [
        { clipId: 'pre.ahead', text: bucket === null ? 'ठीक आगे' : 'आगे' },
        ...(bucket === null ? [] : [{ clipId: `dist.${bucket}`, text: `${bucket} मीटर पर` }]),
        obj,
        { clipId: 'act.slow_down', text: 'है, स्पीड कम करो।' },
      ];
    case 'or':
      return [
        { clipId: 'pre.ahead', text: bucket === null ? 'ଠିକ୍ ଆଗରେ' : 'ଆଗରେ' },
        ...(bucket === null ? [] : [{ clipId: `dist.${bucket}`, text: `${bucket} ମିଟରରେ` }]),
        obj,
        { clipId: 'act.slow_down', text: 'ଅଛି, ବେଗ କମାନ୍ତୁ।' },
      ];
  }
}

export function messageText(parts: readonly MessagePart[]): string {
  return parts.map((p) => p.text).join(' ');
}

/** Every clip id the recording studio needs, per language (for the clip checklist). */
export function allClipIds(): string[] {
  const ids = new Set<string>(['pre.ahead', 'act.slow_down']);
  for (const b of DISTANCE_BUCKETS_M) ids.add(`dist.${b}`);
  for (const cls of Object.keys(OBJECT_WORDS.en)) ids.add(`obj.${cls}`);
  return [...ids].sort();
}
