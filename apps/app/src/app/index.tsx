import { type Language } from '@road-hazard/core';
import { Link } from 'expo-router';
import { useEffect, useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Switch, Text, TextInput, View } from 'react-native';

import { DEFAULT_SETTINGS, loadSettings, saveSettings, type Settings } from '@/lib/settings';

const LANGS: { id: Language; label: string }[] = [
  { id: 'hi', label: 'हिन्दी' },
  { id: 'or', label: 'ଓଡ଼ିଆ' },
  { id: 'en', label: 'English' },
];

export default function Home() {
  const [s, setS] = useState<Settings>(DEFAULT_SETTINGS);
  useEffect(() => setS(loadSettings()), []);
  const update = (patch: Partial<Settings>) => {
    const next = { ...s, ...patch };
    setS(next);
    saveSettings(next);
  };

  return (
    <ScrollView contentContainerStyle={styles.page}>
      <Text style={styles.title}>Road Hazard Alert</Text>
      <Text style={styles.subtitle}>Phase 1 · M1 baseline demo</Text>

      <View style={styles.warning}>
        <Text style={styles.warningText}>
          Assistive warning system only. It never controls the vehicle and can miss hazards. Always drive carefully.
        </Text>
      </View>

      <Link href={{ pathname: '/drive', params: { source: 'camera' } }} asChild>
        <Pressable style={StyleSheet.flatten([styles.button, styles.primary])}>
          <Text style={styles.buttonText}>Start drive (camera)</Text>
        </Pressable>
      </Link>
      <Link href={{ pathname: '/drive', params: { source: 'video' } }} asChild>
        <Pressable style={styles.button}>
          <Text style={[styles.buttonText, { color: 'white' }]}>Demo with a dashcam video</Text>
        </Pressable>
      </Link>

      <Text style={styles.section}>Voice language</Text>
      <View style={styles.row}>
        {LANGS.map((l) => (
          <Pressable key={l.id} onPress={() => update({ language: l.id })} style={[styles.chip, s.language === l.id && styles.chipOn]}>
            <Text style={[styles.chipText, s.language === l.id && { color: '#000' }]}>{l.label}</Text>
          </Pressable>
        ))}
      </View>

      <Text style={styles.section}>Rough calibration (full calibration screen comes in M4)</Text>
      <NumberField label="Camera horizontal field of view (°)" value={s.horizontalFovDeg} onChange={(v) => update({ horizontalFovDeg: v })} />
      <NumberField label="Phone height above road (m)" value={s.mountHeightM} onChange={(v) => update({ mountHeightM: v })} />
      <NumberField label="Horizon line (0 = top, 1 = bottom of image)" value={s.horizonY} onChange={(v) => update({ horizonY: v })} />
      <NumberField
        label="Dashboard line: where your dashboard starts in the image (0 = top, 1 = no dashboard visible)"
        value={s.dashboardY}
        onChange={(v) => update({ dashboardY: Math.min(1, v) })}
      />
      <View style={[styles.row, { justifyContent: 'space-between', marginTop: 8 }]}>
        <Text style={styles.label}>Wet road (longer braking distance)</Text>
        <Switch value={s.wetRoad} onValueChange={(v) => update({ wetRoad: v })} />
      </View>
    </ScrollView>
  );
}

function NumberField({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  return (
    <View style={[styles.row, { justifyContent: 'space-between', marginTop: 8 }]}>
      <Text style={styles.label}>{label}</Text>
      <TextInput
        style={styles.input}
        value={text}
        inputMode="decimal"
        onChangeText={setText}
        onBlur={() => {
          const v = Number(text);
          if (Number.isFinite(v) && v > 0) onChange(v);
          else setText(String(value));
        }}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  page: { padding: 24, gap: 12, maxWidth: 640, width: '100%', alignSelf: 'center' },
  title: { color: 'white', fontSize: 32, fontWeight: '800' },
  subtitle: { color: '#94a3b8', fontSize: 15, marginBottom: 8 },
  warning: { backgroundColor: '#422006', borderRadius: 12, padding: 12 },
  warningText: { color: '#fde68a', fontSize: 14, lineHeight: 20 },
  button: { borderRadius: 14, paddingVertical: 18, alignItems: 'center', borderWidth: 1, borderColor: '#334155' },
  primary: { backgroundColor: '#22c55e', borderColor: '#22c55e' },
  buttonText: { fontSize: 20, fontWeight: '800', color: '#000' },
  section: { color: '#cbd5e1', fontSize: 15, fontWeight: '700', marginTop: 16 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  chip: { paddingHorizontal: 16, paddingVertical: 10, borderRadius: 999, borderWidth: 1, borderColor: '#475569' },
  chipOn: { backgroundColor: '#7dd3fc', borderColor: '#7dd3fc' },
  chipText: { color: 'white', fontSize: 16 },
  label: { color: '#e2e8f0', fontSize: 14, flexShrink: 1 },
  input: { color: 'white', borderWidth: 1, borderColor: '#475569', borderRadius: 8, paddingHorizontal: 10, paddingVertical: 6, width: 90 },
});
