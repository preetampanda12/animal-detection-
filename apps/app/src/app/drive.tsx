import { useLocalSearchParams } from 'expo-router';

import DriveScreen from '@/features/drive/DriveScreen';

export default function Drive() {
  const { source } = useLocalSearchParams<{ source?: string }>();
  return <DriveScreen source={source === 'video' ? 'video' : 'camera'} />;
}
