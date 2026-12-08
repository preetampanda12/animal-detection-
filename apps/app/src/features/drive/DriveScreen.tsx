import { Text, View } from 'react-native';

/**
 * Native placeholder. The React Native build (M6) will implement this screen
 * with VisionCamera + native inference adapters, reusing packages/core.
 */
export default function DriveScreen(_props: { source: 'camera' | 'video' }) {
  return (
    <View style={{ flex: 1, alignItems: 'center', justifyContent: 'center', backgroundColor: '#000', padding: 24 }}>
      <Text style={{ color: 'white', fontSize: 18, textAlign: 'center' }}>
        The native app comes in milestone M6. For now, open the web version in Chrome.
      </Text>
    </View>
  );
}
