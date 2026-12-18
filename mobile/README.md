# Flutter Mobile Client (`mobile/`)

Accessible Flutter 3.22 (Dart 3.4+) Android client for the **Dysarthric Speech Enhancement and Vocal Identity Preservation System**.

## Screens
- **Speak** (`lib/screens/talk_screen.dart`): Large touch-target microphone button (`16 kHz` WAV capture), enhanced audio playback, latency readout, and emergency alert banner.
- **Enroll** (`lib/screens/enroll_screen.dart`): 5-phrase voice enrollment calling `POST /enroll` to compute & cache the speaker's 192-dim ECAPA-TDNN embedding.
- **Caregivers** (`lib/screens/caregivers_screen.dart`): Register caregiver phone / FCM token (`POST /caregivers`) and dispatch test alerts (`POST /alerts/test`).
- **History** (`lib/screens/history_screen.dart`): View session and emergency alert logs (`GET /history`).

## Running on Android
1. Install Flutter SDK `>=3.22` and run `flutter create .` inside `mobile/` if Android platform folders (`android/`) have not been generated yet.
2. Start the backend server:
   ```powershell
   docker compose up --build
   # or locally:
   $env:DYSARTHRIA_LOAD_MODELS = "1"
   .\.venv\Scripts\uvicorn.exe backend.app:app --host 0.0.0.0 --port 8000
   ```
3. Launch on an Android emulator (`10.0.2.2:8000` default) or physical device (pass your LAN IP):
   ```powershell
   cd mobile
   flutter pub get
   flutter run --dart-define=API_BASE_URL=http://<YOUR_LAN_IP>:8000
   ```
