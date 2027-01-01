import 'dart:convert';
import 'dart:io';
import 'package:audioplayers/audioplayers.dart';
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';

import '../services/api_client.dart';

class TalkScreen extends StatefulWidget {
  final ApiClient api;
  final String userId;

  const TalkScreen({super.key, required this.api, required this.userId});

  @override
  State<TalkScreen> createState() => _TalkScreenState();
}

class _TalkScreenState extends State<TalkScreen> {
  final AudioRecorder _recorder = AudioRecorder();
  final AudioPlayer _player = AudioPlayer();

  bool _recording = false;
  bool _processing = false;
  String _status = 'Tap Speak and say your message clearly.';
  String? _emergencyBanner;
  double? _lastLatencyMs;

  @override
  void dispose() {
    _recorder.dispose();
    _player.dispose();
    super.dispose();
  }

  Future<void> _toggleRecord() async {
    if (_processing) return;

    if (!_recording) {
      final hasPerm = await _recorder.hasPermission();
      if (!hasPerm) {
        setState(() => _status = 'Microphone permission is required.');
        return;
      }
      final dir = await getTemporaryDirectory();
      final path = '${dir.path}/utterance.wav';
      await _recorder.start(
        const RecordConfig(
          encoder: AudioEncoder.wav,
          sampleRate: 16000,
          numChannels: 1,
        ),
        path: path,
      );
      setState(() {
        _recording = true;
        _emergencyBanner = null;
        _status = 'Listening... Tap again to enhance & speak.';
      });
    } else {
      final recordedPath = await _recorder.stop();
      setState(() {
        _recording = false;
        _processing = true;
        _status = 'Enhancing speech...';
      });
      if (recordedPath == null) {
        setState(() {
          _processing = false;
          _status = 'No audio captured.';
        });
        return;
      }

      try {
        final res = await widget.api.enhanceFile(
          userId: widget.userId,
          wavFile: File(recordedPath),
        );
        final outDir = await getTemporaryDirectory();
        final outFile = File('${outDir.path}/enhanced.wav');
        await outFile.writeAsBytes(base64Decode(res.enhancedAudioB64));
        await _player.play(DeviceFileSource(outFile.path));

        setState(() {
          _lastLatencyMs = (res.timingsMs['total'] as num?)?.toDouble();
          _status = 'Enhanced speech played (${res.predictedIntent}).';
          _emergencyBanner = res.isEmergency
              ? 'EMERGENCY DETECTED: ${res.predictedIntent} '
                  '(${(res.confidence * 100).toStringAsFixed(0)}%) — Caregivers notified'
              : null;
        });
      } catch (e) {
        setState(() => _status = 'Error: $e');
      } finally {
        setState(() => _processing = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (_emergencyBanner != null)
            Container(
              padding: const EdgeInsets.all(16),
              margin: const EdgeInsets.only(bottom: 16),
              decoration: BoxDecoration(
                color: Colors.red.shade700,
                borderRadius: BorderRadius.circular(14),
              ),
              child: Text(
                _emergencyBanner!,
                style: const TextStyle(
                  color: Colors.white,
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(_status, style: const TextStyle(fontSize: 18)),
                  if (_lastLatencyMs != null) ...[
                    const SizedBox(height: 8),
                    Text(
                      'Pipeline latency: ${_lastLatencyMs!.toStringAsFixed(1)} ms',
                      style: TextStyle(color: Colors.grey.shade700),
                    ),
                  ],
                ],
              ),
            ),
          ),
          const Spacer(),
          // Large accessible touch target for motor-impaired users
          SizedBox(
            height: 140,
            child: ElevatedButton.icon(
              onPressed: _processing ? null : _toggleRecord,
              style: ElevatedButton.styleFrom(
                backgroundColor:
                    _recording ? Colors.red.shade600 : Theme.of(context).colorScheme.primary,
                foregroundColor: Colors.white,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(24),
                ),
              ),
              icon: Icon(_recording ? Icons.stop : Icons.mic, size: 44),
              label: Text(
                _recording ? 'STOP & ENHANCE' : 'TAP TO SPEAK',
                style: const TextStyle(fontSize: 24, fontWeight: FontWeight.bold),
              ),
            ),
          ),
          const SizedBox(height: 24),
        ],
      ),
    );
  }
}
