import 'dart:io';
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';

import '../services/api_client.dart';

class EnrollScreen extends StatefulWidget {
  final ApiClient api;
  final String userId;

  const EnrollScreen({super.key, required this.api, required this.userId});

  @override
  State<EnrollScreen> createState() => _EnrollScreenState();
}

class _EnrollScreenState extends State<EnrollScreen> {
  static const List<String> _prompts = [
    'Please call my family if I need help.',
    'The quick brown fox jumps over the lazy dog.',
    'I would like a glass of water please.',
    'Today is a bright and sunny morning.',
    'Help me reach the nearest hospital.',
  ];

  final AudioRecorder _recorder = AudioRecorder();
  final List<File> _clips = [];
  bool _recording = false;
  bool _submitting = false;
  String _status = 'Record 5 short phrases to save your vocal identity.';

  @override
  void dispose() {
    _recorder.dispose();
    super.dispose();
  }

  Future<void> _recordNext() async {
    if (_submitting || _clips.length >= _prompts.length) return;
    if (!_recording) {
      if (!await _recorder.hasPermission()) {
        setState(() => _status = 'Microphone permission denied.');
        return;
      }
      final dir = await getTemporaryDirectory();
      final path = '${dir.path}/enroll_${_clips.length}.wav';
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
        _status = 'Recording phrase ${_clips.length + 1} of ${_prompts.length}...';
      });
    } else {
      final path = await _recorder.stop();
      setState(() {
        _recording = false;
        if (path != null) {
          _clips.add(File(path));
        }
        _status = 'Captured ${_clips.length}/${_prompts.length} phrases.';
      });
    }
  }

  Future<void> _submitEnrollment() async {
    if (_clips.isEmpty) return;
    setState(() {
      _submitting = true;
      _status = 'Extracting 192-dim vocal fingerprint...';
    });
    try {
      final res = await widget.api.enrollSpeaker(
        userId: widget.userId,
        name: widget.userId,
        wavFiles: _clips,
      );
      setState(() {
        _status =
            'Enrolled ${res['num_utterances']} phrases (embedding dim=${res['embedding_dim']}).';
      });
    } catch (e) {
      setState(() => _status = 'Enrollment error: $e');
    } finally {
      setState(() => _submitting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final idx = _clips.length.clamp(0, _prompts.length - 1);
    return Padding(
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(_status, style: const TextStyle(fontSize: 16)),
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(20),
              child: Text(
                _clips.length < _prompts.length
                    ? 'Phrase ${_clips.length + 1}/${_prompts.length}:\n"${_prompts[idx]}"'
                    : 'All ${_prompts.length} phrases recorded! Tap Submit below.',
                style: const TextStyle(fontSize: 20, fontWeight: FontWeight.w500),
              ),
            ),
          ),
          const Spacer(),
          if (_clips.length < _prompts.length)
            SizedBox(
              height: 88,
              child: ElevatedButton.icon(
                onPressed: _recordNext,
                icon: Icon(_recording ? Icons.stop : Icons.mic, size: 32),
                label: Text(
                  _recording ? 'STOP PHRASE' : 'RECORD PHRASE ${_clips.length + 1}',
                  style: const TextStyle(fontSize: 20),
                ),
              ),
            ),
          const SizedBox(height: 12),
          SizedBox(
            height: 72,
            child: FilledButton(
              onPressed: _clips.isNotEmpty && !_submitting ? _submitEnrollment : null,
              child: const Text('SUBMIT ENROLLMENT', style: TextStyle(fontSize: 18)),
            ),
          ),
        ],
      ),
    );
  }
}
