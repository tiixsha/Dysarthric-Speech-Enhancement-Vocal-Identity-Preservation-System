import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;
import 'package:web_socket_channel/web_socket_channel.dart';

class EnhanceResponse {
  final String enhancedAudioB64;
  final int sampleRate;
  final String predictedIntent;
  final double confidence;
  final bool isEmergency;
  final Map<String, dynamic> timingsMs;
  final List<dynamic> alerts;

  EnhanceResponse({
    required this.enhancedAudioB64,
    required this.sampleRate,
    required this.predictedIntent,
    required this.confidence,
    required this.isEmergency,
    required this.timingsMs,
    required this.alerts,
  });

  factory EnhanceResponse.fromJson(Map<String, dynamic> json) {
    final intent = json['intent'] as Map<String, dynamic>;
    return EnhanceResponse(
      enhancedAudioB64: json['enhanced_audio_b64'] as String,
      sampleRate: json['sample_rate'] as int,
      predictedIntent: intent['predicted_class'] as String,
      confidence: (intent['confidence'] as num).toDouble(),
      isEmergency: intent['is_emergency'] as bool,
      timingsMs: json['timings_ms'] as Map<String, dynamic>,
      alerts: (json['alerts'] as List<dynamic>?) ?? const [],
    );
  }
}

class ApiClient {
  final String baseUrl;

  ApiClient({required this.baseUrl});

  Uri _uri(String path, [Map<String, String>? query]) {
    final base = Uri.parse(baseUrl);
    return base.replace(path: '${base.path}$path', queryParameters: query);
  }

  Future<bool> checkHealth() async {
    final resp = await http.get(_uri('/health')).timeout(const Duration(seconds: 5));
    return resp.statusCode == 200;
  }

  Future<Map<String, dynamic>> enrollSpeaker({
    required String userId,
    required String name,
    required List<File> wavFiles,
  }) async {
    final encoded = <String>[];
    for (final f in wavFiles) {
      final bytes = await f.readAsBytes();
      encoded.add(base64Encode(bytes));
    }
    final resp = await http.post(
      _uri('/enroll'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'user_id': userId,
        'name': name,
        'audio_b64_list': encoded,
      }),
    );
    if (resp.statusCode != 200) {
      throw Exception('Enrollment failed (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  Future<EnhanceResponse> enhanceFile({
    required String userId,
    required File wavFile,
  }) async {
    final b64 = base64Encode(await wavFile.readAsBytes());
    final resp = await http.post(
      _uri('/enhance'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'user_id': userId, 'audio_b64': b64}),
    );
    if (resp.statusCode != 200) {
      throw Exception('Enhancement failed (${resp.statusCode}): ${resp.body}');
    }
    return EnhanceResponse.fromJson(
      jsonDecode(resp.body) as Map<String, dynamic>,
    );
  }

  Future<void> addCaregiver({
    required String userId,
    required String name,
    String? phone,
    String? fcmToken,
  }) async {
    final resp = await http.post(
      _uri('/caregivers'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({
        'user_id': userId,
        'name': name,
        'phone': phone,
        'fcm_token': fcmToken,
      }),
    );
    if (resp.statusCode != 200) {
      throw Exception('Failed to add caregiver (${resp.statusCode})');
    }
  }

  Future<Map<String, dynamic>> getHistory(String userId) async {
    final resp = await http.get(_uri('/history', {'user_id': userId}));
    if (resp.statusCode != 200) {
      throw Exception('Failed to load history (${resp.statusCode})');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  Future<List<dynamic>> sendTestAlert(String userId) async {
    final resp = await http.post(
      _uri('/alerts/test'),
      headers: {'Content-Type': 'application/json'},
      body: jsonEncode({'user_id': userId}),
    );
    if (resp.statusCode != 200) {
      throw Exception('Test alert failed (${resp.statusCode})');
    }
    final data = jsonDecode(resp.body) as Map<String, dynamic>;
    return (data['alerts'] as List<dynamic>?) ?? const [];
  }

  WebSocketChannel connectStream(String userId) {
    final httpUri = Uri.parse(baseUrl);
    final wsScheme = httpUri.scheme == 'https' ? 'wss' : 'ws';
    final wsUri = httpUri.replace(
      scheme: wsScheme,
      path: '/stream',
      queryParameters: {'user_id': userId},
    );
    return WebSocketChannel.connect(wsUri);
  }
}
