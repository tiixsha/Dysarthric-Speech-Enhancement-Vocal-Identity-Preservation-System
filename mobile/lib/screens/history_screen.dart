import 'package:flutter/material.dart';

import '../services/api_client.dart';

class HistoryScreen extends StatefulWidget {
  final ApiClient api;
  final String userId;

  const HistoryScreen({super.key, required this.api, required this.userId});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  late Future<Map<String, dynamic>> _future;

  @override
  void initState() {
    super.initState();
    _future = widget.api.getHistory(widget.userId);
  }

  void _refresh() {
    setState(() {
      _future = widget.api.getHistory(widget.userId);
    });
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.all(12),
          child: SizedBox(
            width: double.infinity,
            height: 56,
            child: OutlinedButton.icon(
              onPressed: _refresh,
              icon: const Icon(Icons.refresh),
              label: const Text('REFRESH HISTORY', style: TextStyle(fontSize: 16)),
            ),
          ),
        ),
        Expanded(
          child: FutureBuilder<Map<String, dynamic>>(
            future: _future,
            builder: (context, snap) {
              if (snap.connectionState == ConnectionState.waiting) {
                return const Center(child: CircularProgressIndicator());
              }
              if (snap.hasError) {
                return Center(child: Text('Error: ${snap.error}'));
              }
              final sessions =
                  (snap.data?['sessions'] as List<dynamic>?) ?? const [];
              if (sessions.isEmpty) {
                return const Center(child: Text('No sessions logged yet.'));
              }
              return ListView.builder(
                itemCount: sessions.length,
                itemBuilder: (context, i) {
                  final s = sessions[i] as Map<String, dynamic>;
                  final isEmergency = (s['is_emergency'] as int? ?? 0) == 1;
                  return ListTile(
                    leading: Icon(
                      isEmergency ? Icons.warning_amber : Icons.record_voice_over,
                      color: isEmergency ? Colors.red : Colors.teal,
                    ),
                    title: Text(
                      'Intent: ${s['predicted_intent']} '
                      '(${((s['confidence'] as num) * 100).toStringAsFixed(0)}%)',
                    ),
                    subtitle: Text(
                      'Latency: ${(s['latency_ms'] as num).toStringAsFixed(1)} ms • '
                      '${s['created_at']}',
                    ),
                  );
                },
              );
            },
          ),
        ),
      ],
    );
  }
}
