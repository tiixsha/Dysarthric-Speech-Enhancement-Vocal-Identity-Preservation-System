import 'package:flutter/material.dart';

import '../services/api_client.dart';

class CaregiversScreen extends StatefulWidget {
  final ApiClient api;
  final String userId;

  const CaregiversScreen({super.key, required this.api, required this.userId});

  @override
  State<CaregiversScreen> createState() => _CaregiversScreenState();
}

class _CaregiversScreenState extends State<CaregiversScreen> {
  final _nameCtrl = TextEditingController();
  final _phoneCtrl = TextEditingController();
  final _fcmCtrl = TextEditingController();
  String _status = '';

  @override
  void dispose() {
    _nameCtrl.dispose();
    _phoneCtrl.dispose();
    _fcmCtrl.dispose();
    super.dispose();
  }

  Future<void> _saveCaregiver() async {
    if (_nameCtrl.text.trim().isEmpty) return;
    try {
      await widget.api.addCaregiver(
        userId: widget.userId,
        name: _nameCtrl.text.trim(),
        phone: _phoneCtrl.text.trim().isEmpty ? null : _phoneCtrl.text.trim(),
        fcmToken: _fcmCtrl.text.trim().isEmpty ? null : _fcmCtrl.text.trim(),
      );
      setState(() => _status = 'Caregiver saved.');
      _nameCtrl.clear();
      _phoneCtrl.clear();
      _fcmCtrl.clear();
    } catch (e) {
      setState(() => _status = 'Error: $e');
    }
  }

  Future<void> _sendTestAlert() async {
    try {
      final alerts = await widget.api.sendTestAlert(widget.userId);
      setState(() => _status = 'Test alert dispatched: $alerts');
    } catch (e) {
      setState(() => _status = 'Error: $e');
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.all(20),
      children: [
        TextField(
          controller: _nameCtrl,
          decoration: const InputDecoration(labelText: 'Caregiver Name'),
        ),
        const SizedBox(height: 12),
        TextField(
          controller: _phoneCtrl,
          decoration: const InputDecoration(labelText: 'Phone (+977...)'),
          keyboardType: TextInputType.phone,
        ),
        const SizedBox(height: 12),
        TextField(
          controller: _fcmCtrl,
          decoration: const InputDecoration(labelText: 'FCM Device Token (optional)'),
        ),
        const SizedBox(height: 20),
        SizedBox(
          height: 64,
          child: FilledButton(
            onPressed: _saveCaregiver,
            child: const Text('ADD CAREGIVER', style: TextStyle(fontSize: 18)),
          ),
        ),
        const SizedBox(height: 12),
        SizedBox(
          height: 64,
          child: OutlinedButton(
            onPressed: _sendTestAlert,
            child: const Text('SEND TEST ALERT', style: TextStyle(fontSize: 18)),
          ),
        ),
        if (_status.isNotEmpty) ...[
          const SizedBox(height: 16),
          Text(_status, style: const TextStyle(fontSize: 16)),
        ],
      ],
    );
  }
}
