import 'package:flutter/material.dart';

import 'screens/caregivers_screen.dart';
import 'screens/enroll_screen.dart';
import 'screens/history_screen.dart';
import 'screens/talk_screen.dart';
import 'services/api_client.dart';

void main() {
  runApp(const DysarthriaApp());
}

class DysarthriaApp extends StatelessWidget {
  const DysarthriaApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Dysarthric Speech Assistant',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal),
        useMaterial3: true,
      ),
      home: const HomeShell(),
    );
  }
}

class HomeShell extends StatefulWidget {
  const HomeShell({super.key});

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  // Default Android emulator localhost alias; override via Settings or --dart-define.
  static const String _defaultApiUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'http://10.0.2.2:8000',
  );
  static const String _defaultUserId = 'demo_user';

  late final ApiClient _api = ApiClient(baseUrl: _defaultApiUrl);
  int _tab = 0;

  @override
  Widget build(BuildContext context) {
    final pages = [
      TalkScreen(api: _api, userId: _defaultUserId),
      EnrollScreen(api: _api, userId: _defaultUserId),
      CaregiversScreen(api: _api, userId: _defaultUserId),
      HistoryScreen(api: _api, userId: _defaultUserId),
    ];

    return Scaffold(
      appBar: AppBar(title: const Text('Speech Enhancement Assistant')),
      body: pages[_tab],
      bottomNavigationBar: NavigationBar(
        selectedIndex: _tab,
        onDestinationSelected: (idx) => setState(() => _tab = idx),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.mic), label: 'Speak'),
          NavigationDestination(icon: Icon(Icons.person_add), label: 'Enroll'),
          NavigationDestination(icon: Icon(Icons.contact_phone), label: 'Caregivers'),
          NavigationDestination(icon: Icon(Icons.history), label: 'History'),
        ],
      ),
    );
  }
}
