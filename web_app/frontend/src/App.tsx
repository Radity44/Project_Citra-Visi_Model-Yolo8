import React, { useEffect, useState } from 'react';
import { api } from './api';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';
import { ComparisonPage } from './pages/ComparisonPage';
import { DashboardPage } from './pages/DashboardPage';
import { DetectionPage } from './pages/DetectionPage';
import { EdgeTestingPage } from './pages/EdgeTestingPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { HistoryPage } from './pages/HistoryPage';
import { SettingsPage } from './pages/SettingsPage';
import { TrainingPage } from './pages/TrainingPage';
import { HealthResponse, PageKey } from './types';

export default function App() {
  const [page, setPage] = useState<PageKey>('dashboard');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    const loadHealth = () => {
      api.health().then((d: any) => setHealth(d)).catch(() => setHealth(null));
    };
    loadHealth();
    const id = setInterval(loadHealth, 15000);
    return () => clearInterval(id);
  }, []);

  const renderPage = () => {
    switch (page) {
      case 'dashboard':
        return <DashboardPage />;
      case 'detection':
        return <DetectionPage />;
      case 'comparison':
        return <ComparisonPage />;
      case 'evaluation':
        return <EvaluationPage />;
      case 'training':
        return <TrainingPage />;
      case 'edge':
        return <EdgeTestingPage />;
      case 'history':
        return <HistoryPage />;
      case 'settings':
        return <SettingsPage />;
    }
  };

  return (
    <div className="min-h-screen flex bg-[#F9FAF8] text-[#404E3B]">
      <Sidebar
        active={page}
        onSelect={setPage}
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />
      <div className="flex-1 flex flex-col min-w-0">
        <Header
          activePage={page}
          health={health}
          onMenuOpen={() => setSidebarOpen(true)}
        />
        <main className="flex-1 p-4 sm:p-6 max-w-7xl w-full mx-auto">
          {renderPage()}
        </main>
      </div>
    </div>
  );
}
