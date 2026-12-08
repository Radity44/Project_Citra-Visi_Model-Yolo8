import React from 'react';
import { Menu } from 'lucide-react';
import { HealthResponse, PageKey } from '../types';

const PAGE_TITLES: Record<PageKey, string> = {
  dashboard: 'Dashboard',
  detection: 'Disease Detection',
  comparison: 'Model Comparison',
  evaluation: 'Model Evaluation',
  training: 'Training & Experiments',
  edge: 'Edge Device Testing',
  history: 'Detection History',
  settings: 'Settings',
};

interface HeaderProps {
  activePage: PageKey;
  health: HealthResponse | null;
  onMenuOpen: () => void;
}

export const Header: React.FC<HeaderProps> = ({ activePage, health, onMenuOpen }) => {
  const backendOnline = health?.status === 'online';
  const modelReady = (health?.models_available ?? 0) > 0;
  const gpuLabel = health?.device?.gpu_name
    ? `${health.device.gpu_name} (${health.device.vram_total_gb ?? '?'} GB)`
    : 'CPU Mode';

  return (
    <header className="bg-white border-b border-[#E6E6E6] px-4 sm:px-6 py-3.5 flex flex-wrap items-center justify-between gap-3">
      <div className="flex items-center gap-3">
        <button
          onClick={onMenuOpen}
          className="lg:hidden p-2 rounded-lg border border-[#E6E6E6] text-[#404E3B] hover:bg-[#F9FAF8]"
          aria-label="Open menu"
        >
          <Menu size={18} />
        </button>
        <h2 className="text-lg font-semibold text-[#404E3B]">{PAGE_TITLES[activePage]}</h2>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span
          className={`px-2.5 py-1 rounded-full font-medium ${
            backendOnline ? 'bg-[#BAC8B1] text-[#404E3B]' : 'bg-[#E6E6E6] text-[#404E3B]'
          }`}
        >
          Backend: {backendOnline ? 'Online' : 'Offline'}
        </span>
        <span
          className={`px-2.5 py-1 rounded-full font-medium ${
            modelReady ? 'bg-[#7B9669] text-white' : 'bg-[#E6E6E6] text-[#6C8480]'
          }`}
        >
          Models: {modelReady ? `${health?.models_available} Ready` : 'Belum tersedia'}
        </span>
        <span className="px-2.5 py-1 rounded-full bg-[#F9FAF8] border border-[#E6E6E6] text-[#6C8480] font-medium">
          {gpuLabel}
        </span>
      </div>
    </header>
  );
};
