import React from 'react';
import {
  LayoutDashboard,
  ScanSearch,
  GitCompare,
  BarChart3,
  Cpu,
  FlaskConical,
  History,
  Settings,
  Leaf,
  X,
} from 'lucide-react';
import { PageKey } from '../types';

interface SidebarProps {
  active: PageKey;
  onSelect: (key: PageKey) => void;
  open: boolean;
  onClose: () => void;
}

const MENU: { key: PageKey; label: string; icon: React.ReactNode }[] = [
  { key: 'dashboard', label: 'Dashboard', icon: <LayoutDashboard size={18} /> },
  { key: 'detection', label: 'Disease Detection', icon: <ScanSearch size={18} /> },
  { key: 'comparison', label: 'Model Comparison', icon: <GitCompare size={18} /> },
  { key: 'evaluation', label: 'Model Evaluation', icon: <BarChart3 size={18} /> },
  { key: 'training', label: 'Training & Experiments', icon: <FlaskConical size={18} /> },
  { key: 'edge', label: 'Edge Device Testing', icon: <Cpu size={18} /> },
  { key: 'history', label: 'Detection History', icon: <History size={18} /> },
  { key: 'settings', label: 'Settings', icon: <Settings size={18} /> },
];

export const Sidebar: React.FC<SidebarProps> = ({ active, onSelect, open, onClose }) => {
  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/30 lg:hidden"
          onClick={onClose}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-[#404E3B] text-white flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between px-5 py-5 border-b border-[#6C8480]/30">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-[#7B9669] flex items-center justify-center text-white">
              <Leaf size={20} />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight leading-tight">RiceLeaf AI</h1>
              <p className="text-[11px] text-[#BAC8B1]">Smart Rice Leaf Detection</p>
            </div>
          </div>
          <button onClick={onClose} className="lg:hidden text-[#BAC8B1] hover:text-white">
            <X size={20} />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
          {MENU.map((item) => {
            const isActive = active === item.key;
            return (
              <button
                key={item.key}
                onClick={() => {
                  onSelect(item.key);
                  onClose();
                }}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-[#7B9669] text-white'
                    : 'text-[#BAC8B1] hover:bg-[#6C8480]/25 hover:text-white'
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="px-4 py-3 border-t border-[#6C8480]/30 text-[11px] text-[#BAC8B1]">
          Lightweight YOLO + CBAM + KD
        </div>
      </aside>
    </>
  );
};
