import React, { useEffect, useState } from 'react';
import { api } from '../api';

export const SettingsPage: React.FC = () => {
  const [info, setInfo] = useState<any>(null);

  useEffect(() => {
    api.settings().then(setInfo).catch(() => {});
  }, []);

  if (!info) {
    return <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 text-sm text-[#6C8480]">Memuat informasi sistem...</div>;
  }

  const rows = [
    ['Application Version', info.app_version],
    ['Backend Status', info.backend_status],
    ['Dataset Working Path', info.dataset_path],
    ['Model Checkpoints Path', info.model_path],
    ['GPU', info.gpu_name],
    ['CUDA Available', info.cuda_available ? 'Yes' : 'No'],
    ['VRAM Total', info.vram_total_gb ? `${info.vram_total_gb} GB` : '-'],
    ['RAM (Available / Total)', `${info.ram_available_gb ?? '-'} / ${info.ram_total_gb ?? '-'} GB`],
    ['Storage (Free / Total)', `${info.disk_free_gb} / ${info.disk_total_gb} GB`],
  ];

  return (
    <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 max-w-2xl">
      <h3 className="text-sm font-semibold text-[#404E3B] mb-4">Local Environment & Application Settings</h3>
      <div className="divide-y divide-[#E6E6E6] text-sm">
        {rows.map(([k, v]) => (
          <div key={k} className="py-2.5 flex justify-between gap-4">
            <span className="text-[#6C8480]">{k}</span>
            <span className="font-medium text-[#404E3B] text-right">{v}</span>
          </div>
        ))}
      </div>
    </div>
  );
};
