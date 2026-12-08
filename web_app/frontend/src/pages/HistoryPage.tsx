import React, { useEffect, useState } from 'react';
import { api } from '../api';
import { InferenceResult } from '../types';

export const HistoryPage: React.FC = () => {
  const [items, setItems] = useState<InferenceResult[]>([]);
  const [search, setSearch] = useState('');
  const [classFilter, setClassFilter] = useState('All');

  const load = () => {
    api.history(search, classFilter).then((d: any) => setItems(d.history || [])).catch(() => {});
  };

  useEffect(() => {
    load();
  }, [search, classFilter]);

  return (
    <div className="space-y-6">
      <div className="bg-white border border-[#E6E6E6] rounded-xl p-4 flex flex-wrap gap-3 items-center justify-between">
        <input
          type="text"
          placeholder="Cari model atau kelas penyakit..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="border border-[#E6E6E6] rounded-lg px-3 py-2 text-sm w-full sm:w-72 bg-white text-[#404E3B]"
        />
        <select
          value={classFilter}
          onChange={(e) => setClassFilter(e.target.value)}
          className="border border-[#E6E6E6] rounded-lg px-3 py-2 text-sm bg-white text-[#404E3B]"
        >
          <option value="All">Semua Kelas</option>
          <option value="BacterialLeafBlight">BacterialLeafBlight</option>
          <option value="BrownSpot">BrownSpot</option>
          <option value="RiceBlast">RiceBlast</option>
          <option value="HealthyRiceLeaf">HealthyRiceLeaf</option>
        </select>
      </div>

      {items.length === 0 ? (
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-6 text-center text-sm text-[#6C8480]">
          Belum ada riwayat deteksi yang tersimpan di database lokal SQLite.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {items.map((it) => (
            <div key={it.id} className="bg-white border border-[#E6E6E6] rounded-xl p-4 space-y-3">
              <div className="flex justify-between items-start text-xs">
                <div>
                  <p className="font-semibold text-[#404E3B]">{it.predicted_classes.join(', ') || 'No detection'}</p>
                  <p className="text-[#6C8480]">{it.model_name} • {it.timestamp}</p>
                </div>
                <span className="px-2 py-0.5 rounded bg-[#BAC8B1] text-[#404E3B] font-medium">{it.inference_time_ms} ms</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <img src={it.input_image_url} alt="Input" className="h-36 w-full object-cover rounded border border-[#E6E6E6]" />
                <img src={it.output_image_url} alt="Output" className="h-36 w-full object-cover rounded border border-[#E6E6E6]" />
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
