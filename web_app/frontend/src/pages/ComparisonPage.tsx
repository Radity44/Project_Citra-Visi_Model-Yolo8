import React, { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts';
import { api } from '../api';
import { ComparisonRow } from '../types';

export const ComparisonPage: React.FC = () => {
  const [rows, setRows] = useState<ComparisonRow[]>([]);

  useEffect(() => {
    api.comparison().then((d: any) => setRows(d.comparison || [])).catch(() => {});
  }, []);

  const evaluated = rows.filter((r) => r.status === 'Evaluated');
  const fmt = (v: number | null, pct = false) =>
    v === null || v === undefined ? 'Not evaluated' : pct ? `${(v * 100).toFixed(2)}%` : String(v);

  return (
    <div className="space-y-6">
      <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-[#404E3B] mb-4">Model Architecture Comparison (Test Split)</h3>
        <table className="w-full text-xs text-left border border-[#E6E6E6] min-w-[760px]">
          <thead className="bg-[#F9FAF8] text-[#404E3B]">
            <tr>
              <th className="p-2.5 border-b border-[#E6E6E6]">Model</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Status</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Precision</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Recall</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">mAP@0.5</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">mAP@0.5:0.95</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Params</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">FLOPs (G)</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Size (MB)</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Latency (ms)</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">FPS</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.experiment} className="border-b border-[#E6E6E6]">
                <td className="p-2.5 font-medium text-[#404E3B]">{r.label}</td>
                <td className="p-2.5">
                  <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${r.status === 'Evaluated' ? 'bg-[#BAC8B1] text-[#404E3B]' : 'bg-[#E6E6E6] text-[#6C8480]'}`}>
                    {r.status}
                  </span>
                </td>
                <td className="p-2.5">{fmt(r.precision, true)}</td>
                <td className="p-2.5">{fmt(r.recall, true)}</td>
                <td className="p-2.5">{fmt(r.mAP50, true)}</td>
                <td className="p-2.5">{fmt(r.mAP50_95, true)}</td>
                <td className="p-2.5">{r.parameters ? r.parameters.toLocaleString() : 'Not evaluated'}</td>
                <td className="p-2.5">{fmt(r.gflops)}</td>
                <td className="p-2.5">{fmt(r.model_size_mb)}</td>
                <td className="p-2.5">{fmt(r.latency_ms)}</td>
                <td className="p-2.5">{fmt(r.fps)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
        <h3 className="text-sm font-semibold text-[#404E3B] mb-4">Performance Chart (Precision, Recall, mAP@0.5)</h3>
        {evaluated.length > 0 ? (
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={evaluated}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E6E6E6" />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#404E3B' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#6C8480' }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="precision" name="Precision" fill="#6C8480" />
                <Bar dataKey="recall" name="Recall" fill="#BAC8B1" />
                <Bar dataKey="mAP50" name="mAP@0.5" fill="#7B9669" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="h-48 flex items-center justify-center bg-[#F9FAF8] rounded-lg border border-[#E6E6E6]">
            <p className="text-sm text-[#6C8480]">Belum ada model yang dievaluasi pada test split.</p>
          </div>
        )}
      </div>
    </div>
  );
};
