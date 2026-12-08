import React, { useEffect, useState } from 'react';
import { api } from '../api';

export const EdgeTestingPage: React.FC = () => {
  const [items, setItems] = useState<any[]>([]);

  useEffect(() => {
    api.edgeTesting().then((d: any) => setItems(d.edge_results || [])).catch(() => {});
  }, []);

  return (
    <div className="space-y-6">
      <div className="bg-white border border-[#E6E6E6] rounded-xl p-4 text-xs text-[#404E3B]">
        <strong>Catatan Metodologis:</strong> Pengukuran di halaman ini dijalankan pada <strong>Laptop (RTX 3050 GPU / CPU ONNXRuntime)</strong> sebagai simulasi awal inferensi ringan, bukan pengujian pada perangkat edge fisik eksternal (seperti Jetson Nano atau Raspberry Pi).
      </div>

      <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 overflow-x-auto">
        <h3 className="text-sm font-semibold text-[#404E3B] mb-4">ONNX Export & Edge Simulation Benchmark</h3>
        <table className="w-full text-xs text-left border border-[#E6E6E6] min-w-[680px]">
          <thead className="bg-[#F9FAF8] text-[#404E3B]">
            <tr>
              <th className="p-2.5 border-b border-[#E6E6E6]">Model</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">ONNX Export Status</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Environment</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">ONNX Size (MB)</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">Latency (ms/img)</th>
              <th className="p-2.5 border-b border-[#E6E6E6]">FPS</th>
            </tr>
          </thead>
          <tbody>
            {items.map((it) => {
              const b = it.data?.benchmark;
              return (
                <tr key={it.experiment} className="border-b border-[#E6E6E6]">
                  <td className="p-2.5 font-medium text-[#404E3B]">{it.label}</td>
                  <td className="p-2.5">
                    <span className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${it.onnx_exported ? 'bg-[#BAC8B1] text-[#404E3B]' : 'bg-[#E6E6E6] text-[#6C8480]'}`}>
                      {it.onnx_exported ? 'Exported' : 'Not exported'}
                    </span>
                  </td>
                  <td className="p-2.5 text-[#6C8480]">{b ? b.benchmark_environment : 'Belum diuji'}</td>
                  <td className="p-2.5">{b ? b.onnx_size_mb : '-'}</td>
                  <td className="p-2.5">{b ? b.latency_ms_per_img : '-'}</td>
                  <td className="p-2.5">{b ? b.fps : '-'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
