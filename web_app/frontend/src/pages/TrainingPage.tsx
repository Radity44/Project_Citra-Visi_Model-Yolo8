import React, { useEffect, useState } from 'react';
import { Play, Square, FileText } from 'lucide-react';
import { api } from '../api';
import { DeviceSnapshot, ExperimentItem } from '../types';

export const TrainingPage: React.FC = () => {
  const [experiments, setExperiments] = useState<ExperimentItem[]>([]);
  const [resource, setResource] = useState<DeviceSnapshot | null>(null);
  const [confirmTarget, setConfirmTarget] = useState<ExperimentItem | null>(null);
  const [logs, setLogs] = useState<string>('');
  const [logTarget, setLogTarget] = useState<string>('exp_a_baseline');
  const [msg, setMsg] = useState<string | null>(null);

  const loadData = () => {
    api.experiments().then((d: any) => {
      setExperiments(d.experiments || []);
      setResource(d.resource || null);
    }).catch(() => {});
  };

  useEffect(() => {
    loadData();
    const id = setInterval(loadData, 8000);
    return () => clearInterval(id);
  }, []);

  const viewLogs = async (name: string) => {
    setLogTarget(name);
    const res: any = await api.experimentLogs(name);
    setLogs(res.logs || '');
  };

  const handleStartConfirmed = async () => {
    if (!confirmTarget) return;
    try {
      await api.startExperiment(confirmTarget.name, true);
      setMsg(`Eksperimen ${confirmTarget.label} dimulai di background.`);
      setConfirmTarget(null);
      loadData();
    } catch (err: any) {
      setMsg(err.message);
      setConfirmTarget(null);
    }
  };

  const handleStop = async (name: string) => {
    await api.stopExperiment(name);
    setMsg(`Permintaan stop dikirim untuk ${name}.`);
    loadData();
  };

  return (
    <div className="space-y-6">
      {resource && (
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-4 flex flex-wrap gap-6 text-xs">
          <div><span className="text-[#6C8480]">GPU:</span> <strong>{resource.gpu_name || 'N/A'}</strong> ({resource.vram_total_gb ?? '-'} GB)</div>
          <div><span className="text-[#6C8480]">CUDA:</span> <strong>{resource.cuda_available ? 'Available' : 'Not Available'}</strong></div>
          <div><span className="text-[#6C8480]">RAM Available:</span> <strong>{resource.ram_available_gb ?? '-'} / {resource.ram_total_gb ?? '-'} GB</strong></div>
          <div><span className="text-[#6C8480]">Storage Free:</span> <strong>{resource.disk_free_gb} GB</strong></div>
        </div>
      )}

      {msg && (
        <div className="bg-[#BAC8B1]/35 border border-[#7B9669] rounded-xl p-3 text-xs text-[#404E3B]">{msg}</div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {experiments.map((exp) => {
          const pct = exp.epochs > 0 ? Math.min(100, Math.round((exp.progress_epoch / exp.epochs) * 100)) : 0;
          return (
            <div key={exp.name} className="bg-white border border-[#E6E6E6] rounded-xl p-5 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-[#404E3B]">{exp.label}</h3>
                  <p className="text-xs text-[#6C8480]">{exp.architecture}</p>
                </div>
                <span className={`px-2.5 py-1 rounded-full text-[11px] font-medium ${exp.status === 'Completed' ? 'bg-[#BAC8B1] text-[#404E3B]' : exp.status === 'Running' ? 'bg-[#7B9669] text-white' : 'bg-[#E6E6E6] text-[#6C8480]'}`}>
                  {exp.status}
                </span>
              </div>

              <div className="grid grid-cols-4 gap-2 text-xs bg-[#F9FAF8] p-2.5 rounded-lg border border-[#E6E6E6]">
                <div><span className="text-[#6C8480]">Epochs:</span> {exp.epochs}</div>
                <div><span className="text-[#6C8480]">Batch:</span> {exp.batch}</div>
                <div><span className="text-[#6C8480]">ImgSz:</span> {exp.imgsz}</div>
                <div><span className="text-[#6C8480]">LR:</span> {exp.lr0}</div>
              </div>

              <div>
                <div className="flex justify-between text-xs text-[#6C8480] mb-1">
                  <span>Progress: {exp.progress_epoch} / {exp.epochs}</span>
                  <span>{pct}%</span>
                </div>
                <div className="w-full h-2 bg-[#E6E6E6] rounded-full overflow-hidden">
                  <div className="h-full bg-[#7B9669]" style={{ width: `${pct}%` }} />
                </div>
              </div>

              {exp.checkpoint_path && (
                <p className="text-[11px] text-[#6C8480] truncate">Checkpoint: {exp.checkpoint_path}</p>
              )}

              <div className="flex items-center gap-2 pt-1">
                {exp.status !== 'Running' ? (
                  <button
                    onClick={() => setConfirmTarget(exp)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#7B9669] text-white text-xs font-medium hover:bg-[#404E3B]"
                  >
                    <Play size={13} />
                    <span>Start</span>
                  </button>
                ) : (
                  <button
                    onClick={() => handleStop(exp.name)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#404E3B] text-white text-xs font-medium"
                  >
                    <Square size={13} />
                    <span>Stop</span>
                  </button>
                )}
                <button
                  onClick={() => viewLogs(exp.name)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E6E6E6] text-xs font-medium text-[#404E3B] hover:bg-[#F9FAF8]"
                >
                  <FileText size={13} />
                  <span>Logs</span>
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {confirmTarget && (
        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4">
          <div className="bg-white border border-[#E6E6E6] rounded-xl p-6 max-w-md w-full space-y-4">
            <h4 className="text-base font-semibold text-[#404E3B]">Konfirmasi Mulai Training GPU</h4>
            <p className="text-xs text-[#6C8480]">
              Pastikan hanya satu proses GPU berjalan. Konfigurasi untuk <strong>{confirmTarget.label}</strong>:
            </p>
            <ul className="text-xs space-y-1 bg-[#F9FAF8] p-3 rounded-lg border border-[#E6E6E6]">
              <li>Batch Size: {confirmTarget.batch} | ImgSz: {confirmTarget.imgsz} | Epochs: {confirmTarget.epochs}</li>
              <li>GPU: {resource?.gpu_name || 'N/A'} ({resource?.vram_total_gb ?? '-'} GB VRAM)</li>
              <li>Free Storage: {resource?.disk_free_gb ?? '-'} GB</li>
            </ul>
            <div className="flex justify-end gap-2">
              <button onClick={() => setConfirmTarget(null)} className="px-3 py-1.5 rounded-lg border border-[#E6E6E6] text-xs">Batal</button>
              <button onClick={handleStartConfirmed} className="px-3 py-1.5 rounded-lg bg-[#7B9669] text-white text-xs font-medium">Konfirmasi & Mulai</button>
            </div>
          </div>
        </div>
      )}

      <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
        <h4 className="text-sm font-semibold text-[#404E3B] mb-2">Training Logs ({logTarget})</h4>
        <pre className="bg-[#F9FAF8] border border-[#E6E6E6] rounded-lg p-3 text-[11px] text-[#404E3B] overflow-x-auto max-h-64 whitespace-pre-wrap">
          {logs || 'Klik tombol Logs pada salah satu eksperimen untuk melihat log.'}
        </pre>
      </div>
    </div>
  );
};
