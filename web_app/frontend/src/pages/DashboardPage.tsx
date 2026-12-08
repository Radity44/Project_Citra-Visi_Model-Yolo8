import React, { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts';
import { api } from '../api';
import { ComparisonRow, DatasetInfo, ExperimentItem, InferenceResult } from '../types';

export const DashboardPage: React.FC = () => {
  const [dataset, setDataset] = useState<DatasetInfo | null>(null);
  const [experiments, setExperiments] = useState<ExperimentItem[]>([]);
  const [comparison, setComparison] = useState<ComparisonRow[]>([]);
  const [history, setHistory] = useState<InferenceResult[]>([]);

  useEffect(() => {
    api.dataset().then((d: any) => setDataset(d)).catch(() => {});
    api.experiments().then((d: any) => setExperiments(d.experiments || [])).catch(() => {});
    api.comparison().then((d: any) => setComparison(d.comparison || [])).catch(() => {});
    api.history().then((d: any) => setHistory(d.history || [])).catch(() => {});
  }, []);

  const evaluated = comparison.filter((c) => c.status === 'Evaluated' && c.mAP50 !== null);
  const bestModel = evaluated.length
    ? evaluated.reduce((a, b) => ((a.mAP50 ?? 0) >= (b.mAP50 ?? 0) ? a : b))
    : null;
  const completedExps = experiments.filter((e) => e.status === 'Completed');
  const latestExp = completedExps.length ? completedExps[completedExps.length - 1] : null;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard label="Total Images in Dataset" value={dataset ? dataset.total_images.toLocaleString() : 'Belum tersedia'} sub="Cleaned 4-Class Working Copy" />
        <StatCard label="Total Disease Classes" value={dataset ? String(dataset.total_classes) : 'Belum tersedia'} sub="BacterialLeafBlight, BrownSpot, RiceBlast, Healthy" />
        <StatCard label="Total Experiments" value={String(experiments.length)} sub={`${completedExps.length} Completed`} />
        <StatCard label="Best Available Model" value={bestModel ? bestModel.label : 'Belum tersedia'} sub={bestModel ? `mAP@0.5: ${(bestModel.mAP50! * 100).toFixed(2)}%` : 'Belum ada model dievaluasi'} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#404E3B] mb-4">Dataset Class Distribution</h3>
          {dataset && dataset.classes.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dataset.classes}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E6E6E6" />
                  <XAxis dataKey="class_name" tick={{ fontSize: 11, fill: '#404E3B' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#6C8480' }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="total_images" name="Images" fill="#7B9669" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="total_objects" name="BBox Objects" fill="#6C8480" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-sm text-[#6C8480]">Belum ada data distribusi dataset.</p>
          )}
        </div>

        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#404E3B] mb-4">Model Performance Comparison (mAP@0.5)</h3>
          {evaluated.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={evaluated}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E6E6E6" />
                  <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#404E3B' }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#6C8480' }} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="mAP50" name="mAP@0.5" fill="#7B9669" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="mAP50_95" name="mAP@0.5:0.95" fill="#404E3B" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex items-center justify-center bg-[#F9FAF8] rounded-lg border border-[#E6E6E6]">
              <p className="text-sm text-[#6C8480]">Belum ada data evaluasi model.</p>
            </div>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#404E3B] mb-3">Latest Experiment & Summary</h3>
          {latestExp ? (
            <div className="space-y-2 text-sm">
              <p><span className="text-[#6C8480]">Experiment:</span> <strong className="text-[#404E3B]">{latestExp.label}</strong></p>
              <p><span className="text-[#6C8480]">Architecture:</span> {latestExp.architecture}</p>
              <p><span className="text-[#6C8480]">Progress:</span> {latestExp.progress_epoch} / {latestExp.epochs} epochs</p>
              {latestExp.latest_metrics && (
                <p><span className="text-[#6C8480]">Latest Val mAP@0.5:</span> {((latestExp.latest_metrics.mAP50 ?? 0) * 100).toFixed(2)}%</p>
              )}
            </div>
          ) : (
            <p className="text-sm text-[#6C8480]">Belum ada eksperimen yang selesai dijalankan.</p>
          )}
        </div>

        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-[#404E3B] mb-3">Recent Detection Activity</h3>
          {history.length > 0 ? (
            <div className="space-y-2">
              {history.slice(0, 4).map((h) => (
                <div key={h.id} className="flex items-center justify-between text-xs border-b border-[#E6E6E6] pb-2">
                  <div>
                    <p className="font-medium text-[#404E3B]">{h.predicted_classes.join(', ') || 'No object'}</p>
                    <p className="text-[#6C8480]">{h.model_name} • {h.timestamp}</p>
                  </div>
                  <span className="px-2 py-0.5 rounded bg-[#BAC8B1] text-[#404E3B] font-medium">
                    {h.inference_time_ms} ms
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-[#6C8480]">Belum ada data aktivitas deteksi.</p>
          )}
        </div>
      </div>
    </div>
  );
};

const StatCard: React.FC<{ label: string; value: string; sub: string }> = ({ label, value, sub }) => (
  <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
    <p className="text-xs font-medium text-[#6C8480] uppercase tracking-wide">{label}</p>
    <p className="text-2xl font-semibold text-[#404E3B] mt-1.5">{value}</p>
    <p className="text-xs text-[#6C8480] mt-1">{sub}</p>
  </div>
);
