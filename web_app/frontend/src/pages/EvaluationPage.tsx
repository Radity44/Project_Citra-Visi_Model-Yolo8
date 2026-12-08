import React, { useEffect, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts';
import { api } from '../api';

const EXPS = [
  { key: 'exp_a_baseline', label: 'Exp A — YOLOv8n Baseline' },
  { key: 'exp_b_attention', label: 'Exp B — YOLOv8n + CBAM' },
  { key: 'exp_c_distillation', label: 'Exp C — YOLOv8n + CBAM + KD' },
  { key: 'exp_d_teacher', label: 'Exp D — YOLOv8m Teacher' },
];

export const EvaluationPage: React.FC = () => {
  const [selected, setSelected] = useState('exp_a_baseline');
  const [data, setData] = useState<any>(null);

  useEffect(() => {
    api.evaluation(selected).then(setData).catch(() => setData(null));
  }, [selected]);

  const metrics = data?.test_evaluation?.metrics;
  const curves = data?.training_curves || [];
  const plots = data?.plot_urls || {};

  return (
    <div className="space-y-6">
      <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-semibold text-[#404E3B]">Detailed Model Evaluation</h3>
          <p className="text-xs text-[#6C8480]">Metrik test split, AP per kelas, kurva loss, dan confusion matrix aktual</p>
        </div>
        <select
          value={selected}
          onChange={(e) => setSelected(e.target.value)}
          className="border border-[#E6E6E6] rounded-lg px-3 py-2 text-sm bg-white text-[#404E3B]"
        >
          {EXPS.map((e) => (
            <option key={e.key} value={e.key}>{e.label}</option>
          ))}
        </select>
      </div>

      {metrics ? (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricBox label="Precision" value={`${(metrics.precision * 100).toFixed(2)}%`} />
          <MetricBox label="Recall" value={`${(metrics.recall * 100).toFixed(2)}%`} />
          <MetricBox label="mAP@0.5" value={`${(metrics.mAP50 * 100).toFixed(2)}%`} />
          <MetricBox label="mAP@0.5:0.95" value={`${(metrics.mAP50_95 * 100).toFixed(2)}%`} />
        </div>
      ) : (
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 text-sm text-[#6C8480]">
          Evaluasi test split untuk eksperimen ini berstatus <strong>Not evaluated</strong>.
        </div>
      )}

      {metrics?.ap50_per_class && (
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
          <h4 className="text-sm font-semibold text-[#404E3B] mb-3">Per-Class AP@0.5</h4>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {Object.entries(metrics.ap50_per_class).map(([cls, val]: [string, any]) => (
              <div key={cls} className="bg-[#F9FAF8] border border-[#E6E6E6] rounded-lg p-3">
                <p className="text-[#6C8480]">{cls}</p>
                <p className="text-base font-semibold text-[#404E3B] mt-1">{(val * 100).toFixed(2)}%</p>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="bg-white border border-[#E6E6E6] rounded-xl p-5">
        <h4 className="text-sm font-semibold text-[#404E3B] mb-4">Training & Validation Box Loss</h4>
        {curves.length > 0 ? (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curves}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E6E6E6" />
                <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="train_box_loss" name="Train Box Loss" stroke="#7B9669" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="val_box_loss" name="Val Box Loss" stroke="#404E3B" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p className="text-sm text-[#6C8480]">Belum ada kurva training/validation loss.</p>
        )}
      </div>

      {Object.keys(plots).length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {['confusion_matrix.png', 'PR_curve.png'].map((fname) =>
            plots[fname] ? (
              <div key={fname} className="bg-white border border-[#E6E6E6] rounded-xl p-4">
                <h4 className="text-xs font-semibold text-[#404E3B] mb-2">{fname}</h4>
                <img src={plots[fname]} alt={fname} className="w-full rounded border border-[#E6E6E6]" />
              </div>
            ) : null
          )}
        </div>
      )}
    </div>
  );
};

const MetricBox: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <div className="bg-white border border-[#E6E6E6] rounded-xl p-4">
    <p className="text-xs text-[#6C8480]">{label}</p>
    <p className="text-xl font-semibold text-[#404E3B] mt-1">{value}</p>
  </div>
);
