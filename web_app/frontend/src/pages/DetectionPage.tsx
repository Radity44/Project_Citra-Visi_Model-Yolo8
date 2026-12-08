import React, { useEffect, useState } from 'react';
import { Upload, Play, Download, AlertCircle } from 'lucide-react';
import { api } from '../api';
import { AvailableModel, InferenceResult } from '../types';

export const DetectionPage: React.FC = () => {
  const [models, setModels] = useState<AvailableModel[]>([]);
  const [selectedModel, setSelectedModel] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [conf, setConf] = useState(0.25);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InferenceResult | null>(null);

  useEffect(() => {
    api.models().then((d: any) => {
      const list = d.models || [];
      setModels(list);
      if (list.length > 0) setSelectedModel(list[0].path);
    }).catch(() => {});
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] || null;
    setFile(f);
    setResult(null);
    setError(null);
    if (f) {
      setPreviewUrl(URL.createObjectURL(f));
    } else {
      setPreviewUrl(null);
    }
  };

  const handleRun = async () => {
    if (!file || !selectedModel) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('model_path', selectedModel);
      form.append('conf', String(conf));
      const res = await api.runInference(form) as InferenceResult;
      setResult(res);
    } catch (err: any) {
      setError(err.message || 'Gagal menjalankan deteksi.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {models.length === 0 && (
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-4 flex items-center gap-3 text-sm text-[#404E3B]">
          <AlertCircle size={18} className="text-[#6C8480] shrink-0" />
          <span>Belum ada model terlatih yang tersedia. Jalankan minimal Experiment A terlebih dahulu pada menu Training & Experiments.</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="bg-white border border-[#E6E6E6] rounded-xl p-5 space-y-4">
          <h3 className="text-sm font-semibold text-[#404E3B]">Detection Controls</h3>

          <div>
            <label className="block text-xs font-medium text-[#6C8480] mb-1.5">Pilih Model Terlatih</label>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              disabled={models.length === 0}
              className="w-full border border-[#E6E6E6] rounded-lg px-3 py-2 text-sm bg-white text-[#404E3B]"
            >
              {models.length === 0 && <option value="">Model belum tersedia</option>}
              {models.map((m) => (
                <option key={m.id} value={m.path}>
                  {m.name} ({m.format}, {m.size_mb} MB)
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[#6C8480] mb-1.5">Confidence Threshold: {conf.toFixed(2)}</label>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={conf}
              onChange={(e) => setConf(parseFloat(e.target.value))}
              className="w-full accent-[#7B9669]"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-[#6C8480] mb-1.5">Upload Citra Daun Padi (Max 10 MB)</label>
            <label className="flex flex-col items-center justify-center border border-dashed border-[#6C8480] rounded-lg p-5 cursor-pointer bg-[#F9FAF8] hover:bg-[#BAC8B1]/20">
              <Upload size={20} className="text-[#6C8480] mb-1.5" />
              <span className="text-xs text-[#404E3B] text-center">{file ? file.name : 'Pilih file JPG / PNG / WEBP'}</span>
              <input type="file" accept=".jpg,.jpeg,.png,.webp" onChange={handleFileChange} className="hidden" />
            </label>
          </div>

          <button
            onClick={handleRun}
            disabled={!file || !selectedModel || loading}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-lg bg-[#7B9669] text-white text-sm font-medium disabled:opacity-50 hover:bg-[#404E3B] transition-colors"
          >
            <Play size={16} />
            <span>{loading ? 'Running Detection...' : 'Run Detection'}</span>
          </button>

          {error && <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-2.5">{error}</p>}
        </div>

        <div className="lg:col-span-2 bg-white border border-[#E6E6E6] rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#404E3B]">Preview & Detection Result</h3>
            {result?.output_image_url && (
              <a
                href={result.output_image_url}
                download={`riceleaf_detection_${result.id}.jpg`}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#E6E6E6] text-xs font-medium text-[#404E3B] hover:bg-[#F9FAF8]"
              >
                <Download size={14} />
                <span>Download Result</span>
              </a>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="border border-[#E6E6E6] rounded-lg p-2 bg-[#F9FAF8] min-h-[240px] flex items-center justify-center">
              {previewUrl ? (
                <img src={previewUrl} alt="Input preview" className="max-h-72 rounded object-contain" />
              ) : (
                <span className="text-xs text-[#6C8480]">Belum ada gambar diunggah</span>
              )}
            </div>
            <div className="border border-[#E6E6E6] rounded-lg p-2 bg-[#F9FAF8] min-h-[240px] flex items-center justify-center">
              {result?.output_image_url ? (
                <img src={result.output_image_url} alt="Detection output" className="max-h-72 rounded object-contain" />
              ) : (
                <span className="text-xs text-[#6C8480]">Hasil bounding box akan tampil di sini</span>
              )}
            </div>
          </div>

          {result && (
            <div className="border-t border-[#E6E6E6] pt-4 space-y-3">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="bg-[#F9FAF8] p-2.5 rounded-lg border border-[#E6E6E6]">
                  <p className="text-[#6C8480]">Model</p>
                  <p className="font-semibold text-[#404E3B]">{result.model_name}</p>
                </div>
                <div className="bg-[#F9FAF8] p-2.5 rounded-lg border border-[#E6E6E6]">
                  <p className="text-[#6C8480]">Inference Time</p>
                  <p className="font-semibold text-[#404E3B]">{result.inference_time_ms} ms</p>
                </div>
                <div className="bg-[#F9FAF8] p-2.5 rounded-lg border border-[#E6E6E6]">
                  <p className="text-[#6C8480]">Objects Detected</p>
                  <p className="font-semibold text-[#404E3B]">{result.num_objects}</p>
                </div>
                <div className="bg-[#F9FAF8] p-2.5 rounded-lg border border-[#E6E6E6]">
                  <p className="text-[#6C8480]">Classes</p>
                  <p className="font-semibold text-[#404E3B]">{result.predicted_classes.join(', ') || '-'}</p>
                </div>
              </div>

              {result.detections.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left border border-[#E6E6E6]">
                    <thead className="bg-[#F9FAF8] text-[#404E3B]">
                      <tr>
                        <th className="p-2 border-b border-[#E6E6E6]">Class</th>
                        <th className="p-2 border-b border-[#E6E6E6]">Confidence</th>
                        <th className="p-2 border-b border-[#E6E6E6]">Bounding Box (xyxy)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.detections.map((d, idx) => (
                        <tr key={idx} className="border-b border-[#E6E6E6]">
                          <td className="p-2 font-medium">{d.class_name}</td>
                          <td className="p-2">{(d.confidence * 100).toFixed(2)}%</td>
                          <td className="p-2 text-[#6C8480]">[{d.xyxy.join(', ')}]</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
