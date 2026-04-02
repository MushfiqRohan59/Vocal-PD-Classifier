import { useState } from "react";
import PredictionCard from "../components/ui/PredictionCard";
import UploadCard from "../components/ui/UploadCard";
import { predictExploratory } from "../api/client";
import { AlertCircle, Loader2 } from "lucide-react";

export default function Exploratory() {
  const [uploadedFile, setUploadedFile] = useState(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [results, setResults] = useState(null);

  const canAnalyze = Boolean(uploadedFile || isRecording);

  const handleFileUpload = (file) => {
    setUploadedFile(file);
    setIsRecording(false);
    setResults(null);
    setError(null);
  };

  const toggleRecording = () => {
    setIsRecording((r) => !r);
    setUploadedFile(null);
    setResults(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!uploadedFile) {
      setError("Please upload a WAV file to analyze.");
      return;
    }
    setIsAnalyzing(true);
    setError(null);
    try {
      const data = await predictExploratory(uploadedFile);
      setResults(data);
    } catch (err) {
      setError(err.message || "Analysis failed. Please try again.");
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-8">
      <UploadCard
        uploadedFile={uploadedFile}
        isRecording={isRecording}
        onFileUpload={handleFileUpload}
        onToggleRecording={toggleRecording}
        canAnalyze={canAnalyze && !isAnalyzing}
        onAnalyze={handleAnalyze}
      />

      {isAnalyzing && (
        <div className="flex items-center justify-center gap-3 py-8 text-slate-500">
          <Loader2 className="w-6 h-6 animate-spin text-blue-600" />
          <span className="text-sm font-medium">Running predictions across both pipelines…</span>
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 text-red-600 bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm">
          <AlertCircle className="w-4 h-4 shrink-0" />
          {error}
        </div>
      )}

      {results && !isAnalyzing && (
        <section className="grid md:grid-cols-2 gap-6">
          {/* ADDED: threshold prop mapping */}
          <PredictionCard
            title="Pipeline 1"
            subtitle="Traditional ML Approach"
            accent="blue"
            model={results.pipeline1.name}
            prediction={results.pipeline1.prediction}
            threshold={results.pipeline1.threshold} 
          >
            <ShapJustification features={results.shap_features} />
          </PredictionCard>

          {/* ADDED: threshold prop mapping */}
          <PredictionCard
            title="Pipeline 2"
            subtitle="Deep Learning Approach"
            accent="teal"
            model={results.pipeline2.name}
            prediction={results.pipeline2.prediction}
            threshold={results.pipeline2.threshold}
          >
            {/* ADDED: Passing the base64 string to the panel */}
            <GradCamPanel imageBase64={results.pipeline2.gradcam_base64} />
          </PredictionCard>
        </section>
      )}

      <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
        <p className="text-sm text-amber-800">
          <span className="font-semibold">Disclaimer:</span> This tool is for
          research and exploratory purposes only. Results should not be used for
          clinical diagnosis. Always consult qualified healthcare professionals
          for medical advice.
        </p>
      </div>
    </div>
  );
}

function ShapJustification({ features = [] }) {
  return (
    <div className="pt-4 border-t border-slate-200">
      <h4 className="text-sm font-semibold text-slate-700 mb-3">
        Justification (Local SHAP)
      </h4>

      <div className="bg-slate-50 rounded-lg p-4 border border-slate-200">
        <div className="space-y-3 text-sm">
          {features.map((it) => {
            const positive = it.value >= 0;
            const abs = Math.min(Math.abs(it.value) / 0.5, 1);
            const barWidth = `${Math.round(abs * 100)}%`;

            return (
              <div key={it.name} className="flex items-center justify-between gap-3">
                <span className="text-slate-600 w-40">{it.name}</span>

                <div className="flex items-center gap-2 flex-1 justify-end">
                  <div className={`w-24 h-2 rounded-full overflow-hidden ${positive ? "bg-red-200" : "bg-blue-200"}`}>
                    <div
                      className={`h-full ${positive ? "bg-red-500" : "bg-blue-500"}`}
                      style={{ width: barWidth }}
                    />
                  </div>
                  <span className={`font-medium ${positive ? "text-red-600" : "text-blue-600"}`}>
                    {positive ? "+" : ""}{it.value.toFixed(3)}
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        <p className="text-xs text-slate-500 mt-3 italic">
          Red bars indicate features pushing toward PD classification
        </p>
      </div>
    </div>
  );
}

// MODIFIED: Accepts imageBase64 and replaces CSS gradient with real image element
function GradCamPanel({ imageBase64 }) {
  return (
    <div className="pt-4 border-t border-slate-200">
      <h4 className="text-sm font-semibold text-slate-700 mb-3">
        Heatmap Overlay (Grad-CAM)
      </h4>

      <div className="bg-slate-50 rounded-lg p-4 border border-slate-200">
        <div className="aspect-video bg-black rounded-lg flex items-center justify-center relative overflow-hidden shadow-inner">
          {imageBase64 ? (
            <img 
              src={imageBase64} 
              alt="Grad-CAM Spectrogram Heatmap" 
              className="w-full h-full object-cover"
            />
          ) : (
            <span className="text-sm text-slate-400">Heatmap unavailable</span>
          )}
          <span className="absolute top-2 right-2 text-[10px] text-white/80 bg-black/50 px-2 py-1 rounded backdrop-blur-sm">
            Spectrogram visualization
          </span>
        </div>

        <p className="text-xs text-slate-500 mt-3 italic">
          Warmer colors indicate regions with higher activation influencing the model's prediction.
        </p>
      </div>
    </div>
  );
}