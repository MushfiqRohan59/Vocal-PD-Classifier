import { useState, useEffect } from "react";
import { BarChart2, Sparkles, Loader2, AlertCircle } from "lucide-react";
import PipelineCard from "../components/ui/PipelineCard";
import { getHealth, getLeaderboard } from "../api/client";

export default function Dashboard() {
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const [leaderboard, setLeaderboard] = useState({ pipeline1: [], pipeline2: [] });
  const [healthData, setHealthData] = useState({ p1_run_id: null, p2_run_id: null });

  useEffect(() => {
    const initApp = async () => {
      setIsLoading(true);
      setError(null);
      try {
        // Fetch run IDs for image URLs
        const health = await getHealth();
        setHealthData({
          p1_run_id: health.pipeline1_run_id,
          p2_run_id: health.pipeline2_run_id
        });

        // Fetch Leaderboard metrics
        const data = await getLeaderboard();
        setLeaderboard(data);
      } catch (err) {
        console.error("Failed to fetch dashboard data:", err);
        setError("Failed to load leaderboard data. Is the backend running?");
      } finally {
        setIsLoading(false);
      }
    };
    initApp();
  }, []);

  if (isLoading) {
    return (
      <div className="min-h-[50vh] flex flex-col items-center justify-center text-slate-500">
        <Loader2 className="w-8 h-8 animate-spin text-blue-600 mb-4" />
        <p>Loading model evaluation metrics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-4xl mx-auto mt-12 p-6 bg-red-50 border border-red-200 rounded-xl text-red-600 flex items-center gap-3">
        <AlertCircle className="w-6 h-6 shrink-0" />
        <p className="font-medium">{error}</p>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto px-6 py-8 space-y-8 animate-in fade-in duration-500">
      
      {/* Header Description */}
      <section className="bg-white rounded-xl shadow-sm border border-slate-200 p-6 flex flex-col md:flex-row md:items-center gap-6">
        <h2 className="text-2xl font-semibold text-slate-800 shrink-0">
          Comparative Evaluation Leaderboard
        </h2>
        
        {/* Vertical divider visible only on medium/large screens */}
        <div className="hidden md:block w-px h-10 bg-slate-200 shrink-0"></div> 
        
        <p className="text-slate-600">
          This dashboard displays the cross-validated accuracy metrics and global evaluation artifacts for all trained models across both pipelines.
        </p>
      </section>

      {/* Pipeline Cards */}
      <section className="grid md:grid-cols-2 gap-6">
        <PipelineCard
          title="Pipeline 1"
          subtitle="Traditional Machine Learning"
          accent="blue"
          icon={<BarChart2 className="w-5 h-5 text-blue-600" />}
          models={leaderboard.pipeline1}
          pipelineNum={1}
          runId={healthData.p1_run_id}
          footerNote="Feature-based approach using acoustic features (MFCCs, Jitter, Shimmer)"
        />

        <PipelineCard
          title="Pipeline 2"
          subtitle="Deep Learning with Transfer Learning"
          accent="teal"
          icon={<Sparkles className="w-5 h-5 text-teal-600" />}
          models={leaderboard.pipeline2}
          pipelineNum={2}
          runId={healthData.p2_run_id}
          footerNote="Spectrogram-based approach using Log-Mel Spectrograms"
        />
      </section>
    </div>
  );
}