import { useMemo, useState } from "react";
import { Info, BarChart2, Sparkles, Trophy } from "lucide-react";
import { getArtifactUrl } from "../../api/client";
import InsightModal from "../modals/InsightModal";

export default function ModelRow({ model, accent = "blue", pipelineNum, runId }) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [modal, setModal] = useState({ open: false, title: "", url: "" });

  const accentClasses = useMemo(() => {
    const map = {
      blue: {
        value: "text-blue-600",
        bar: "from-blue-500 to-blue-600",
        hoverBorder: "hover:border-blue-300",
        hoverShadow: "hover:shadow-md",
        icon: "text-slate-400",
        badge: "bg-blue-100 text-blue-700",
      },
      teal: {
        value: "text-teal-600",
        bar: "from-teal-500 to-teal-600",
        hoverBorder: "hover:border-teal-300",
        hoverShadow: "hover:shadow-md",
        icon: "text-slate-400",
        badge: "bg-teal-100 text-teal-700",
      },
    };
    return map[accent] || map.blue;
  }, [accent]);

  const openInsight = (type, title) => {
    if (!runId) {
      alert("Run ID not found. Please wait for the system to initialize.");
      return;
    }
    const url = getArtifactUrl(pipelineNum, runId, model.name, type);
    setModal({ open: true, title: `${model.name}: ${title}`, url });
  };

  return (
    <>
      <div
        className={[
          "border border-slate-200 rounded-lg p-4 transition-all bg-white relative",
          accentClasses.hoverBorder,
          accentClasses.hoverShadow,
        ].join(" ")}
      >
        {/* Default Model Badge */}
        {model.is_default && (
            <div className={`absolute -top-3 left-4 flex items-center gap-1 text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full ${accentClasses.badge} shadow-sm border border-white`}>
                <Trophy className="w-3 h-3" />
                Best Model
            </div>
        )}

        {/* Top row */}
        <div className={`flex items-start justify-between gap-4 ${model.is_default ? 'mt-2' : ''}`}>
          <div className="flex-1 min-w-0">
            <h4 className="font-semibold text-slate-800 flex items-center gap-2">
                {model.name}
            </h4>

            <div className="flex items-center gap-4 mt-2">
              <div className="flex items-baseline gap-1 min-w-[70px]">
                <span className={["text-2xl font-bold", accentClasses.value].join(" ")}>
                  {model.accuracy ? model.accuracy.toFixed(1) : 0}%
                </span>
                <span className="text-xs text-slate-500 ml-1">Accuracy</span>
              </div>

              {/* Progress Bar mapped to Accuracy */}
              <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden relative">
                <div
                  className={["absolute top-0 left-0 h-full rounded-full transition-all bg-gradient-to-r", accentClasses.bar].join(" ")}
                  style={{ width: `${model.accuracy ?? 0}%` }}
                />
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setIsExpanded((v) => !v)}
            className="p-2 hover:bg-slate-100 rounded-lg transition-colors mt-2"
            title={isExpanded ? "Hide details" : "View artifacts"}
          >
            <Info className={["w-5 h-5", accentClasses.icon].join(" ")} />
          </button>
        </div>

        {isExpanded && (
          <div className="mt-4 pt-4 border-t border-slate-200 flex flex-wrap gap-2 animate-in slide-in-from-top-2 duration-200">
            <button 
              onClick={() => openInsight("confusion", "Confusion Matrix")}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 rounded text-xs font-medium text-slate-700 transition-colors"
            >
              <BarChart2 className="w-3.5 h-3.5" />
              Evaluation Metrics
            </button>

            <button 
              onClick={() => openInsight("importance", "Global Feature Importance (SHAP)")}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 rounded text-xs font-medium text-slate-700 transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5" />
              XAI
            </button>
          </div>
        )}
      </div>

      <InsightModal 
        isOpen={modal.open} 
        onClose={() => setModal({ ...modal, open: false })}
        title={modal.title}
        imageUrl={modal.url}
      />
    </>
  );
}