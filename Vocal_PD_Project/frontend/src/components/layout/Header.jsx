import { ArrowLeft, Activity, BarChart3, Upload } from "lucide-react";

export default function Header({ activeView, setActiveView, onBackToLanding }) {
  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-10 shadow-sm">
      <div className="max-w-7xl mx-auto px-6 py-4">
        <div className="flex items-center justify-between">
          {/* Left: Back + Title */}
          <div className="flex items-center gap-3">
            {/* ✅ CHANGE: Back arrow */}
            <button
              onClick={onBackToLanding}
              className="p-2 rounded-lg hover:bg-slate-100 transition-colors"
              title="Back to landing"
              aria-label="Back to landing"
            >
              <ArrowLeft className="w-5 h-5 text-slate-600" />
            </button>

            <Activity className="w-8 h-8 text-blue-600" />
            <div>
              <h1 className="text-xl font-semibold text-slate-800">
                PD Voice Classifier
              </h1>
              <p className="text-xs text-slate-500">
                Comparative Evaluation Framework
              </p>
            </div>
          </div>

          {/* Right: Nav buttons */}
          <nav className="flex gap-2">
            <button
              onClick={() => setActiveView("dashboard")}
              className={`flex items-center gap-2 px-5 py-2.5 rounded-lg font-medium transition-all ${
                activeView === "dashboard"
                  ? "bg-blue-600 text-white shadow-md"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              <BarChart3 className="w-4 h-4" />
              Comparative Analysis Dashboard
            </button>

            <button
              onClick={() => setActiveView("exploratory")}
              className={`flex items-center gap-2 px-5 py-2.5 rounded-lg font-medium transition-all ${
                activeView === "exploratory"
                  ? "bg-blue-600 text-white shadow-md"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              <Upload className="w-4 h-4" />
              Exploratory Mode
            </button>
          </nav>
        </div>
      </div>
    </header>
  );
}
