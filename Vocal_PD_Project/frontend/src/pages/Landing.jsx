import { Activity, ArrowRight, Mic, BarChart3, Brain } from "lucide-react";

export default function Landing({ onGetStarted }) {

  return (
    <div className="min-h-screen flex flex-col">
      <header className="px-6 py-4 bg-white/70 backdrop-blur-sm border-b border-slate-200">
        <div className="max-w-7xl mx-auto flex items-center gap-3">
          <Activity className="w-8 h-8 text-blue-600" />
          <span className="text-xl font-semibold text-slate-800">
            PD Voice Classifier
          </span>
        </div>
      </header>

      <main className="flex-1 flex items-center justify-center px-6 py-12">
        <div className="max-w-4xl w-full text-center space-y-12">
          <div className="space-y-6">
            <h1 className="text-5xl md:text-6xl font-bold text-slate-800 leading-tight">
              Voice-Based Parkinson&apos;s Disease
              <span className="block text-blue-600 mt-2">
                Classification System
              </span>
            </h1>

            <p className="text-xl text-slate-600 max-w-2xl mx-auto">
              A comparative evaluation framework using traditional machine
              learning and deep learning approaches for PD voice classification
            </p>
          </div>

          <div className="flex flex-wrap justify-center gap-8 py-8">
            <div className="flex items-center gap-3 text-slate-700">
              <div className="w-12 h-12 rounded-full bg-blue-100 flex items-center justify-center">
                <Brain className="w-6 h-6 text-blue-600" />
              </div>
              <div className="text-left">
                <div className="font-semibold">Dual Pipeline</div>
                <div className="text-sm text-slate-500">ML + Deep Learning</div>
              </div>
            </div>

            <div className="flex items-center gap-3 text-slate-700">
              <div className="w-12 h-12 rounded-full bg-teal-100 flex items-center justify-center">
                <Mic className="w-6 h-6 text-teal-600" />
              </div>
              <div className="text-left">
                <div className="font-semibold">Voice Analysis</div>
                <div className="text-sm text-slate-500">
                  Sustained Vowel Phonation
                </div>
              </div>
            </div>

            <div className="flex items-center gap-3 text-slate-700">
              <div className="w-12 h-12 rounded-full bg-emerald-100 flex items-center justify-center">
                <BarChart3 className="w-6 h-6 text-emerald-600" />
              </div>
              <div className="text-left">
                <div className="font-semibold">XAI Integrated</div>
                <div className="text-sm text-slate-500">SHAP + Grad-CAM</div>
              </div>
            </div>
          </div>

          <button
            onClick={onGetStarted}
            className="group inline-flex items-center gap-3 px-8 py-4 bg-blue-600 text-white text-lg font-semibold rounded-lg hover:bg-blue-700 transition-all shadow-lg hover:shadow-xl transform hover:scale-105"
          >
            Get Started
            <ArrowRight className="w-5 h-5 group-hover:translate-x-1 transition-transform" />
          </button>

          <div className="pt-8 border-t border-slate-200 max-w-2xl mx-auto">
            <p className="text-sm text-slate-500 italic">
              Academic Research Project - BSc Computer Science Final Year
              <span className="block mt-1">Brunel University London</span>
            </p>
            <p className="text-xs text-slate-400 mt-3">
              This application is intended as an evaluation dashboard and for
              exploratory purposes, not as a clinical diagnostic tool.
            </p>
          </div>
        </div>
      </main>
    </div>
  );
}
