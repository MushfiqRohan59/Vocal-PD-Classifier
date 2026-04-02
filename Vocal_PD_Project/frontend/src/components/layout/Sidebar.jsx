import { BarChart3, Upload, Home } from "lucide-react";

export default function Sidebar({ activeRoute, onNavigate }) {
  const NavButton = ({ id, icon, label }) => {
    const active = activeRoute === id;

    return (
      <button
        onClick={() => onNavigate(id)}
        className={[
          "w-full flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-all",
          active
            ? "bg-blue-600 text-white shadow-sm"
            : "text-slate-700 hover:bg-slate-100",
        ].join(" ")}
      >
        {icon}
        {label}
      </button>
    );
  };

  return (
    <aside className="w-72 hidden md:flex flex-col border-r border-slate-200 bg-white">
      <div className="px-5 py-5 border-b border-slate-200">
        <button
          onClick={() => onNavigate("landing")}
          className="flex items-center gap-2 text-slate-700 hover:text-slate-900"
          title="Back to landing"
        >
          <Home className="w-4 h-4" />
          <span className="text-sm font-medium">Home</span>
        </button>
      </div>

      <div className="p-4 space-y-2">
        <NavButton
          id="dashboard"
          icon={<BarChart3 className="w-4 h-4" />}
          label="Comparative Dashboard"
        />
        <NavButton
          id="exploratory"
          icon={<Upload className="w-4 h-4" />}
          label="Exploratory Mode"
        />
      </div>

      <div className="mt-auto p-4 border-t border-slate-200">
        <p className="text-xs text-slate-500">
          Academic prototype (BSc FYP). Not a diagnostic tool.
        </p>
      </div>
    </aside>
  );
}
