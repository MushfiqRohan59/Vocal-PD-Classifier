import ModelRow from "./ModelRow";

export default function PipelineCard({ 
  title, 
  subtitle, 
  icon, 
  accent = "blue", 
  models = [], 
  footerNote,
  pipelineNum, // ✅ Received from Dashboard
  runId        // ✅ Received from Dashboard
}) {
  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
      <div className="flex items-center gap-3 mb-6 pb-4 border-b border-slate-200">
        <div className={["w-10 h-10 rounded-lg flex items-center justify-center", accent === "teal" ? "bg-teal-100" : "bg-blue-100"].join(" ")}>
          {icon}
        </div>
        <div>
          <h3 className="text-lg font-semibold text-slate-800">{title}</h3>
          <p className="text-sm text-slate-500">{subtitle}</p>
        </div>
      </div>

      <div className="space-y-4">
        {models.map((m) => (
          <ModelRow 
            key={m.abbreviation || m.name} 
            model={m} 
            accent={accent}
            pipelineNum={pipelineNum} // ✅ Passed to ModelRow
            runId={runId}             // ✅ Passed to ModelRow
          />
        ))}
      </div>

      {!!footerNote && (
        <div className="mt-6 pt-4 border-t border-slate-200">
          <p className="text-xs text-slate-500 italic">{footerNote}</p>
        </div>
      )}
    </div>
  );
}