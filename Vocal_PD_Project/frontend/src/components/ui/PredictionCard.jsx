export default function PredictionCard({
  title,
  subtitle,
  accent = "blue",
  model,
  prediction,
  threshold, // ADDED: Backend threshold integration
  children,
}) {
  // Use backend threshold, fallback to 50 if missing
  const decisionThreshold = threshold ?? 50; 
  // Determine class label based on accurate ML threshold
  const isPositive = prediction !== null && prediction >= decisionThreshold;

  // Dynamically set text and bar color to red if the diagnosis is positive
  const accentText = isPositive ? "text-red-600" : "text-blue-600";
  const accentBar = isPositive ? "from-red-500 to-red-600" : "from-blue-500 to-blue-600";
  const iconBg = accent === "teal" ? "bg-teal-100" : "bg-blue-100";
  const labelText = isPositive ? "PD Detected" : "Healthy";

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
      <div className="flex items-center gap-3 mb-6 pb-4 border-b border-slate-200">
        <div className={`w-10 h-10 rounded-lg ${iconBg} flex items-center justify-center`}>
          <span className="text-slate-700 font-semibold">{title.split(" ")[1]}</span>
        </div>
        <div>
          <h3 className="text-lg font-semibold text-slate-800">{title}</h3>
          <p className="text-sm text-slate-500">{subtitle}</p>
        </div>
      </div>

      <div className="space-y-6">
        <div>
          <div className="flex items-baseline gap-2 mb-2">
            <span className="text-sm font-medium text-slate-600">Model:</span>
            <span className="text-lg font-semibold text-slate-800">{model}</span>
          </div>

          <div className="mb-4">
            <div className="flex items-baseline justify-between mb-1">
              <div className="flex items-baseline gap-2">
                <span className="text-sm font-medium text-slate-600">Probability:</span>
                <span className={`text-2xl font-bold ${accentText}`}>
                  {prediction?.toFixed(1)}%
                </span>
              </div>
              <span className={`text-sm font-bold ${accentText}`}>{labelText}</span>
            </div>

            {/* MODIFIED: Make container relative to position the threshold marker */}
            <div className="relative h-3 bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`absolute top-0 left-0 h-full bg-gradient-to-r ${accentBar} transition-all duration-500`}
                style={{ width: `${prediction ?? 0}%` }}
              />
              {/* ADDED: Render vertical line representing the decision threshold */}
              {threshold !== undefined && threshold !== null && (
                <div 
                  className="absolute top-0 bottom-0 w-0.5 bg-slate-800 z-10"
                  style={{ left: `${threshold}%` }}
                  title={`Decision Threshold: ${threshold.toFixed(1)}%`}
                />
              )}
            </div>
            
            {/* ADDED: Display the numerical threshold value beneath the bar */}
            {threshold !== undefined && threshold !== null && (
              <p className="text-xs text-slate-400 mt-1 text-right">
                Threshold: {threshold.toFixed(1)}%
              </p>
            )}
          </div>
        </div>

        {children}
      </div>
    </div>
  );
}