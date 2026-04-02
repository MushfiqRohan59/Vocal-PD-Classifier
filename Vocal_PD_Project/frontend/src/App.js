import { useState } from "react";
import Landing from "./pages/Landing";
import AppLayout from "./components/layout/AppLayout";

function App() {
  // ✅ CHANGE: App controls whether we are on Landing or inside the app
  const [currentView, setCurrentView] = useState("landing");

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-blue-50">
      {currentView === "landing" ? (
        <Landing onGetStarted={() => setCurrentView("app")} />
      ) : (
        <AppLayout onBackToLanding={() => setCurrentView("landing")} />
      )}
    </div>
  );
}

export default App;
