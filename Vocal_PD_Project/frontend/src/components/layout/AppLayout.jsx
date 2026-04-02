import { useState } from "react";
import Header from "./Header";
import Dashboard from "../../pages/Dashboard";
import Exploratory from "../../pages/Exploratory";

export default function AppLayout({ onBackToLanding }) {
  const [activeView, setActiveView] = useState("dashboard"); // "dashboard" | "exploratory"

  return (
    <div className="min-h-screen flex flex-col">
      <Header
        activeView={activeView}
        setActiveView={setActiveView}
        onBackToLanding={onBackToLanding} // ✅ CHANGE: send to Header
      />

      <main className="flex-1 overflow-auto">
        {activeView === "dashboard" ? <Dashboard /> : <Exploratory />}
      </main>
    </div>
  );
}
