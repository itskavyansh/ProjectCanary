import { BrowserRouter, Route, Routes, useMatch } from "react-router-dom";
import { Footer } from "./components/Footer";
import { Navbar } from "./components/Navbar";
import { NotificationPanel } from "./components/NotificationPanel";
import { Alerts } from "./pages/Alerts";
import { Dashboard } from "./pages/Dashboard";
import { Home } from "./pages/Home";
import { NodeDetail } from "./pages/NodeDetail";
import { RiskScore } from "./pages/RiskScore";
import { Simulation } from "./pages/SimulationDemo";
import { SimulationStudy } from "./pages/SimulationStudy";
import { StructuralHealth } from "./pages/StructuralHealth";
import { TrendAnalysis } from "./pages/TrendAnalysis";

function DashboardLayout() {
  const simulationRoute = useMatch("/simulation/*");
  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text-secondary)] flex flex-col transition-colors duration-200">
      <Navbar />
      <div className="flex-1">
        <Routes>
          <Route path="/"                   element={<Home />} />
          <Route path="/dashboard"          element={<Dashboard />} />
          <Route path="/structural-health"  element={<StructuralHealth />} />
          <Route path="/risk-score"         element={<RiskScore />} />
          <Route path="/node/:nodeId"       element={<NodeDetail />} />
          <Route path="/trend-analysis"     element={<TrendAnalysis />} />
          <Route path="/alerts"             element={<Alerts />} />
          <Route path="/simulation"         element={<Simulation />} />
          <Route path="/simulation/:tab"    element={<SimulationStudy />} />
        </Routes>
      </div>
      <Footer />
      {!simulationRoute && <NotificationPanel />}
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <DashboardLayout />
    </BrowserRouter>
  );
}
